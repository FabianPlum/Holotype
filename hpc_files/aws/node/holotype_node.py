#!/usr/bin/env python3
"""Run a plan of Holotype training and benchmark jobs on one GPU node and keep every result in a store.

The node is disposable. Logs, checkpoints and status are copied to the store while the jobs run, and a replacement
node started with the same plan carries on from what the store holds. The store is an S3 bucket (s3://bucket[/prefix])
or, for dry runs and tests, a local directory with the same layout.

Standard library only: this starts under the system python3, before the conda environment exists.

Store layout. Read here (written by hpc_files/aws/holotype_aws.py stage):
  tools/node/                 this file, environment.yml, the benchmark wrapper
  specs/runs/<run>.json       what a run is: code commit, trainer, config, inputs, samples per optimizer step
  specs/plans/<plan>.json     what a node does: stages of jobs with their GPUs, batch size and accumulation
  specs/configs/<name>.json   the training configs exactly as they ran on CLAIX
  code/<commit>.tar.gz        git archive of the repository at that commit
  inputs/                     datasets, model files, resume checkpoints; inputs/SHA256SUMS lists their hashes
  cache/                      conda environment and ViT weights, built once by the first node that needs them
Written here:
  results/<job>/checkpoints/  every complete periodic checkpoint and final_model.pth
  results/<job>/files/        the localised config, logs/ (one per launch), training history, plots
  results/<job>/status.json   state, epoch, health checks; DONE or FAILED beside it once the job has ended
  nodes/<node>/               status.json, holotype-node.log (this supervisor), holotype-bootstrap.log (boot script)

See hpc_files/aws/README.md for the plan and run-spec formats and the runbook.
"""

import argparse
import fnmatch
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from datetime import datetime, timezone

# Conda environments are not relocatable, so the cached copy is only valid at this path.
ENV_PREFIX = "/opt/holotype/env"
KEEP_LOCAL_CHECKPOINTS = 2
SETTLE_SECONDS = 20  # a checkpoint of a live job is uploaded once it has not changed for this long
MAX_RESTARTS = 2  # relaunches without a new checkpoint before a job is marked FAILED
STALL_MINUTES = 45  # a live job whose log has not grown for this long is killed and relaunched
BENCH_STALL_MINUTES = 120  # the same for a benchmark, whose loop prints nothing (mouse test sets: ~30 min)
# A plan job may set its own "max_restarts" and "stall_minutes" (the smoke plans do: a hang there should cost minutes,
# not the hours the real runs may wait out).
GPU_WAIT_TRIES, GPU_WAIT_SECONDS = 10, 30  # fewer GPUs than the plan needs at boot: wait for the driver and NVSwitch
MAX_SUPERVISION_ERRORS = 20  # failed looks at a job in a row (store unreachable, ...) before an ended job is given up
COMMAND_TIMEOUT = 3600  # seconds after which a helper command (aws, tar, ...) counts as hung
RETRY_TRIES, RETRY_SECONDS = 6, 60  # store calls outside the looks at jobs, and the final scale-to-zero
SPOT_NOTICE_SECONDS = 600  # a Spot notice this old on an instance that is still running is taken back
# GPU memory of the ViT-L models in fp32, measured on H100: base + per image in the per-GPU batch (spec document).
GPU_MEM_BASE_GIB, GPU_MEM_PER_IMAGE_GIB = 7.25, 0.325
GPU_MEM_HEADROOM = 0.9

CHECK_ENV = """
import json, torch, torchvision, pytorch3d, timm, numpy, h5py, cv2
found = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "torchvision": torchvision.__version__,
         "pytorch3d": pytorch3d.__version__, "timm": timm.__version__, "numpy": numpy.__version__,
         "h5py": h5py.__version__, "opencv": cv2.__version__, "gpus": torch.cuda.device_count(),
         "gpu_names": sorted({torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())})}
print("ENV " + json.dumps(found))
"""
# The stack the runs were trained and validated with on CLAIX. Enforced for the environment the supervisor builds or
# restores itself; an interpreter handed in with --python (dry runs) is only reported.
EXPECTED_ENV = {"torch": "2.3.1", "cuda_build": "11.8", "pytorch3d": "0.7.8", "timm": "1.0.20", "numpy": "1.26.4"}

# Runs the benchmark wrapper unchanged, but against the code of this checkout: the wrapper puts its author's
# workstation path first on sys.path, so the benchmark module is imported from the checkout before the wrapper runs.
# The wrapper records the scored split by replacing the module's split_dataset. Newer code calls
# split_dataset_from_settings instead, so there that name is routed through whatever split_dataset is bound to.
BENCH_SHIM = """
import os, runpy, sys
code, tool = sys.argv[1], sys.argv[2]
sys.path.insert(0, code)
import smal_fitter.neuralSMIL.benchmark_model as bm
assert os.path.abspath(bm.__file__).startswith(os.path.abspath(code) + os.sep), bm.__file__
if not hasattr(bm, "split_dataset"):
    bm.split_dataset = bm.split_dataset_from_settings
    bm.split_dataset_from_settings = lambda *args, **kwargs: bm.split_dataset(*args, **kwargs)
sys.argv = [tool] + sys.argv[3:]
runpy.run_path(tool, run_name="__main__")
"""


class JobError(Exception):
    """A job cannot run as specified (wrong hash, damaged checkpoint, bad config): retrying would not help."""


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(message):
    print(f"[{now()}] {message}", flush=True)


def run(command, **kwargs):
    """Run a command and return its standard output, raising with its output if it fails or hangs."""
    kwargs.setdefault("timeout", COMMAND_TIMEOUT)  # pass timeout=None for no limit
    shown = " ".join(map(str, command))
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kwargs)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{shown} did not end within {kwargs['timeout']} s") from None
    if result.returncode != 0:
        output = (result.stdout[-2000:] + "\n" + result.stderr[-4000:]).strip()
        raise RuntimeError(f"{shown} failed ({result.returncode}):\n{output}")
    return result.stdout


def process_start(pid):
    """(parent pid, start time) of a process from /proc, or None if it is gone."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return int(fields[1]), fields[19]
    except (OSError, ValueError, IndexError):
        return None


def descendants(pid):
    """{pid: process_start(pid)} of every process below pid. torchrun starts its workers in sessions of their own,
    so a signal to the launcher's process group does not reach them."""
    started = {int(entry): process_start(entry) for entry in os.listdir("/proc") if entry.isdigit()}
    children = {}
    for child, start in started.items():
        if start:
            children.setdefault(start[0], []).append(child)
    found, queue = {}, [pid]
    while queue:
        for child in children.get(queue.pop(), []):
            found[child] = started[child]
            queue.append(child)
    return found


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Stores
# ---------------------------------------------------------------------------------------------------------------


def _excluded(relative, exclude):
    return any(fnmatch.fnmatch(relative, pattern) for pattern in exclude)


class LocalStore:
    """A directory laid out like the bucket (dry runs and tests)."""

    def __init__(self, root):
        self.root = os.path.abspath(root)

    def __str__(self):
        return self.root

    def _path(self, key):
        return os.path.join(self.root, key)

    def exists(self, key):
        return os.path.isfile(self._path(key))

    def size(self, key):
        return os.path.getsize(self._path(key))

    def delete_dir(self, prefix):
        shutil.rmtree(self._path(prefix), ignore_errors=True)

    def delete(self, key):
        try:
            os.remove(self._path(key))
        except FileNotFoundError:
            pass

    def list(self, prefix):
        base = self._path(prefix)
        found = []
        for directory, _, names in os.walk(base):
            found += [os.path.relpath(os.path.join(directory, name), self.root) for name in names]
        return sorted(found)

    def _copy(self, source, target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(source, target + ".part")
        os.replace(target + ".part", target)

    def download(self, key, path):
        self._copy(self._path(key), path)

    def upload(self, path, key, sha256=None):  # no digest recorded: a local file can be hashed where it lies
        self._copy(path, self._path(key))

    def read_text(self, key):
        with open(self._path(key)) as f:
            return f.read()

    def write_text(self, key, text):
        os.makedirs(os.path.dirname(self._path(key)), exist_ok=True)
        with open(self._path(key) + ".part", "w") as f:
            f.write(text)
        os.replace(self._path(key) + ".part", self._path(key))

    def upload_dir(self, directory, prefix, exclude=()):
        for folder, _, names in os.walk(directory):
            for name in names:
                path = os.path.join(folder, name)
                relative = os.path.relpath(path, directory)
                target = self._path(os.path.join(prefix, relative))
                if _excluded(relative, exclude):
                    continue
                if os.path.exists(target) and os.path.getsize(target) == os.path.getsize(path):
                    if os.path.getmtime(target) >= os.path.getmtime(path):
                        continue
                self._copy(path, target)

    def download_dir(self, prefix, directory):
        for key in self.list(prefix):
            self.download(key, os.path.join(directory, os.path.relpath(key, prefix)))


class S3Store:
    """An S3 bucket, through the AWS CLI (present on the Deep Learning AMI; credentials from the instance role)."""

    def __init__(self, url, aws=("aws",), timeout=COMMAND_TIMEOUT):
        bucket, _, prefix = url[len("s3://") :].partition("/")
        self.bucket, self.prefix, self.aws = bucket, prefix.strip("/"), list(aws)
        self.timeout = timeout  # per transfer; None on the workstation, whose uplink sets how long an upload takes

    def __str__(self):
        return self._url("")

    def _key(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def _url(self, key):
        return f"s3://{self.bucket}/{self._key(key)}"

    def exists(self, key):
        command = self.aws + ["s3api", "head-object", "--bucket", self.bucket, "--key", self._key(key)]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
        if result.returncode == 0:
            return True
        if "404" in result.stderr or "Not Found" in result.stderr:
            return False
        raise RuntimeError(f"head-object {self._url(key)} failed: {result.stderr.strip()}")

    def size(self, key):
        command = self.aws + ["s3api", "head-object", "--bucket", self.bucket, "--key", self._key(key)]
        return int(run(command + ["--query", "ContentLength", "--output", "text"]))

    def stored_sha256(self, key):
        """The sha256 recorded with the object at upload, or None (older uploads have none)."""
        command = self.aws + ["s3api", "head-object", "--bucket", self.bucket, "--key", self._key(key)]
        value = run(command + ["--query", "Metadata.sha256", "--output", "text"]).strip()
        return None if value in ("", "None") else value

    def delete_dir(self, prefix):
        """Workstation only: the nodes' role has no permission to delete."""
        run(self.aws + ["s3", "rm", self._url(prefix.rstrip("/") + "/"), "--recursive", "--only-show-errors"])

    def delete(self, key):
        """Workstation only, as delete_dir."""
        run(self.aws + ["s3", "rm", self._url(key), "--only-show-errors"])

    def list(self, prefix):
        command = self.aws + ["s3api", "list-objects-v2", "--bucket", self.bucket, "--prefix", self._key(prefix)]
        keys = json.loads(run(command + ["--query", "Contents[].Key", "--output", "json"]) or "null") or []
        strip = len(self.prefix) + 1 if self.prefix else 0
        return sorted(key[strip:] for key in keys)

    def download(self, key, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        run(self.aws + ["s3", "cp", self._url(key), path, "--only-show-errors"], timeout=self.timeout)

    def upload(self, path, key, sha256=None):
        metadata = ["--metadata", f"sha256={sha256}"] if sha256 else []
        run(self.aws + ["s3", "cp", path, self._url(key), "--only-show-errors"] + metadata, timeout=self.timeout)

    def read_text(self, key):
        return run(self.aws + ["s3", "cp", self._url(key), "-"])

    def write_text(self, key, text):
        run(self.aws + ["s3", "cp", "-", self._url(key), "--only-show-errors"], input=text)

    def upload_dir(self, directory, prefix, exclude=()):
        command = self.aws + ["s3", "sync", directory, self._url(prefix), "--only-show-errors"]
        for pattern in exclude:
            command += ["--exclude", pattern]
        run(command, timeout=self.timeout)

    def download_dir(self, prefix, directory):
        run(self.aws + ["s3", "sync", self._url(prefix), directory, "--only-show-errors"], timeout=self.timeout)


def make_store(location, aws=("aws",), timeout=COMMAND_TIMEOUT):
    return S3Store(location, aws, timeout) if location.startswith("s3://") else LocalStore(location)


# ---------------------------------------------------------------------------------------------------------------
# Pure helpers (covered by tests/test_aws_node.py)
# ---------------------------------------------------------------------------------------------------------------


def checkpoint_epoch(name):
    """The epoch of a periodic checkpoint file name, or None. The multi-view trainer pads the number
    (checkpoint_epoch_0604.pth), the single-view trainer does not (checkpoint_epoch_604.pth)."""
    match = re.fullmatch(r"checkpoint_epoch_(\d+)\.pth", os.path.basename(name))
    return int(match.group(1)) if match else None


def newest_checkpoint(names):
    """The periodic checkpoint with the highest epoch among file names or keys, or None."""
    periodic = [name for name in names if checkpoint_epoch(name) is not None]
    return max(periodic, key=checkpoint_epoch) if periodic else None


def is_complete_checkpoint(path):
    """torch.save writes a zip whose directory comes last, so a file cut off mid-write does not open, and a
    damaged one fails its CRC check."""
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def set_dotted(config, key, value):
    node = config
    parts = key.split(".")
    for part in parts[:-1]:
        node = node[part]
    if parts[-1] not in node:
        raise KeyError(f"config has no key {key}")
    node[parts[-1]] = value


def _strings(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def estimated_gpu_mem_gib(batch_size, images_per_sample):
    return GPU_MEM_BASE_GIB + GPU_MEM_PER_IMAGE_GIB * batch_size * images_per_sample


def check_job(spec, job, gpu_mem_gib=None):
    """Raise ValueError unless a training job keeps the run's samples per optimizer step and fits the GPUs.
    A job marked "smoke" is exempt from the samples-per-step rule: it is a short functional test, not the run."""
    batch, accumulation, gpus = job["batch_size"], job.get("gradient_accumulation_steps", 1), job["gpus"]
    name = job_name(job)
    if len(set(gpus)) != len(gpus) or not gpus:
        raise ValueError(f"{name}: gpus must be a non-empty list without repeats, got {gpus}")
    if accumulation < 1 or batch < 1:
        raise ValueError(f"{name}: batch_size and gradient_accumulation_steps must be at least 1")
    if accumulation > 1 and not spec.get("accumulation", True):
        raise ValueError(
            f"{name}: commit {spec['commit'][:8]} of the {spec['trainer'].rsplit('.', 1)[-1]} trainer ignores"
            " gradient_accumulation_steps; change the batch size or the number of GPUs instead"
        )
    samples = batch * accumulation * len(gpus)
    if samples != spec["samples_per_step"] and not job.get("smoke"):
        raise ValueError(
            f"{name}: {batch} per GPU x {len(gpus)} GPUs x {accumulation} accumulation = {samples} samples per"
            f" optimizer step, but the run was tuned for {spec['samples_per_step']}"
        )
    if job.get("overrides") and not job.get("smoke"):
        raise ValueError(f"{name}: config overrides are only allowed in smoke jobs")
    if gpu_mem_gib:
        need = estimated_gpu_mem_gib(batch, spec["images_per_sample"])
        if need > GPU_MEM_HEADROOM * gpu_mem_gib:
            raise ValueError(f"{name}: about {need:.0f} GiB per GPU needed, the GPUs have {gpu_mem_gib:.0f} GiB")


def check_plan(plan, specs):
    """Raise ValueError if a stage uses a GPU or a port twice or a training job breaks check_job."""
    for index, stage in enumerate(plan["stages"]):
        gpus = [gpu for job in stage for gpu in job["gpus"]]
        if len(set(gpus)) != len(gpus):
            raise ValueError(f"stage {index}: a GPU is given to two jobs ({gpus})")
        if any(gpu >= plan["gpus"] for gpu in gpus):
            raise ValueError(f"stage {index}: GPU index beyond the plan's {plan['gpus']} GPUs ({gpus})")
        ports = [job["port"] for job in stage if "run" in job and len(job["gpus"]) > 1]
        if len(set(ports)) != len(ports):
            raise ValueError(f"stage {index}: two jobs share a rendezvous port ({ports})")
        for job in stage:
            spec = specs[job.get("run") or job["bench"]]
            if job.get("max_restarts", 0) < 0 or job.get("stall_minutes", 1) <= 0:
                raise ValueError(f"{job_name(job)}: max_restarts must be at least 0 and stall_minutes above 0")
            if "run" in job:
                check_job(spec, job, plan.get("gpu_mem_gib"))
            elif len(job["gpus"]) != 1 or job["split"] not in ("val", "test"):
                raise ValueError(f"{job_name(job)}: a benchmark job takes one GPU and split val or test")


def job_name(job):
    """The job's name, which is also its folder under results/."""
    if "run" in job:
        return ("smoke_" if job.get("smoke") else "") + job["run"]
    stem = os.path.splitext(os.path.basename(job["checkpoint"]))[0].replace("checkpoint_epoch_", "e")
    return f"bench/{job['bench']}/{stem}_{job['split']}"


def localise_config(config, spec, job, run_dir, inputs_dir, resume):
    """The CLAIX config with this node's paths and this job's batch settings. Every output directory moves into
    run_dir under its old last path component; nothing else changes unless the job is a smoke test."""
    config = json.loads(json.dumps(config))
    for key, reference in spec["inputs"].items():
        set_dotted(config, key, os.path.join(inputs_dir, reference))
    for key, value in config["output"].items():
        if key.endswith("_dir"):
            config["output"][key] = os.path.join(run_dir, os.path.basename(value.rstrip("/")))
    if "resume_checkpoint" in config["training"] and spec["resume_flag"] == "--resume_checkpoint":
        config["training"]["resume_checkpoint"] = resume  # the same file as on the command line
    config["training"]["batch_size"] = job["batch_size"]
    config["training"]["gradient_accumulation_steps"] = job.get("gradient_accumulation_steps", 1)
    for key, value in (job.get("overrides") or {}).items():
        set_dotted(config, key, value)
    foreign = [value for value in _strings(config) if value.startswith("/") and not value.startswith(run_dir)]
    foreign = [value for value in foreign if not value.startswith(inputs_dir) and value != resume]
    if foreign:
        raise ValueError(f"paths of another machine left in the config: {foreign}")
    return config


def train_command(python, spec, job, config_path, resume):
    command = [python, "-u", "-m"]
    if len(job["gpus"]) > 1:
        command += ["torch.distributed.run", "--nnodes=1", f"--nproc_per_node={len(job['gpus'])}"]
        command += ["--rdzv-backend=c10d", f"--rdzv-endpoint=localhost:{job['port']}", "-m"]
    command += [spec["trainer"], "--config", config_path]
    return command + ([spec["resume_flag"], resume] if resume else [])


def parse_log(text):
    """Facts the health checks need, from one launch's log (stdout and stderr, progress bars included)."""
    text = text.replace("\r", "\n")
    epochs = [int(e) for e in re.findall(r"^Epoch (\d+)(?: Summary)?:[ \t]*$", text, re.M)]
    resumed = re.findall(r"Resuming training from epoch (\d+)", text)
    rates = re.findall(r"LR(?: \(curriculum\):| =) ([0-9.e+-]+)", text)
    backbone = re.findall(r"^[ \t]+backbone: lr ([0-9.e+-]+)", text, re.M)
    world = re.findall(r"WORLD_SIZE=(\d+)|[Ww]orld[_ ]size[=: ]+(\d+)", text)
    replicas = re.findall(r"DDP replicas after epoch \d+: (.*)", text)
    return {
        "epoch": epochs[-1] if epochs else None,
        "epochs_finished": len(epochs),
        "resumed_at": int(resumed[-1]) if resumed else None,
        "first_lr": rates[0] if rates else None,
        "first_backbone_lr": backbone[0] if backbone else None,
        "lr": rates[-1] if rates else None,
        "world_size": max((int(a or b) for a, b in world), default=None),
        # the multi-view trainer says which backend each rank joined with; it falls back to gloo without stopping
        "nccl_ranks": len(set(re.findall(r"\[Rank (\d+)\] Successfully initialized NCCL process group", text))),
        "gloo_fallback": "Successfully initialized with gloo backend" in text,
        "rendered_failures": text.count("Failed to compute rendered"),
        # rank 0 prints the first five of an epoch, then every 50th: a lower bound
        "skipped_steps": text.count("optimizer step skipped"),
        "replicas_differ": sum(1 for state in replicas if state.strip() != "identical"),
        "replica_checks": len(replicas),
        "diverged": "Training diverged" in text,
        "out_of_memory": "CUDA out of memory" in text,
    }


def health_problems(facts, expect_resume, world_size, expect_first_lr=None, expect_first_backbone_lr=None):
    """What the spec's health checks would flag in parse_log's facts. Empty when all is well so far."""
    problems = []
    for name, found, expected in (
        ("first learning rate", facts["first_lr"], expect_first_lr),
        ("first backbone learning rate", facts["first_backbone_lr"], expect_first_backbone_lr),
    ):
        if expected is not None and found is not None and abs(float(found) - expected) > 1e-3 * expected:
            problems.append(f"{name} {found}, expected {expected:g}")
    if facts["rendered_failures"]:
        problems.append(f"'Failed to compute rendered' x{facts['rendered_failures']}: keypoint losses were dropped")
    if facts["diverged"]:
        problems.append("the trainer stopped itself: training diverged")
    elif facts["skipped_steps"] > 1:
        problems.append(f"{facts['skipped_steps']} optimizer steps skipped for non-finite gradients")
    if facts["replicas_differ"]:
        problems.append(f"DDP replicas differed after {facts['replicas_differ']} epoch(s)")
    if facts["resumed_at"] is not None and expect_resume is not None and facts["resumed_at"] != expect_resume:
        problems.append(f"resumed at epoch {facts['resumed_at']}, expected {expect_resume}")
    if facts["resumed_at"] is None and expect_resume is not None and facts["epochs_finished"]:
        problems.append(f"no 'Resuming training from epoch' line, expected a resume at epoch {expect_resume}")
    if facts["world_size"] is not None and world_size > 1 and facts["world_size"] != world_size:
        problems.append(f"world size {facts['world_size']}, expected {world_size}")
    if facts["gloo_fallback"]:
        problems.append("NCCL did not initialise: the run fell back to the gloo backend")
    elif facts["nccl_ranks"] and world_size > 1 and facts["nccl_ranks"] != world_size:
        problems.append(f"{facts['nccl_ranks']} ranks initialised NCCL, expected {world_size}")
    return problems


def tail_lines(text, count=6):
    """The last lines of a log without its progress bars (tqdm: "Epoch 601:  90%|####    | 36/40 [...]"). Text
    printed onto an open bar ("...it/s, loss=0.1]Warning: ...") is kept."""
    lines = [re.sub(r"^.*\d+%\|[^\]]*\]", "", line.strip()).strip() for line in text.replace("\r", "\n").splitlines()]
    return [line[:300] for line in lines if line][-count:]


def marked_processes(marker):
    """{pid: process_start(pid)} of the processes whose environment holds HOLOTYPE_LAUNCH=<marker>: what a launch
    started, including workers that no longer have the launcher as an ancestor."""
    wanted, found = b"\0" + f"HOLOTYPE_LAUNCH={marker}".encode() + b"\0", {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/environ", "rb") as f:
                    if wanted in b"\0" + f.read() + b"\0":
                        found[int(entry)] = process_start(entry)
            except OSError:
                pass
    return found


# ---------------------------------------------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------------------------------------------


class Job:
    """One training run or one benchmark of one checkpoint, relaunched from the store's newest checkpoint.

    States: pending, starting (to be launched at the next look), running, then done, failed or interrupted (the node
    was stopping). Only done and failed leave a marker in the store.
    """

    def __init__(self, node, job, spec):
        self.node, self.job, self.spec = node, job, spec
        self.name = job_name(job)
        self.is_train = "run" in job
        self.dir = os.path.join(node.work, "runs", self.name)
        self.results = f"results/{self.name}"
        self.proc = self.log_path = self.resume = self.expect_resume = self.expect_first_lr = None
        self.expect_first_backbone_lr = self.verdict = None
        self.launches = self.restarts = self.errors = 0
        self.family = {}  # processes the launcher started, as of the last look
        self.progress = self.progress_at_launch = -1
        self.state = "pending"
        self.uploaded, self.seen = set(), {}
        self.log_size, self.log_grew = 0, time.time()
        self.facts, self.problems, self.pace = {}, [], []
        self.earlier = []  # how earlier launches ended, kept as problems: a job that is relaunched is not healthy
        self.max_restarts = job.get("max_restarts", MAX_RESTARTS)
        self.stall_minutes = job.get("stall_minutes", STALL_MINUTES if self.is_train else BENCH_STALL_MINUTES)
        overrides = job.get("overrides") or {}
        if not self.is_train:  # a benchmark has no epochs
            self.last_epoch = None
        elif "training.num_epochs" in overrides:  # a smoke job: its own last epoch, not the real run's
            self.last_epoch = overrides["training.num_epochs"] - 1
        else:
            self.last_epoch = spec.get("last_epoch")

    @property
    def active(self):
        return self.state in ("starting", "running")

    def ended(self):
        return self.proc is None or self.proc.poll() is not None

    # -- preparation --------------------------------------------------------------------------------------------

    def stored_checkpoints(self):
        return [key for key in self.node.store.list(f"{self.results}/checkpoints/") if key.endswith(".pth")]

    def prepare(self):
        node, spec = self.node, self.spec
        self.code = node.ensure_code(spec["commit"])
        for reference in spec["inputs"].values():
            node.ensure_input(reference)
        os.makedirs(os.path.join(self.dir, "logs"), exist_ok=True)
        if not self.is_train:
            if not os.path.exists(os.path.join(node.tools, "eval_per_sample.py")):
                raise JobError(f"{self.name}: tools/node/eval_per_sample.py is not in the store (stage --bench-tool)")
            self.checkpoint = os.path.join(self.dir, "checkpoint", os.path.basename(self.job["checkpoint"]))
            if not os.path.exists(self.checkpoint):
                if not node.store.exists(self.job["checkpoint"]):
                    raise JobError(f"{self.name}: {self.job['checkpoint']} is not in the store")
                node.store.download(self.job["checkpoint"], self.checkpoint)
            return
        stored = self.stored_checkpoints()
        self.uploaded = {os.path.basename(key) for key in stored}
        if not stored and self.launches == 0:
            self.set_aside_local_results()
        newest = newest_checkpoint(stored)
        self.expect_first_lr = self.expect_first_backbone_lr = None
        if newest:
            self.resume = os.path.join(self.dir, "resume", os.path.basename(newest))
            local = glob.glob(os.path.join(self.dir, "checkpoints*", os.path.basename(newest)))
            if local and is_complete_checkpoint(local[0]):
                self.resume = local[0]
            elif not (os.path.exists(self.resume) and is_complete_checkpoint(self.resume)):
                shutil.rmtree(os.path.dirname(self.resume), ignore_errors=True)
                node.store.download(newest, self.resume)
            self.progress = max(self.progress, checkpoint_epoch(newest))
        else:  # the run's own starting point, where the spec's first learning rates apply
            self.resume = node.ensure_input(spec["resume_from"]) if spec.get("resume_from") else None
            self.expect_first_lr = spec.get("first_lr")
            self.expect_first_backbone_lr = spec.get("first_backbone_lr")
        if self.resume and not is_complete_checkpoint(self.resume):
            raise JobError(f"{self.name}: resume checkpoint {self.resume} is not a complete file")
        resumed_epoch = checkpoint_epoch(self.resume) if self.resume else None
        self.expect_resume = None if resumed_epoch is None else resumed_epoch + 1
        text = node.store.read_text(f"specs/configs/{spec['config']}")
        if hashlib.md5(text.encode()).hexdigest() != spec["config_md5"]:
            raise JobError(f"{self.name}: specs/configs/{spec['config']} is not the config the spec names (md5)")
        try:
            config = localise_config(json.loads(text), spec, self.job, self.dir, node.inputs, self.resume)
        except (KeyError, ValueError) as error:
            raise JobError(f"{self.name}: {error}") from None
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

    def set_aside_local_results(self):
        """The store holds nothing of this run, so local checkpoints are an earlier run's (a work directory reused
        after `reset`, on a dry run): uploaded now, they would pass for this run's. Moved aside, not deleted - after
        a supervisor restart they could be the only copy of a few epochs."""
        found = glob.glob(os.path.join(self.dir, "checkpoints*")) + glob.glob(os.path.join(self.dir, "resume"))
        if found:
            aside = os.path.join(self.dir, f"stale_{now().replace(':', '')}")
            os.makedirs(aside)
            for path in found:
                os.rename(path, os.path.join(aside, os.path.basename(path)))
            log(f"{self.name}: the store has no checkpoint of this run; local {[os.path.basename(p) for p in found]}"
                f" moved to {aside}")  # fmt: skip

    def unsaved(self):
        """Whether the node holds a periodic checkpoint or final model of this run that the store does not."""
        if not self.is_train:
            return False
        names = {os.path.basename(path) for path in glob.glob(os.path.join(self.dir, "checkpoints*", "*.pth"))}
        return any(
            name not in self.uploaded
            for name in names
            if name == "final_model.pth" or checkpoint_epoch(name) is not None
        )

    def command(self):
        python = self.node.python
        if self.is_train:
            return train_command(python, self.spec, self.job, os.path.join(self.dir, "config.json"), self.resume)
        bench, inputs = self.spec["bench"], self.spec["inputs"]
        arguments = ["--checkpoint", self.checkpoint, "--device", "cuda:0", "--no_random_view_sampling"]
        arguments += ["--dataset_path", os.path.join(self.node.inputs, inputs["dataset.data_path"])]
        arguments += ["--smal-file", os.path.join(self.node.inputs, inputs["smal_model.smal_file"])]
        arguments += ["--batch_size", str(bench["batch_size"]), "--num_workers", str(bench["num_workers"])]
        tool = os.path.join(self.node.tools, "eval_per_sample.py")
        out = os.path.join(self.dir, "out")
        return [python, "-u", "-c", BENCH_SHIM, self.code, tool, out, f"--split={self.job['split']}", "--", *arguments]

    # -- running ------------------------------------------------------------------------------------------------

    def launch(self):
        self.state = "starting"  # until the process runs: a failure below is tried again at the next look
        if self.node.leaving:  # nothing new once the node is going away; stop_jobs records the job as interrupted
            return
        self.prepare()
        if self.node.leaving:
            return
        self.launches += 1
        self.log_path = os.path.join(
            self.dir, "logs", f"{os.path.basename(self.name)}_{now().replace(':', '')}_launch{self.launches}.log"
        )
        environment = dict(os.environ)
        environment.update(
            CUDA_VISIBLE_DEVICES=",".join(str(gpu) for gpu in self.job["gpus"]),
            HF_HOME=self.node.hf_home,
            HF_HUB_OFFLINE="1",
            PYTHONUNBUFFERED="1",
            PATH=os.path.dirname(self.node.python) + os.pathsep + environment.get("PATH", ""),
            HOLOTYPE_LAUNCH=self.marker(),  # inherited by every process of the launch, see kill()
        )
        # A smoke job logs NCCL's topology and transports (P2P over NVSwitch expected; SHM or a net plugin would show)
        environment.setdefault("NCCL_DEBUG", "INFO" if self.job.get("smoke") else "WARN")
        environment.update(self.node.extra_env)
        command = self.command()
        with open(self.log_path, "w") as output:
            output.write(f"# {self.name} launch {self.launches} on {self.node.name} at {now()}\n")
            output.write(f"# code {self.spec['commit']}  GPUs {environment['CUDA_VISIBLE_DEVICES']}\n")
            shown = command if self.is_train else command[:3] + ["<BENCH_SHIM>"] + command[4:]
            output.write(f"# {' '.join(shown)}\n")
            output.flush()
            self.proc = subprocess.Popen(
                command, cwd=self.code, env=environment, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
            )
        self.state = "running"
        self.verdict = None
        self.progress_at_launch = self.progress
        self.log_size, self.log_grew, self.pace = 0, time.time(), []
        log(f"{self.name}: launch {self.launches}, resume {self.resume}, log {self.log_path}")

    def marker(self):
        return f"{os.getpid()}/{self.name}/{self.launches}"

    def signal_stop(self):
        """Ask the job to end, without waiting for it."""
        if not self.ended():
            self.family.update(descendants(self.proc.pid))
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def kill(self, wait=20):
        """End the job: SIGTERM to the launcher, SIGKILL after `wait` seconds, and SIGKILL to whatever it started
        that is still there (torchrun's workers outlive a launcher that was killed). What it started is what the
        looks saw below the launcher, plus every process that carries this launch's marker."""
        self.signal_stop()
        if not self.ended():
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    log(f"{self.name}: process {self.proc.pid} did not end")
        if self.proc is not None:
            self.family.update(marked_processes(self.marker()))
        for pid, (_parent, started) in self.family.items():
            if (process_start(pid) or (None, None))[1] == started:  # still the same process, not a reused id
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        self.family = {}

    def upload_checkpoints(self, settled=False, final=False):
        """Copy every complete periodic checkpoint to the store, then keep only the newest few on the node."""
        paths = glob.glob(os.path.join(self.dir, "checkpoints*", "checkpoint_epoch_*.pth"))
        paths = sorted(paths, key=checkpoint_epoch)
        if final:
            paths += glob.glob(os.path.join(self.dir, "checkpoints*", "final_model.pth"))
        for path in paths:
            name = os.path.basename(path)
            if name in self.uploaded:
                continue
            stat = os.stat(path)
            signature = (stat.st_size, stat.st_mtime_ns)
            unchanged = self.seen.get(name) == signature and time.time() - stat.st_mtime >= SETTLE_SECONDS
            if not settled and not unchanged:
                self.seen[name] = signature  # may still be being written: look again at the next poll
                continue
            if not is_complete_checkpoint(path):
                if self.seen.get(name) != ("incomplete", signature):
                    log(f"{self.name}: {name} is not a complete file, not uploaded")
                    self.seen[name] = ("incomplete", signature)
                continue
            self.node.store.upload(path, f"{self.results}/checkpoints/{name}")
            self.uploaded.add(name)
            if checkpoint_epoch(name) is not None:
                self.progress = max(self.progress, checkpoint_epoch(name))
            log(f"{self.name}: uploaded {name}")
        stored_local = [
            path for path in paths if os.path.basename(path) in self.uploaded and checkpoint_epoch(path) is not None
        ]
        for path in stored_local[:-KEEP_LOCAL_CHECKPOINTS]:
            if path != self.resume:
                os.remove(path)

    def read_log(self):
        with open(self.log_path, errors="replace") as f:
            return f.read()

    def sync(self, state=None, note=None):
        """Parse the log, write status.json and copy everything but the weights to the store. Returns the status."""
        text = self.read_log() if self.log_path else ""
        pace = {}
        if self.is_train and text:
            self.facts = parse_log(text)
            self.problems = health_problems(
                self.facts,
                self.expect_resume,
                len(self.job["gpus"]),
                self.expect_first_lr,
                self.expect_first_backbone_lr,
            )
            self.pace.append((time.time(), self.facts["epochs_finished"]))
            (first_time, first_epochs), (last_time, last_epochs) = self.pace[0], self.pace[-1]
            if last_epochs > first_epochs:  # between looks at the log, so coarse for the first few epochs
                minutes = (last_time - first_time) / 60 / (last_epochs - first_epochs)
                last = self.last_epoch if self.last_epoch is not None else self.facts["epoch"]
                left = max(last - self.facts["epoch"], 0)
                pace = {"minutes_per_epoch": round(minutes, 2), "hours_left": round(minutes * left / 60, 1)}
        status = {
            "job": self.name,
            "state": state or self.state,
            "node": self.node.name,
            "updated": now(),
            "launches": self.launches,
            "restarts_without_progress": self.restarts,
            "resume": self.resume,
            "newest_stored_epoch": self.progress if self.progress >= 0 else None,
            "last_epoch": self.last_epoch,
            **pace,
            "facts": self.facts,
            "problems": self.earlier + self.problems + ([note] if note and note not in self.problems else []),
            "log": os.path.basename(self.log_path) if self.log_path else None,
            "log_tail": tail_lines(text),
        }
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "status.json"), "w") as f:
            json.dump(status, f, indent=2)
        # *.tmp: the single-view trainer writes its weights to a .tmp file first
        exclude = ["*.pth", "*.tmp", "*.part", "status.json"]
        self.node.store.upload_dir(self.dir, f"{self.results}/files", exclude=exclude)
        self.node.store.write_text(f"{self.results}/status.json", json.dumps(status, indent=2))
        return status

    def poll(self):
        """Advance the job: start it, upload checkpoints, notice a stall, and handle the process ending."""
        if self.state == "starting":
            self.launch()
            return
        if self.state != "running":
            return
        code = self.proc.poll()
        if self.is_train:  # once the node is going away, do not wait for a checkpoint to settle
            self.upload_checkpoints(settled=bool(self.node.leaving))
        size = os.path.getsize(self.log_path)
        limit = self.stall_minutes
        if size != self.log_size:
            self.log_size, self.log_grew = size, time.time()
        elif code is None and time.time() - self.log_grew > limit * 60:
            log(f"{self.name}: log silent for {limit} min, killing the job")
            self.kill()
            code = self.proc.poll()
        if code is None:  # added to, not replaced: a launcher that dies during a look leaves its workers orphaned
            self.family.update(descendants(self.proc.pid))
            return
        self.finish(code)

    def judge(self, code, text):
        """What the end of a launch means: (done | failed | interrupted | restart, reason)."""
        if "Training diverged" in text:
            return "failed", "the trainer stopped itself: training diverged"
        if self.is_train:
            # Both trainers write final_model.pth when the last epoch is done, before their closing evaluation and
            # plots: the file, not the exit code, says the run has finished.
            done = "final_model.pth" in self.uploaded
        else:
            done = code == 0 and os.path.exists(os.path.join(self.dir, "out", "per_sample_errors.npz"))
        if done:
            return "done", None if code == 0 else f"exit code {code} after the final model was written"
        if self.node.leaving:  # ended with the node, or about to: not this job's failure
            return "interrupted", f"exit code {code} while the node was stopping"
        self.restarts = 0 if self.progress > self.progress_at_launch else self.restarts + 1
        return ("failed" if self.restarts > self.max_restarts else "restart"), f"exit code {code}"

    def finish(self, code):
        """The process has ended. Its end is judged once; if recording the result in the store fails, the error
        propagates and the next look records it again."""
        text = self.read_log()
        self.kill()  # nothing is left of the launcher, but its workers may be
        if self.is_train:
            self.upload_checkpoints(settled=True, final=True)
        if self.verdict is None:
            self.verdict = self.judge(code, text)
            if self.verdict[0] != "done":
                log(f"{self.name}: launch {self.launches} ended with {self.verdict[1]}; {tail_lines(text, 3)}")
        outcome, reason = self.verdict
        if outcome == "done":
            status = self.sync(state="done", note=reason)
            marker = {"finished": now(), "launches": self.launches, "node": self.node.name}
            marker["problems"] = status["problems"]
            self.node.store.write_text(f"{self.results}/DONE", json.dumps(marker, indent=2))
            self.state = "done"
            log(f"{self.name}: DONE" + (f" ({reason})" if reason else ""))
            if not self.is_train:
                shutil.rmtree(os.path.dirname(self.checkpoint), ignore_errors=True)
        elif outcome == "failed":
            self.fail(reason, text)
        elif outcome == "interrupted":
            self.sync(state="interrupted")
            self.state = "interrupted"
        else:
            if len(self.earlier) < self.launches:  # once per launch, also when recording it is tried again
                self.earlier.append(f"launch {self.launches} ended with {reason} (newest stored epoch {self.progress})")
            self.sync(state="starting")
            self.launch()

    def fail(self, reason, text=""):
        self.sync(state="failed", note=reason)
        marker = {"failed": now(), "reason": reason, "launches": self.launches, "node": self.node.name}
        marker["log_tail"] = tail_lines(text, 30)
        self.node.store.write_text(f"{self.results}/FAILED", json.dumps(marker, indent=2))
        self.state = "failed"
        log(f"{self.name}: FAILED ({reason})")

    def give_up(self, reason):
        """The job cannot go on (it cannot run as specified, or looking at it keeps failing). Never raises."""
        self.kill()
        try:
            self.fail(reason, self.read_log() if self.log_path else "")
        except Exception:
            log(f"{self.name}: FAILED ({reason}); the marker could not be written:\n{traceback.format_exc(limit=3)}")
            self.state = "failed"

    def save_what_exists(self, state):
        """Last copy to the store when the node stops or the supervisor has failed. Never raises."""
        self.state = state
        steps = [self.sync]
        if self.is_train:
            steps.insert(0, lambda: self.upload_checkpoints(settled=True, final=True))
        for step in steps:
            try:
                step()
            except Exception:
                log(f"{self.name}: could not save to the store:\n{traceback.format_exc(limit=3)}")


# ---------------------------------------------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------------------------------------------


class Node:
    def __init__(self, args):
        self.store = make_store(args.store)
        self.name, self.plan_name = args.node, args.plan
        self.work = os.path.abspath(args.work)
        self.inputs = os.path.join(self.work, "inputs")
        self.tools = os.path.join(self.work, "tools")
        self.python = args.python
        self.hf_home = args.hf_home or os.path.join(self.work, "hf")
        self.keep_hf = bool(args.hf_home)
        self.asg, self.on_finish = args.asg, args.on_finish
        self.poll_seconds, self.sync_seconds = args.poll, args.sync
        self.extra_env = dict(item.split("=", 1) for item in args.env)
        self.log_files = args.log_file
        self.sums = {}
        self.verified = set()
        self.jobs = []
        self.stage = None
        self.stop = self.spot_notice = self.error = None
        self.spot_notice_seen, self.smi_hung = 0, False
        self.instance = {}
        self.started = now()

    # -- one-time preparation -----------------------------------------------------------------------------------

    def fetch_tools(self):
        for key in self.store.list("tools/node/"):
            self.store.download(key, os.path.join(self.tools, os.path.basename(key)))
        for line in self.store.read_text("inputs/SHA256SUMS").splitlines():
            if line.strip():
                digest, key = line.split(None, 1)
                self.sums[key.strip()] = digest

    def ensure_input(self, reference):
        """Download inputs/<reference> once and check it against inputs/SHA256SUMS. Returns the local path."""
        path = os.path.join(self.inputs, reference)
        if reference in self.verified:
            return path
        if reference not in self.sums:
            raise JobError(f"inputs/SHA256SUMS has no entry for {reference}")
        if not os.path.exists(path):
            log(f"downloading inputs/{reference}")
            self.store.download(f"inputs/{reference}", path)
        found = sha256_file(path)
        if found != self.sums[reference]:
            os.remove(path)
            raise JobError(f"inputs/{reference}: sha256 {found}, expected {self.sums[reference]}; local copy removed")
        self.verified.add(reference)
        log(f"verified inputs/{reference}")
        return path

    def ensure_code(self, commit):
        target = os.path.join(self.work, "code", commit)
        if not os.path.exists(os.path.join(target, ".complete")):
            shutil.rmtree(target, ignore_errors=True)
            archive = os.path.join(self.work, "code", f"{commit}.tar.gz")
            self.store.download(f"code/{commit}.tar.gz", archive)
            os.makedirs(target)
            run(["tar", "-xzf", archive, "-C", target])
            os.remove(archive)
            open(os.path.join(target, ".complete"), "w").close()
            log(f"code {commit[:8]} unpacked")
        return target

    def ensure_env(self, gpus_needed):
        """The pinned conda environment at ENV_PREFIX: from the store's cache, else built here and cached."""
        self.own_env = not self.python
        if self.own_env:
            self.python = os.path.join(ENV_PREFIX, "bin", "python")
            spec = os.path.join(self.tools, "environment.yml")
            key = f"cache/env-{sha256_file(spec)[:16]}.tar"
            archive = os.path.join(self.work, "env.tar")
            if os.path.exists(self.python):
                log("conda environment already on the node")
            elif self.retried(f"looking for {key}", lambda: self.store.exists(key)):
                log(f"conda environment from {key}")
                self.retried(f"downloading {key}", lambda: self.store.download(key, archive))
                run(["tar", "-xf", archive, "-C", os.path.dirname(ENV_PREFIX)])
                os.remove(archive)
            else:
                log("building the conda environment (first node only)")
                self.build_env(spec)
                self.check_env(0)
                run(["tar", "-cf", archive, "-C", os.path.dirname(ENV_PREFIX), os.path.basename(ENV_PREFIX)])
                self.retried(f"uploading {key}", lambda: self.store.upload(archive, key))
                os.remove(archive)
                log(f"conda environment cached as {key}")
        self.check_env(gpus_needed)

    def build_env(self, spec):
        mamba = os.path.join(self.work, "micromamba")
        urls = [
            "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64",
            "https://micro.mamba.pm/api/micromamba/linux-64/latest",
        ]
        try:
            urllib.request.urlretrieve(urls[0], mamba)
        except OSError:
            run(["bash", "-c", f"curl -Ls {urls[1]} | tar -xj -C {self.work} --strip-components=1 bin/micromamba"])
        os.chmod(mamba, 0o755)
        unnamed = os.path.join(self.work, "environment_unnamed.yml")
        with open(spec) as source, open(unnamed, "w") as target:
            target.writelines(line for line in source if not line.startswith(("name:", "prefix:")))
        environment = dict(os.environ, CONDA_OVERRIDE_CUDA="11.8", MAMBA_ROOT_PREFIX=os.path.join(self.work, "mamba"))
        run([mamba, "create", "-y", "-p", ENV_PREFIX, "-f", unnamed], env=environment)

    def check_env(self, gpus_needed):
        for attempt in range(1, GPU_WAIT_TRIES + 2):
            output = run([self.python, "-c", CHECK_ENV])
            found = json.loads(output[output.index("ENV ") + 4 :].splitlines()[0])
            if found["gpus"] >= gpus_needed or attempt > GPU_WAIT_TRIES or self.leaving:
                break
            # Early in a boot the driver may not be up, and on NVSwitch nodes (p4d, p5) CUDA shows no GPU until the
            # fabric manager has set up the fabric. Only the count is waited for: a wrong version fails below at once.
            log(f"PyTorch sees {found['gpus']} of {gpus_needed} GPUs, waiting ({attempt}/{GPU_WAIT_TRIES})")
            if attempt == 1:  # each GPU's "Fabric" section of `nvidia-smi -q`: State, Status
                lines = self.smi(["-q"])
                starts = [index for index, line in enumerate(lines) if line.strip() == "Fabric"]
                log(
                    f"nvidia-smi -q fabric sections: {[' | '.join(x.strip() for x in lines[i : i + 3]) for i in starts]}"
                )
            self.pause(GPU_WAIT_SECONDS)
        log(f"environment: {found}")
        wrong = {
            key: found.get(key) for key, version in EXPECTED_ENV.items() if not str(found.get(key)).startswith(version)
        }
        if wrong and self.own_env:
            raise RuntimeError(f"environment differs from the validated stack {EXPECTED_ENV}: found {wrong}")
        if wrong:
            log(f"NOTE: the given interpreter differs from the validated stack {EXPECTED_ENV}: {wrong}")
        if found["gpus"] < gpus_needed:
            raise RuntimeError(f"the plan needs {gpus_needed} GPUs, PyTorch sees {found['gpus']}")
        self.environment = found

    def ensure_weights(self, commit):
        """ImageNet ViT-L weights in HF_HOME, from the store's cache or downloaded once and cached."""
        if self.keep_hf or os.path.exists(os.path.join(self.hf_home, ".complete")):
            return
        key, archive = "cache/hf-vit_large_patch16_224.tar", os.path.join(self.work, "hf.tar")
        os.makedirs(self.hf_home, exist_ok=True)
        if self.store.exists(key):
            self.store.download(key, archive)
            run(["tar", "-xf", archive, "-C", self.hf_home])
        else:
            script = os.path.join(self.ensure_code(commit), "hpc_files", "download_backbone_weights.py")
            environment = dict(os.environ, HF_HOME=self.hf_home)
            run([self.python, script, "--backbones", "vit_large_patch16_224"], env=environment)
            run(["tar", "-cf", archive, "-C", self.hf_home, "."])
            self.store.upload(archive, key)
            log(f"ViT-L weights cached as {key}")
        os.remove(archive)
        open(os.path.join(self.hf_home, ".complete"), "w").close()

    def gpu_report(self):
        """nvidia-smi's view of the GPUs, or [] if it fails. A faulted GPU can hang nvidia-smi in uninterruptible
        sleep, which subprocess.run would wait on even after a timeout; so it is killed without waiting, and not
        asked again on this node."""
        query = "index,name,memory.total,memory.used,utilization.gpu"
        return self.smi([f"--query-gpu={query}", "--format=csv,noheader,nounits"])

    def smi(self, arguments):
        """nvidia-smi's output lines, or [] if it fails or has hung before (see gpu_report)."""
        if self.smi_hung:
            return []
        command = ["nvidia-smi", *arguments]
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return []
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            self.smi_hung = True
            log("nvidia-smi did not answer within 30 s: a GPU may have faulted; not asked again")
            return []
        return output.strip().splitlines() if process.returncode == 0 else []

    # -- the plan -----------------------------------------------------------------------------------------------

    @property
    def leaving(self):
        """The instance is going away: a stop signal, or a Spot interruption notice (two minutes ahead)."""
        return self.stop or self.spot_notice

    def write_status(self, state):
        status = {
            "node": self.name,
            "plan": self.plan_name,
            "state": state,
            "stage": self.stage,
            "started": self.started,
            "updated": now(),
            "spot_interruption_notice": self.spot_notice,
            "error": self.error,
            "jobs": {job.name: job.state for job in self.jobs},
            "gpus": self.gpu_report(),
            "instance": self.instance,
        }
        self.store.write_text(f"nodes/{self.name}/status.json", json.dumps(status, indent=2))
        for path in self.log_files:  # the supervisor's own log and the boot log: the only view into a node
            if os.path.exists(path):
                self.store.upload(path, f"nodes/{self.name}/{os.path.basename(path)}")

    def metadata(self, path):
        """EC2 instance metadata (IMDSv2), or None off EC2 and for a path that does not exist."""
        if not isinstance(self.store, S3Store):
            return None
        try:
            request = urllib.request.Request(
                "http://169.254.169.254/latest/api/token",
                method="PUT",
                headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
            )
            token = urllib.request.urlopen(request, timeout=2).read().decode()
            request = urllib.request.Request(
                f"http://169.254.169.254/latest/meta-data/{path}", headers={"X-aws-ec2-metadata-token": token}
            )
            return urllib.request.urlopen(request, timeout=2).read().decode()
        except OSError:
            return None

    def run_plan(self):
        os.makedirs(self.work, exist_ok=True)
        self.instance = {
            key: self.metadata(key) for key in ("instance-id", "instance-type", "placement/availability-zone")
        }
        self.instance["lifecycle"] = self.metadata("instance-life-cycle")

        def read_plan():
            self.fetch_tools()
            plan = json.loads(self.store.read_text(f"specs/plans/{self.plan_name}.json"))
            names = {job.get("run") or job["bench"] for stage in plan["stages"] for job in stage}
            return plan, {name: json.loads(self.store.read_text(f"specs/runs/{name}.json")) for name in sorted(names)}

        plan, specs = self.retried("reading the tools, plan and specs", read_plan)
        check_plan(plan, specs)
        refresh = lambda: self.attempt("writing the node status", lambda: self.write_status("preparing"))  # noqa: E731
        refresh()  # each step can take many minutes: keep the store's copy of the log current
        self.ensure_env(plan["gpus"] if plan["stages"] else 0)
        memory = [float(line.split(",")[2]) / 1024 for line in self.gpu_report()]
        if plan["stages"] and memory:
            check_plan(dict(plan, gpu_mem_gib=min(memory)), specs)  # against the GPUs actually here
        refresh()
        commits = sorted({spec["commit"] for spec in specs.values()}) or plan.get("prepare_commits", [])
        if commits:
            self.retried("the ViT-L weights", lambda: self.ensure_weights(commits[0]))
            refresh()
        for reference in plan.get("verify_inputs", []):
            self.retried(f"inputs/{reference}", lambda: self.ensure_input(reference))
            refresh()
        failed = False
        for index, stage in enumerate(plan["stages"]):
            if self.leaving:
                return "stopped"
            self.stage = index
            jobs = [Job(self, job, specs[job.get("run") or job["bench"]]) for job in stage]
            self.jobs += jobs
            for job in jobs:
                marker = self.retried(
                    f"{job.name}: looking for its marker",
                    lambda: next((m for m in ("DONE", "FAILED") if self.store.exists(f"{job.results}/{m}")), None),
                )
                if marker == "DONE":
                    job.state = "done"
                    log(f"{job.name}: already DONE in the store")
                elif marker == "FAILED":
                    job.state = "failed"
                    log(
                        f"{job.name}: marked FAILED in the store. `holotype_aws.py reset --marker-only` lets it resume"
                        " from its newest stored checkpoint; `reset` (with --real-run for a real run) starts it over"
                    )
                else:
                    job.state = "starting"
            self.supervise(jobs)
            # stopped: a job is still open, so a replacement must carry on. A stage that ended in the notice window
            # goes on to the next stage's check above, or, as the last one, ends the plan normally.
            if self.leaving and any(job.state not in ("done", "failed") for job in jobs):
                return "stopped"
            failed = failed or any(job.state == "failed" for job in jobs)
        return "failed" if failed else "finished"

    def look(self, job):
        """One look at one job. What goes wrong is that job's alone: the other jobs keep running, and a look that
        failed for a passing reason (the store did not answer) is repeated at the next round."""
        try:
            job.poll()
            job.errors = 0
        except JobError as error:
            job.give_up(str(error))
        except Exception:
            job.errors += 1
            log(f"{job.name}: look {job.errors} in a row failed:\n{traceback.format_exc(limit=4)}")
            # A job whose results are still only on this node is never given up: once the node is gone, so are they.
            # If the store stays away, the idle alarm bounds the cost.
            if job.errors >= MAX_SUPERVISION_ERRORS and job.ended() and not job.unsaved():
                job.give_up(f"{job.errors} looks in a row failed; see the supervisor's log")

    def attempt(self, what, action):
        try:
            action()
        except Exception:
            log(f"{what} failed:\n{traceback.format_exc(limit=4)}")

    def retried(self, what, action):
        """action(), tried again RETRY_TRIES times RETRY_SECONDS apart if a store call or command fails or hangs
        (RuntimeError, timeout). Anything else, such as a JobError, and the last failure propagate."""
        for attempt in range(1, RETRY_TRIES + 1):
            try:
                return action()
            except (RuntimeError, subprocess.TimeoutExpired):
                if attempt == RETRY_TRIES or self.leaving:
                    raise
                log(f"{what}: try {attempt} of {RETRY_TRIES} failed, again in {RETRY_SECONDS} s:\n"
                    f"{traceback.format_exc(limit=2)}")  # fmt: skip
                self.pause(RETRY_SECONDS)

    def pause(self, seconds):
        """Sleep, but notice a stop signal within a second (time.sleep goes on sleeping after a handled signal)."""
        end = time.time() + seconds
        while not self.stop and time.time() < end:
            time.sleep(min(1, max(end - time.time(), 0)))

    def supervise(self, jobs):
        """Look at the stage's jobs until none is active or the node is told to stop."""
        last_sync = 0
        while any(job.active for job in jobs) and not self.stop:
            if not self.spot_notice:
                self.spot_notice = self.metadata("spot/instance-action")
                if self.spot_notice:
                    log(f"Spot interruption notice: {self.spot_notice}; saving every complete checkpoint now")
                    last_sync, self.spot_notice_seen = 0, time.time()
            elif time.time() - self.spot_notice_seen > SPOT_NOTICE_SECONDS:  # no new launches while it stands
                log(f"Spot notice {self.spot_notice}: still running {SPOT_NOTICE_SECONDS} s later, carrying on")
                self.spot_notice = None
            for job in jobs:
                if not self.stop:
                    self.look(job)
            if time.time() - last_sync >= self.sync_seconds and not self.stop:
                for job in jobs:
                    if job.state == "running":
                        self.attempt(f"{job.name}: copying logs to the store", job.sync)
                self.attempt("writing the node status", lambda: self.write_status("running"))
                last_sync = time.time()
            if any(job.active for job in jobs):
                self.pause(min(self.poll_seconds, 5) if self.spot_notice else self.poll_seconds)
        if self.stop:
            self.stop_jobs(jobs, "interrupted")

    def stop_jobs(self, jobs, state):
        """End the jobs together, then save what they wrote. Sized to fit the service unit's stop timeout."""
        log(f"ending the jobs ({self.stop or 'supervisor error'})")
        for job in jobs:
            job.signal_stop()
        deadline = time.time() + 20
        for job in jobs:
            job.kill(wait=max(deadline - time.time(), 0))
        for job in jobs:
            if job.active:
                job.save_what_exists(state)

    def scale_to_zero(self):
        """Set the group to zero, retried; raises if every try failed."""
        if self.on_finish == "scale_to_zero" and self.asg:
            log(f"setting the desired capacity of {self.asg} to 0")
            command = ["aws", "autoscaling", "set-desired-capacity", "--auto-scaling-group-name", self.asg]
            self.retried("scaling the group to zero", lambda: run(command + ["--desired-capacity", "0"], timeout=120))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", required=True, help="s3://bucket[/prefix] or a local directory")
    parser.add_argument("--node", required=True, help="name of this node (its folder under nodes/)")
    parser.add_argument("--plan", required=True, help="name of a plan in specs/plans/")
    parser.add_argument("--work", default="/opt/holotype/work", help="scratch directory for code, inputs and runs")
    parser.add_argument("--python", help="use this interpreter instead of building the conda environment (dry runs)")
    parser.add_argument("--hf-home", help="use this Hugging Face cache instead of the store's copy (dry runs)")
    parser.add_argument("--asg", help="Auto Scaling group to scale to zero when the plan has ended")
    parser.add_argument("--on-finish", choices=("scale_to_zero", "keep"), default="scale_to_zero")
    parser.add_argument("--poll", type=int, default=30, help="seconds between looks at the jobs")
    parser.add_argument("--sync", type=int, default=300, help="seconds between copies of logs and status to the store")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="extra environment for jobs")
    parser.add_argument("--log-file", action="append", default=[], help="copy this file to nodes/<node>/ at every sync")
    args = parser.parse_args(argv)

    node = Node(args)

    def on_signal(number, _frame):
        node.stop = signal.Signals(number).name

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        outcome = node.run_plan()
    except Exception:
        log(f"supervisor error:\n{traceback.format_exc()}")
        # An error while the instance is going away (a signal cut a download short, ...) is part of the stop: the
        # plan has not ended, and the group must keep its capacity so that a replacement resumes it.
        outcome = "stopped" if node.leaving else "error"
        if outcome == "error":
            node.error = f"{now()}\n{traceback.format_exc()}"
        node.stop_jobs(node.jobs, "interrupted")
    log(f"plan {node.plan_name}: {outcome}")  # before the last status write, which copies the log to the store
    node.attempt("writing the node status", lambda: node.write_status(outcome))
    if outcome != "stopped":  # stopped: the instance is going away or a person is taking over
        try:
            node.scale_to_zero()
        except Exception:
            # 1: the service unit runs the supervisor again; it finds the plan ended and tries this again
            log(f"scaling the group to zero failed:\n{traceback.format_exc(limit=4)}")
            return 1
    # 3 = the plan ended but not cleanly; the service unit does not restart on it (it would only repeat the ending)
    return 0 if outcome in ("finished", "stopped") else 3


if __name__ == "__main__":
    sys.exit(main())
