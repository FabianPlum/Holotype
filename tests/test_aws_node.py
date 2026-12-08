"""The AWS node supervisor (hpc_files/aws/node/holotype_node.py): what it must not get wrong on an unattended node."""

import glob
import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import zipfile

import pytest

AWS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hpc_files", "aws")
sys.path.insert(0, os.path.join(AWS, "node"))

import holotype_node as hn  # noqa: E402


def _load(kind):
    return {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(AWS, kind, "*.json")))}


SPECS, PLANS, CONFIGS = _load("runs"), _load("plans"), _load("configs")
SCALE_TO_ZERO = hn.Node.scale_to_zero  # the real one, for tests that replaced it


def test_shipped_plans_keep_the_samples_per_step_and_fit_the_gpus():
    for spec in SPECS.values():
        with open(os.path.join(AWS, "configs", spec["config"]), "rb") as f:
            assert hashlib.md5(f.read()).hexdigest() == spec["config_md5"], spec["config"]
    assert len(PLANS) >= 4
    for plan in PLANS.values():
        hn.check_plan(plan, SPECS)

    mono, stick = SPECS["sticks_mono_fold2"], SPECS["sticks_fold2_cooldown"]
    job = {"run": "sticks_fold2_cooldown", "gpus": [0, 1, 2, 3], "port": 29500, "batch_size": 32}
    with pytest.raises(ValueError, match="128 samples per optimizer step"):  # accumulation forgotten
        hn.check_job(stick, job)
    with pytest.raises(ValueError, match="GiB"):  # 32 x 5 views does not fit a 40 GB card
        hn.check_job(stick, dict(job, gradient_accumulation_steps=2), gpu_mem_gib=40)
    with pytest.raises(ValueError, match="ignores gradient_accumulation_steps"):  # the run's commit predates it
        hn.check_job(mono, dict(job, run="sticks_mono_fold2", gradient_accumulation_steps=2))
    with pytest.raises(ValueError, match="given to two jobs"):
        hn.check_plan({"gpus": 8, "stages": [[dict(job, gradient_accumulation_steps=2)] * 2]}, SPECS)
    with pytest.raises(ValueError, match="only allowed in smoke jobs"):
        hn.check_job(stick, dict(job, gradient_accumulation_steps=2, overrides={"training.num_epochs": 601}))


def test_localised_configs_change_only_paths_and_batch_settings():
    for name, spec in SPECS.items():
        original = CONFIGS[name]
        job = {"run": name, "gpus": [0, 1], "batch_size": 3, "gradient_accumulation_steps": 5}
        resume = "/work/inputs/" + spec["resume_from"] if spec["resume_from"] else None
        config = hn.localise_config(original, spec, job, "/work/runs/" + name, "/work/inputs", resume)

        assert config["dataset"]["data_path"] == "/work/inputs/" + spec["inputs"]["dataset.data_path"]
        assert config["smal_model"]["smal_file"] == "/work/inputs/" + spec["inputs"]["smal_model.smal_file"]
        assert config["output"]["checkpoint_dir"] == f"/work/runs/{name}/checkpoints"
        assert (config["training"]["batch_size"], config["training"]["gradient_accumulation_steps"]) == (3, 5)
        if spec["resume_flag"] == "--resume_checkpoint":
            assert config["training"]["resume_checkpoint"] == resume
        assert not [value for value in hn._strings(config) if "/hpcwork" in value]

        # everything else is the CLAIX config, untouched
        changed = ("batch_size", "gradient_accumulation_steps", "resume_checkpoint")
        for section in original:
            if section in ("output", "smal_model", "dataset", "training"):
                continue
            assert config[section] == original[section], section
        assert {k: v for k, v in config["training"].items() if k not in changed} == {
            k: v for k, v in original["training"].items() if k not in changed
        }
        assert {k: v for k, v in config["output"].items() if not k.endswith("_dir")} == {
            k: v for k, v in original["output"].items() if not k.endswith("_dir")
        }

    with pytest.raises(ValueError, match="paths of another machine"):
        stale = json.loads(json.dumps(CONFIGS["sticks_fold2_cooldown"]))
        stale["training"]["init_checkpoint"] = "/hpcwork/rwth2151/runs/x.pth"
        spec = SPECS["sticks_fold2_cooldown"]
        hn.localise_config(stale, spec, {"batch_size": 32}, "/work/runs/x", "/work/inputs", "/work/inputs/c.pth")


MULTIVIEW_LOG = """\
[Rank 0] Initializing distributed: WORLD_SIZE=4, LOCAL_RANK/GPU=0, MASTER=10.0.0.1:29500
[Rank 0] Successfully initialized NCCL process group
[Rank 1] Successfully initialized NCCL process group
[Rank 2] Successfully initialized NCCL process group
[Rank 3] Successfully initialized NCCL process group
Resuming training from epoch 600 (checkpoint was at epoch 599)
Validating:  98%|#########8| 39/40 [00:37<00:00,  2.93it/s]\rValidating: 100%|##########| 40/40 [00:39<00:00,  1.00it/s]
DDP replicas after epoch 600: identical

Epoch 600 Summary:
  Train Loss: 0.0001
  LR (curriculum): 1.00e-05
Warning: non-finite gradients after mini-batch 7, optimizer step skipped (1 this epoch)
DDP replicas after epoch 601: identical

Epoch 601 Summary:
  LR (curriculum): 1.00e-05
"""

SINGLEVIEW_LOG = """\
  World size: 8
  backbone: lr 2e-06, 303,301,632 parameters
Epoch 0:
  Train Loss = 0.405275, Val Loss = 0.057757, LR = 2.00e-05
Failed to compute rendered joints for batch 3
"""


def test_health_checks_read_both_trainers_logs():
    facts = hn.parse_log(MULTIVIEW_LOG)
    assert (facts["epoch"], facts["resumed_at"], facts["world_size"], facts["first_lr"]) == (601, 600, 4, "1.00e-05")
    assert (facts["replica_checks"], facts["replicas_differ"], facts["skipped_steps"]) == (2, 0, 1)
    assert hn.health_problems(facts, expect_resume=600, world_size=4, expect_first_lr=1e-05) == []
    problems = hn.health_problems(facts, expect_resume=605, world_size=8, expect_first_lr=5e-06)
    assert len(problems) == 4  # wrong first learning rate, resume epoch, world size and number of NCCL ranks

    facts = hn.parse_log(SINGLEVIEW_LOG)
    assert (facts["epoch"], facts["world_size"], facts["first_lr"], facts["rendered_failures"]) == (0, 8, "2.00e-05", 1)
    assert "keypoint losses were dropped" in hn.health_problems(facts, None, 8, 2e-05)[0]
    assert hn.health_problems(facts, None, 8, 2e-05, expect_first_backbone_lr=2e-06) == [
        "'Failed to compute rendered' x1: keypoint losses were dropped"
    ]
    assert "first backbone learning rate 2e-06" in hn.health_problems(facts, None, 8, 2e-05, 2e-05)[0]
    assert (
        "identical" in MULTIVIEW_LOG
        and hn.parse_log(MULTIVIEW_LOG.replace("601: identical", "601: DIFFER"))["replicas_differ"]
    )

    # what a run that looks alive can hide: a silent fall-back to gloo, a rank missing, a resume that did not happen
    gloo = MULTIVIEW_LOG.replace(
        "[Rank 3] Successfully initialized NCCL process group", "[Rank 3] Successfully initialized with gloo backend!"
    )
    assert hn.health_problems(hn.parse_log(gloo), 600, 4, 1e-05) == [
        "NCCL did not initialise: the run fell back to the gloo backend"
    ]
    three = MULTIVIEW_LOG.replace("[Rank 3] Successfully initialized NCCL process group\n", "")
    assert hn.health_problems(hn.parse_log(three), 600, 4, 1e-05) == ["3 ranks initialised NCCL, expected 4"]
    fresh = MULTIVIEW_LOG.replace("Resuming training from epoch 600 (checkpoint was at epoch 599)\n", "")
    assert "no 'Resuming training from epoch' line" in hn.health_problems(hn.parse_log(fresh), 600, 4, 1e-05)[0]

    # the status shows the last lines that say something, not the tail of a progress bar, but keeps what was
    # printed onto an open bar
    assert hn.tail_lines(MULTIVIEW_LOG + "Epoch 602:  90%|####    | 36/40 [00:10<00:01,  3.1it/s]\r", 1) == [
        "LR (curriculum): 1.00e-05"
    ]
    glued = (
        "Epoch 602:  75%|###  | 30/40 [00:30<00:10,  1.0it/s, loss=0.0001, kp2d=0.0010]Warning: non-finite gradients"
    )
    assert hn.tail_lines(MULTIVIEW_LOG + glued + "\n", 2) == [
        "LR (curriculum): 1.00e-05",
        "Warning: non-finite gradients",
    ]


FAKE_TRAINER = '''
"""Stands in for a trainer: writes a checkpoint per epoch, dies once after its second epoch, then finishes.
FAKE_TRAINER=hang: stays in its first epoch with a worker in a session of its own, as torchrun's are.
FAKE_TRAINER=orphan: starts such a worker, then the launcher dies at once and leaves it behind.
FAKE_TRAINER=diverge: reports divergence after its first epoch and exits.
FAKE_TRAINER=fail_after_final: exits with an error after the final model is written."""
import argparse, json, os, subprocess, sys, time, zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--config")
parser.add_argument("--resume_checkpoint")
args = parser.parse_args()
config = json.load(open(args.config))
assert os.path.isfile(config["dataset"]["data_path"]) and os.path.isfile(config["smal_model"]["smal_file"])
assert config["training"]["batch_size"] == 4 and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
start = int(os.path.basename(args.resume_checkpoint)[len("checkpoint_epoch_"):-4]) + 1
assert zipfile.ZipFile(args.resume_checkpoint).read("epoch") == str(start - 1).encode()
out = config["output"]["checkpoint_dir"] + "_fold2"
os.makedirs(out, exist_ok=True)
mode = os.environ.get("FAKE_TRAINER")
print(f"Resuming training from epoch {start} (checkpoint was at epoch {start - 1})")
if mode == "orphan":
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    with open(os.path.join(out, f"orphan_{os.getpid()}.pid"), "w") as f:
        f.write(str(worker.pid))
    os._exit(1)
for epoch in range(start, config["training"]["num_epochs"]):
    print(f"Epoch {epoch} Summary:\\n  LR (curriculum): 1.00e-05", flush=True)
    with zipfile.ZipFile(os.path.join(out, f"checkpoint_epoch_{epoch:04d}.pth"), "w") as archive:
        archive.writestr("epoch", str(epoch))
    if mode == "diverge":
        sys.exit("Training diverged: loss is NaN")
    if epoch == 601 and start == 600:
        with open(os.path.join(out, "checkpoint_epoch_0602.pth"), "wb") as cut_off:
            cut_off.write(b"PK half a checkpoint")
        sys.exit("killed")
    if mode == "hang":
        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
        with open(os.path.join(out, "worker.pid"), "w") as f:
            f.write(str(worker.pid))
        time.sleep(120)
with zipfile.ZipFile(os.path.join(out, "final_model.pth"), "w") as archive:
    archive.writestr("epoch", "final")
if mode == "fail_after_final":
    sys.exit("closing evaluation failed")
'''


def _node(tmp_path, monkeypatch):
    """A local store with one fake run (epochs 600 to 603 from a stored e599) and the supervisor's arguments."""
    store, work, source = tmp_path / "store", tmp_path / "work", tmp_path / "source"
    (source / "fake").mkdir(parents=True)
    (source / "fake" / "__init__.py").write_text("")
    (source / "fake" / "trainer.py").write_text(textwrap.dedent(FAKE_TRAINER))
    (store / "code").mkdir(parents=True)
    subprocess.run(["tar", "-czf", str(store / "code" / "abc.tar.gz"), "-C", str(source), "."], check=True)

    inputs = {"datasets/d.h5": b"data", "models/m.pkl": b"model"}
    for key, content in inputs.items():
        (store / "inputs" / key).parent.mkdir(parents=True, exist_ok=True)
        (store / "inputs" / key).write_bytes(content)
    resume = store / "inputs" / "checkpoints" / "checkpoint_epoch_0599.pth"
    resume.parent.mkdir(parents=True)
    with zipfile.ZipFile(resume, "w") as archive:
        archive.writestr("epoch", "599")
    sums = {key: hashlib.sha256(content).hexdigest() for key, content in inputs.items()}
    sums["checkpoints/checkpoint_epoch_0599.pth"] = hn.sha256_file(str(resume))
    (store / "inputs" / "SHA256SUMS").write_text("".join(f"{digest}  {key}\n" for key, digest in sums.items()))

    config = json.dumps(dict(CONFIGS["sticks_fold2_cooldown"], training={"num_epochs": 604, "resume_checkpoint": "/x"}))
    spec = dict(
        SPECS["sticks_fold2_cooldown"],
        commit="abc",
        trainer="fake.trainer",
        config="run.json",
        config_md5=hashlib.md5(config.encode()).hexdigest(),
        inputs={"dataset.data_path": "datasets/d.h5", "smal_model.smal_file": "models/m.pkl"},
        resume_from="checkpoints/checkpoint_epoch_0599.pth",
        samples_per_step=4,
        last_epoch=603,
    )
    plan = {"gpus": 1, "stages": [[{"run": "run", "gpus": [0], "port": 1, "batch_size": 4}]]}
    for key, content in (
        ("specs/configs/run.json", config),
        ("specs/runs/run.json", spec),
        ("specs/plans/p.json", plan),
    ):
        (store / key).parent.mkdir(parents=True, exist_ok=True)
        (store / key).write_text(content if isinstance(content, str) else json.dumps(content))
    (store / "tools" / "node").mkdir(parents=True)
    (store / "tools" / "node" / "placeholder.txt").write_text("")

    monkeypatch.setattr(hn, "CHECK_ENV", "print('ENV {\"gpus\": 1}')")
    monkeypatch.setattr(hn, "KEEP_LOCAL_CHECKPOINTS", 1)
    handlers = []  # main() registers its stop handler here, which leaves pytest's own Ctrl-C handling alone
    monkeypatch.setattr(hn.signal, "signal", lambda number, handler: handlers.append(handler))
    arguments = ["--store", str(store), "--node", "n", "--plan", "p", "--work", str(work)]
    arguments += ["--python", sys.executable, "--hf-home", str(tmp_path), "--poll", "0", "--sync", "0"]
    return store, work, arguments, handlers


def test_a_killed_job_resumes_from_the_newest_complete_checkpoint_in_the_store(tmp_path, monkeypatch):
    store, work, arguments, _ = _node(tmp_path, monkeypatch)
    assert hn.main(arguments) == 0

    results = store / "results" / "run"
    stored = sorted(os.listdir(results / "checkpoints"))
    assert stored == [f"checkpoint_epoch_060{e}.pth" for e in range(4)] + ["final_model.pth"]  # no cut-off e602 copy
    marker = json.loads((results / "DONE").read_text())
    status = json.loads((results / "status.json").read_text())
    assert (status["state"], status["facts"]["resumed_at"], marker["launches"]) == ("done", 602, 2)
    relaunch = ["launch 1 ended with exit code 1 (newest stored epoch 601)"]  # a relaunch is never silent
    assert status["problems"] == marker["problems"] == relaunch
    logs = sorted(os.listdir(results / "files" / "logs"))
    assert len(logs) == 2 and "killed" in (results / "files" / "logs" / logs[0]).read_text()
    kept = os.listdir(work / "runs" / "run" / "checkpoints_fold2")  # the node keeps the newest and what it resumed from
    assert "checkpoint_epoch_0603.pth" in kept and "checkpoint_epoch_0600.pth" not in kept
    assert json.loads((store / "nodes" / "n" / "status.json").read_text())["state"] == "finished"

    # a node started again with the same plan finds the job DONE and launches nothing
    assert hn.main(arguments) == 0
    assert len(os.listdir(results / "files" / "logs")) == 2


def _gone(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def test_a_stopped_node_saves_its_work_and_leaves_the_plan_open(tmp_path, monkeypatch):
    """A Spot interruption or `stop` is not the job's failure: nothing is marked, the group keeps its capacity."""
    store, work, arguments, handlers = _node(tmp_path, monkeypatch)
    results = store / "results" / "run"
    scaled = []
    monkeypatch.setattr(hn.Node, "scale_to_zero", lambda self: scaled.append(self.name))
    monkeypatch.setattr(hn, "SETTLE_SECONDS", 0)

    def stop_once_a_checkpoint_is_stored():
        deadline = time.time() + 60
        while not (results / "checkpoints" / "checkpoint_epoch_0600.pth").exists() and time.time() < deadline:
            time.sleep(0.05)
        handlers[0](signal.SIGTERM, None)

    threading.Thread(target=stop_once_a_checkpoint_is_stored, daemon=True).start()
    began = time.time()
    assert hn.main(arguments + ["--env", "FAKE_TRAINER=hang"]) == 0
    assert time.time() - began < 60
    assert not (results / "DONE").exists() and not (results / "FAILED").exists() and scaled == []
    assert json.loads((results / "status.json").read_text())["state"] == "interrupted"
    assert json.loads((store / "nodes" / "n" / "status.json").read_text())["state"] == "stopped"
    worker = int((work / "runs" / "run" / "checkpoints_fold2" / "worker.pid").read_text())
    deadline = time.time() + 10
    while not _gone(worker) and time.time() < deadline:
        time.sleep(0.05)
    assert _gone(worker)  # the trainer's worker, in a session of its own, went with it

    # The replacement node resumes from the stored e600. Its trainer fails after the final model is written, and the
    # store refuses the DONE marker once: the run is finished all the same, recorded once, with the exit code noted.
    write_text, refused = hn.LocalStore.write_text, []

    def refuse_done_once(self, key, text):
        if key.endswith("/DONE") and not refused:
            refused.append(key)
            raise RuntimeError("the store did not answer")
        write_text(self, key, text)

    monkeypatch.setattr(hn.LocalStore, "write_text", refuse_done_once)
    assert hn.main(arguments + ["--env", "FAKE_TRAINER=fail_after_final"]) == 0
    done = json.loads((results / "DONE").read_text())
    assert refused and (done["launches"], done["problems"]) == (1, ["exit code 1 after the final model was written"])
    status = json.loads((results / "status.json").read_text())
    assert (status["state"], status["facts"]["resumed_at"]) == ("done", 601)
    assert "final_model.pth" in os.listdir(results / "checkpoints") and scaled == ["n"]


def test_a_spot_notice_turns_a_trainer_exit_into_an_interruption(tmp_path, monkeypatch):
    """After the notice the instance is going away: a trainer that ends then is not relaunched, not marked, and the
    group keeps its capacity so that a replacement resumes the run."""
    store, _, arguments, _ = _node(tmp_path, monkeypatch)
    results = store / "results" / "run"
    scaled, asked = [], []
    monkeypatch.setattr(hn.Node, "scale_to_zero", lambda self: scaled.append(self.name))

    def metadata(self, path):  # the notice arrives right after the first launch
        if path != "spot/instance-action":
            return None
        asked.append(path)
        return '{"action": "terminate"}' if len(asked) > 1 else None

    monkeypatch.setattr(hn.Node, "metadata", metadata)
    monkeypatch.setattr(hn, "SPOT_NOTICE_SECONDS", 10)  # a relaunch that waits for the notice to lapse fails, not hangs
    assert hn.main(arguments) == 0
    status = json.loads((results / "status.json").read_text())
    assert (status["state"], status["launches"]) == ("interrupted", 1)
    assert not (results / "DONE").exists() and not (results / "FAILED").exists() and scaled == []
    assert sorted(os.listdir(results / "checkpoints")) == ["checkpoint_epoch_0600.pth", "checkpoint_epoch_0601.pth"]
    assert json.loads((store / "nodes" / "n" / "status.json").read_text())["state"] == "stopped"


def test_divergence_fails_at_once_and_a_dead_launcher_leaves_no_workers(tmp_path, monkeypatch):
    store, work, arguments, _ = _node(tmp_path, monkeypatch)
    results = store / "results" / "run"
    monkeypatch.setattr(hn.Node, "scale_to_zero", lambda self: None)

    # the trainer stopped itself as diverged: FAILED after one launch, reported once
    assert hn.main(arguments + ["--env", "FAKE_TRAINER=diverge"]) == 3
    failed = json.loads((results / "FAILED").read_text())
    assert (failed["launches"], failed["reason"]) == (1, "the trainer stopped itself: training diverged")
    assert json.loads((results / "status.json").read_text())["problems"] == [failed["reason"]]

    # A launcher that dies at once leaves a worker in a session of its own, which no look sees below it. Three such
    # launches without a checkpoint fail the job; every worker is gone. A failed scale-to-zero ends the supervisor
    # with 1, which the service unit restarts.
    (results / "FAILED").unlink()
    run, refused = hn.run, []

    def no_autoscaling(command, **kwargs):
        if command[0] == "aws":
            refused.append(command)
            raise RuntimeError("the autoscaling endpoint did not answer")
        return run(command, **kwargs)

    monkeypatch.setattr(hn, "run", no_autoscaling)
    monkeypatch.setattr(hn.Node, "scale_to_zero", SCALE_TO_ZERO)
    monkeypatch.setattr(hn, "RETRY_TRIES", 2)
    monkeypatch.setattr(hn, "RETRY_SECONDS", 0)
    assert hn.main(arguments + ["--env", "FAKE_TRAINER=orphan", "--asg", "group"]) == 1
    assert len(refused) == 2  # tried again before giving the ending back to the service unit
    assert json.loads((results / "FAILED").read_text())["launches"] == 3
    orphans = glob.glob(str(work / "runs" / "run" / "checkpoints_fold2" / "orphan_*.pid"))
    assert len(orphans) == 3
    deadline = time.time() + 10
    while not all(_gone(int(open(p).read())) for p in orphans) and time.time() < deadline:
        time.sleep(0.05)
    assert all(_gone(int(open(p).read())) for p in orphans)


def test_a_smoke_job_fails_on_its_first_launch_without_progress_after_waiting_for_the_gpus(
    tmp_path, monkeypatch, capsys
):
    """A plan job's own max_restarts applies (the smoke plans use 0), and a GPU count short at boot is waited for."""
    store, _, arguments, _ = _node(tmp_path, monkeypatch)
    results = store / "results" / "run"
    plan = json.loads((store / "specs" / "plans" / "p.json").read_text())
    plan["stages"][0][0].update(max_restarts=0, stall_minutes=5)
    (store / "specs" / "plans" / "p.json").write_text(json.dumps(plan))
    calls = tmp_path / "check_env_calls"  # the first look at the GPUs finds none, the second finds the one needed
    check = (
        "import pathlib; p = pathlib.Path(%r); n = len(p.read_text()) if p.exists() else 0; p.write_text('x' * (n + 1))"
    )
    monkeypatch.setattr(hn, "CHECK_ENV", check % str(calls) + "\nprint('ENV {\"gpus\": %d}' % min(n, 1))")
    monkeypatch.setattr(hn, "GPU_WAIT_SECONDS", 0)
    fabric = ["GPU 0", "    Fabric", "        State : In Progress"]  # nvidia-smi -q; the GPU report gets nothing
    monkeypatch.setattr(hn.Node, "smi", lambda self, arguments: fabric if arguments == ["-q"] else [])
    monkeypatch.setattr(hn.Node, "scale_to_zero", lambda self: None)

    assert hn.main(arguments + ["--env", "FAKE_TRAINER=orphan"]) == 3
    assert calls.read_text() == "xx"
    out = capsys.readouterr().out
    assert "PyTorch sees 0 of 1 GPUs, waiting (1/10)" in out and "Fabric | State : In Progress" in out
    assert json.loads((results / "FAILED").read_text())["launches"] == 1


def test_the_benchmark_wrapper_reaches_the_split_function_of_either_code_generation(tmp_path):
    """The wrapper replaces benchmark_model.split_dataset; the runs' commits call split_dataset_from_settings."""
    code, tool = tmp_path / "code", tmp_path / "tool.py"
    (code / "smal_fitter" / "neuralSMIL").mkdir(parents=True)
    (code / "smal_fitter" / "__init__.py").write_text("")
    (code / "smal_fitter" / "neuralSMIL" / "__init__.py").write_text("")
    module = (
        "def {name}(dataset):\n    return ['train', 'val', 'test']\n\ndef main():\n    print('scored', {name}('d'))\n"
    )
    tool.write_text(
        "import sys\nimport smal_fitter.neuralSMIL.benchmark_model as bm\noriginal = bm.split_dataset\n"
        "bm.split_dataset = lambda *a, **k: original(*a, **k)[1:2]\nprint(sys.argv[1:])\nbm.main()\n"
    )
    for name in ("split_dataset", "split_dataset_from_settings"):
        (code / "smal_fitter" / "neuralSMIL" / "benchmark_model.py").write_text(module.format(name=name))
        command = [sys.executable, "-c", hn.BENCH_SHIM, str(code), str(tool), "out", "--split=val"]
        output = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
        assert output.stdout.splitlines() == ["['out', '--split=val']", "scored ['val']"], (name, output.stderr)
