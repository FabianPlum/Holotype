#!/usr/bin/env python3
"""Workstation side of Holotype training on AWS: stage inputs, deploy the stacks, start nodes, follow the runs.

    python hpc_files/aws/holotype_aws.py deploy-base
    python hpc_files/aws/holotype_aws.py deploy-budget --email you@example.org --limit 3000
    python hpc_files/aws/holotype_aws.py stage --inputs-from ~/data --inputs-from /path/to/checkpoints_parent
    python hpc_files/aws/holotype_aws.py deploy-node a --plan one_node_8x80gb --instance-type p5.48xlarge --market spot
    python hpc_files/aws/holotype_aws.py start a
    python hpc_files/aws/holotype_aws.py status
    python hpc_files/aws/holotype_aws.py fetch sticks_fold2_cooldown --to /results --checkpoints 0749,final
    python hpc_files/aws/holotype_aws.py stop a
    python hpc_files/aws/holotype_aws.py reset smoke_sticks_fold2_cooldown --yes

The AWS profile and Region come from --profile / --region (defaults: $AWS_PROFILE or "holotype", us-east-2). The
bucket is read from the base stack; --store names another store, e.g. a local directory for a dry run with
node/holotype_node.py. See hpc_files/aws/README.md.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "node"))

import holotype_node as node  # noqa: E402

BASE_STACK = "holotype-training-base"
BUDGET_STACK = "holotype-training-budget"
BUDGET_REGION = "us-east-1"  # the only Region whose CloudFormation can create AWS::Budgets::Budget
IMAGE_RECORD = "specs/ami.json"
SHA_CACHE = os.path.expanduser("~/.cache/holotype_aws_sha256.json")


class Cloud:
    """The AWS CLI with the chosen profile and Region."""

    def __init__(self, args):
        self.args = args
        self.aws = self.cli(args.region)
        self._outputs = None

    def cli(self, region):
        return ["aws", "--profile", self.args.profile, "--region", region]

    def call(self, *command, query=None):
        full = self.aws + list(command) + (["--query", query] if query else []) + ["--output", "json"]
        text = node.run(full)
        return json.loads(text) if text.strip() else None

    def stack(self, name, region=None):
        """A stack as describe-stacks shows it, or None if there is none."""
        command = self.cli(region or self.args.region) + ["cloudformation", "describe-stacks", "--stack-name", name]
        result = subprocess.run(command + ["--output", "json"], capture_output=True, text=True)
        if result.returncode != 0:
            if "does not exist" in result.stderr:
                return None
            sys.exit(f"describe-stacks {name} failed: {result.stderr.strip()}")
        return json.loads(result.stdout)["Stacks"][0]

    def base_outputs(self):
        if self._outputs is None:
            stack = self.stack(BASE_STACK)
            if stack is None:
                sys.exit(f"no {BASE_STACK} stack in {self.args.region}: run deploy-base first, or pass --store")
            if not stack.get("Outputs"):
                sys.exit(
                    f"{BASE_STACK} is in state {stack['StackStatus']} and has no outputs. REVIEW_IN_PROGRESS: execute"
                    " its change set, or run deploy-base without --review. ROLLBACK_COMPLETE: the first create"
                    " failed; delete the stack (aws cloudformation delete-stack), then run deploy-base again."
                )
            self._outputs = {item["OutputKey"]: item["OutputValue"] for item in stack["Outputs"]}
        return self._outputs

    def store(self):
        location = self.args.store or f"s3://{self.base_outputs()['BucketName']}"
        return node.make_store(location, self.aws, timeout=None)

    def deploy(self, stack, template, parameters, review, region=None):
        """Create or update a stack. A parameter that is not given keeps the stack's value (or the template's
        default on create), so only what the caller was told goes in `parameters`."""
        command = self.cli(region or self.args.region) + ["cloudformation", "deploy", "--stack-name", stack]
        command += ["--template-file", template, "--capabilities", "CAPABILITY_IAM", "--no-fail-on-empty-changeset"]
        command += ["--tags", "Project=holotype"]
        if parameters:
            command += ["--parameter-overrides"] + [f"{key}={value}" for key, value in parameters.items()]
        if review:
            command.append("--no-execute-changeset")
        subprocess.run(command, check=True)
        if review:
            print(
                f"{stack}: change set created, NOTHING deployed. Execute it with `aws cloudformation"
                " execute-change-set --change-set-name <the arn above>`, or run this command again without --review."
            )
        return not review


def load_specs():
    runs = {}
    for path in sorted(glob.glob(os.path.join(HERE, "runs", "*.json"))):
        with open(path) as f:
            runs[os.path.basename(path)[:-5]] = json.load(f)
    return runs


def manifest():
    with open(os.path.join(HERE, "inputs.sha256")) as f:
        return {key.strip(): digest for digest, key in (line.split(None, 1) for line in f if line.strip())}


def cached_sha256(path):
    """sha256 of a local file, remembered by path, size and modification time (the inputs are tens of GB)."""
    try:
        with open(SHA_CACHE) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    stat = os.stat(path)
    tag = f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime_ns}"
    if tag not in cache:
        print(f"  hashing {path}")
        cache[tag] = node.sha256_file(path)
        os.makedirs(os.path.dirname(SHA_CACHE), exist_ok=True)
        with open(SHA_CACHE, "w") as f:
            json.dump(cache, f, indent=1)
    return cache[tag]


def find_input(key, digest, directories):
    """The local file for an input key: <dir>/<key>, <dir>/<key without its first folder> or <dir>/<file name>,
    whichever exists and has the manifest's sha256. The directories are not searched any deeper."""
    relative = [key, key.split("/", 1)[1], os.path.basename(key)]
    for directory in directories:
        for candidate in dict.fromkeys(os.path.join(os.path.expanduser(directory), r) for r in relative):
            if os.path.isfile(candidate) and cached_sha256(candidate) == digest:
                return candidate
    return None


def plan_jobs(plan):
    return [job for stage in plan["stages"] for job in stage]


def group_name(name):
    return f"holotype-node-{name}-asg"


# ---------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------


def cmd_stage(cloud, args):
    store = cloud.store()
    runs = load_specs()
    print(f"staging to {store}")
    store.upload(os.path.join(HERE, "node", "holotype_node.py"), "tools/node/holotype_node.py")
    store.upload(os.path.join(REPO, "hpc_files", "claix", "environment_claix.yml"), "tools/node/environment.yml")
    if args.bench_tool:
        store.upload(args.bench_tool, "tools/node/eval_per_sample.py")
        print(f"  benchmark wrapper: {args.bench_tool} (sha256 {node.sha256_file(args.bench_tool)[:16]})")
    for kind in ("runs", "plans", "configs"):
        for path in sorted(glob.glob(os.path.join(HERE, kind, "*.json"))):
            store.upload(path, f"specs/{kind}/{os.path.basename(path)}")
    for path in args.plan_file:
        store.upload(path, f"specs/plans/{os.path.basename(path)}")
    for commit in sorted({spec["commit"] for spec in runs.values()}):
        key = f"code/{commit}.tar.gz"
        if store.exists(key):
            print(f"  {key}: already in the store")
            continue
        with tempfile.TemporaryDirectory() as scratch:
            archive = os.path.join(scratch, "code.tar.gz")
            node.run(["git", "-C", REPO, "archive", "--format=tar.gz", "-o", archive, commit])
            store.upload(archive, key)
        print(f"  {key}: uploaded")
    sums = manifest()
    store.write_text("inputs/SHA256SUMS", "".join(f"{digest}  {key}\n" for key, digest in sums.items()))
    if args.skip_inputs:
        return
    wanted = set(sums)
    if args.runs:
        wanted = set()
        for name in args.runs.split(","):
            wanted |= set(runs[name]["inputs"].values()) | ({runs[name]["resume_from"]} - {None})
    missing = []
    for key in sorted(wanted):
        stored = store.exists(f"inputs/{key}")
        path = find_input(key, sums[key], args.inputs_from)
        if stored and not path:
            print(f"  inputs/{key}: already in the store (no local file with the manifest's sha256 to compare it with)")
        elif stored and store.size(f"inputs/{key}") == os.path.getsize(path):
            print(f"  inputs/{key}: already in the store")
        elif not path:
            missing.append(key)
        else:
            why = "the stored object has another size, replacing it with" if stored else "uploading"
            print(f"  inputs/{key}: {why} {path} ({os.path.getsize(path) / 1e9:.2f} GB)")
            store.upload(path, f"inputs/{key}")
    if missing:
        sys.exit("no local file with the manifest's sha256 for: " + ", ".join(missing) + " (see --inputs-from)")


def cmd_deploy_base(cloud, args):
    parameters = {}
    existing = cloud.stack(BASE_STACK)
    if args.vpc or existing is None or existing["StackStatus"] == "REVIEW_IN_PROGRESS":
        vpc = args.vpc or cloud.call(
            "ec2", "describe-vpcs", "--filters", "Name=is-default,Values=true", query="Vpcs[0].VpcId"
        )
        if not vpc:
            sys.exit("no default VPC in this Region: pass --vpc")
        parameters["VpcId"] = vpc
    cloud.deploy(BASE_STACK, os.path.join(HERE, "cfn", "holotype-training-base.yaml"), parameters, args.review)


def cmd_deploy_budget(cloud, args):
    """The cost alert is a stack of its own in us-east-1, whatever Region the nodes run in."""
    parameters = {"BudgetEmail": args.email, "BudgetLimitUsd": args.limit}
    parameters = {key: value for key, value in parameters.items() if value is not None}
    if cloud.stack(BUDGET_STACK, BUDGET_REGION) is None and not args.email:
        sys.exit("--email is needed to create the budget")
    template = os.path.join(HERE, "cfn", "holotype-training-budget.yaml")
    cloud.deploy(BUDGET_STACK, template, parameters, args.review, region=BUDGET_REGION)


def public_subnets(cloud, vpc):
    """{subnet: zone} of the VPC's subnets whose route table sends 0.0.0.0/0 to an internet gateway."""
    tables = cloud.call("ec2", "describe-route-tables", "--filters", f"Name=vpc-id,Values={vpc}", query="RouteTables")
    subnets = cloud.call(
        "ec2", "describe-subnets", "--filters", f"Name=vpc-id,Values={vpc}", query="Subnets[].[SubnetId,AvailabilityZone]"
    )  # fmt: skip

    def to_internet(table):
        return any(
            route.get("DestinationCidrBlock") == "0.0.0.0/0" and str(route.get("GatewayId")).startswith("igw-")
            for route in table["Routes"]
        )

    explicit = {a["SubnetId"]: to_internet(t) for t in tables for a in t["Associations"] if a.get("SubnetId")}
    main = any(to_internet(t) for t in tables if any(a.get("Main") for a in t["Associations"]))
    return {subnet: zone for subnet, zone in subnets if explicit.get(subnet, main)}


def choose_image(cloud, store, args):
    """The nodes' AMI: (id, root device, name). The parameter's "latest" moves about weekly, so the id is resolved
    once and recorded in the store; later deploys reuse it, and the image a smoke test ran on is the image of the
    runs. --refresh-ami resolves again, --image-id names one."""
    record = json.loads(store.read_text(IMAGE_RECORD)) if store.exists(IMAGE_RECORD) else None
    if args.image_id:
        image, source = args.image_id, "--image-id"
    elif record and not args.refresh_ami:
        image, source = record["image"], f"recorded {record['recorded']}"
    else:
        image = cloud.call("ssm", "get-parameter", "--name", args.image_parameter, query="Parameter.Value")
        source = args.image_parameter
    described = cloud.call("ec2", "describe-images", "--image-ids", image, query="Images[0].[RootDeviceName,Name]")
    if not described:
        sys.exit(f"AMI {image} ({source}) is not available any more: pass --refresh-ami and repeat the smoke test")
    root, name = described
    if not args.review and (not record or record["image"] != image):
        record = {"image": image, "name": name, "from": source, "recorded": node.now()}
        store.write_text(IMAGE_RECORD, json.dumps(record, indent=2) + "\n")
        print(f"AMI {image} recorded in {IMAGE_RECORD}")
    return image, root, name


def cmd_deploy_node(cloud, args):
    outputs = cloud.base_outputs()
    stack = f"holotype-node-{args.name}"
    group = cloud.call(
        "autoscaling", "describe-auto-scaling-groups", "--auto-scaling-group-names", group_name(args.name),
        query="AutoScalingGroups[].[DesiredCapacity,length(Instances)]",
    )  # fmt: skip
    if group and (group[0][0] or group[0][1]) and not args.force:
        sys.exit(
            f"node {args.name} is running (desired capacity {group[0][0]}, {group[0][1]} instance(s)). A deploy now"
            " changes what its replacement runs after a Spot interruption, and a change of market or subnets"
            f" replaces the running instance. Run `stop {args.name}` first, or pass --force."
        )
    store = cloud.store()
    if not store.exists(f"specs/plans/{args.plan}.json"):
        sys.exit(f"specs/plans/{args.plan}.json is not in the store: run stage (or bench-plan) first")
    offered = cloud.call(
        "ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
        "--filters", f"Name=instance-type,Values={args.instance_type}", query="InstanceTypeOfferings[].Location",
    )  # fmt: skip
    if args.subnets:
        chosen = args.subnets.split(",")
    else:
        vpc = cloud.call(
            "ec2", "describe-security-groups", "--group-ids", outputs["NodeSecurityGroupId"],
            query="SecurityGroups[0].VpcId",
        )  # fmt: skip
        chosen = sorted(subnet for subnet, zone in public_subnets(cloud, vpc).items() if zone in offered)
        if not chosen:
            sys.exit(
                f"{args.instance_type} is offered in {sorted(offered)}, but {vpc} has no subnet with a route to an"
                " internet gateway in those zones (see --subnets)"
            )
    image, root, image_name = choose_image(cloud, store, args)
    print(f"{args.instance_type}: zones {sorted(offered)}; subnets {chosen}")
    print(f"AMI {image}: {image_name} (root device {root})")
    parameters = {
        "NodeName": args.name,
        "PlanName": args.plan,
        "BucketName": outputs["BucketName"],
        "NodeInstanceProfileArn": outputs["NodeInstanceProfileArn"],
        "NodeSecurityGroupId": outputs["NodeSecurityGroupId"],
        "SubnetIds": ",".join(chosen),
        "InstanceType": args.instance_type,
        "Market": args.market,
        "ImageId": image,
        "RootDeviceName": root,
        "OnFinish": args.on_finish,
    }
    template = os.path.join(HERE, "cfn", "holotype-training-node.yaml")
    if cloud.deploy(stack, template, parameters, args.review):
        print(f"{stack} deployed; nothing is started. Start it with: holotype_aws.py start {args.name}")


def set_capacity(cloud, name, capacity):
    cloud.call(
        "autoscaling", "set-desired-capacity", "--auto-scaling-group-name", group_name(name),
        "--desired-capacity", str(capacity),
    )  # fmt: skip
    print(f"{group_name(name)}: desired capacity {capacity}")


def cmd_start(cloud, args):
    """Say what the node will do with each job of its plan, wait out a still-ringing idle alarm, then start it."""
    stack = cloud.stack(f"holotype-node-{args.name}")
    if stack is None or "PlanName" not in {item["ParameterKey"] for item in stack.get("Parameters", [])}:
        sys.exit(f"no deployed stack holotype-node-{args.name} in {args.region}: run deploy-node first")
    plan_name = {item["ParameterKey"]: item["ParameterValue"] for item in stack["Parameters"]}["PlanName"]
    store = cloud.store()
    plan = json.loads(store.read_text(f"specs/plans/{plan_name}.json"))
    print(f"node {args.name}, plan {plan_name}:")
    open_jobs = 0
    for job in plan_jobs(plan):
        name = node.job_name(job)
        marker = next((m for m in ("DONE", "FAILED") if store.exists(f"results/{name}/{m}")), None)
        newest = node.newest_checkpoint(store.list(f"results/{name}/checkpoints/")) if "run" in job else None
        if marker:
            print(f"  {name}: {marker} in the store, will be SKIPPED (`reset {name}` to run it again)")
        elif newest:
            print(f"  {name}: resumes from its stored {os.path.basename(newest)}")
        else:
            print(f"  {name}: starts from the beginning")
        open_jobs += not marker
    if plan["stages"] and not open_jobs and not args.force:
        sys.exit("every job of the plan has a marker: the node would do nothing. `reset` the jobs, or pass --force.")
    alarm = cloud.call(
        "cloudformation", "describe-stack-resource", "--stack-name", stack["StackName"],
        "--logical-resource-id", "IdleAlarm", query="StackResourceDetail.PhysicalResourceId",
    )  # fmt: skip
    waited = 0
    while True:  # an alarm that still rings from the node's last idle hour would set the group back to zero
        state = cloud.call("cloudwatch", "describe-alarms", "--alarm-names", alarm, query="MetricAlarms[0].StateValue")
        if state != "ALARM" or args.force:
            break
        if waited >= 45:
            sys.exit(f"idle alarm {alarm} is still in ALARM after {waited} min: check it, or pass --force")
        print(f"  idle alarm {alarm} is still in ALARM from the last run; waiting for it to clear ({waited} min)")
        time.sleep(60)
        waited += 1
    set_capacity(cloud, args.name, 1)


def cmd_stop(cloud, args):
    set_capacity(cloud, args.name, 0)


def cmd_reset(cloud, args):
    """Delete a job's results (markers, status, logs and checkpoints), so that a node runs it from the beginning.
    Removing only a marker would not do that: the job would resume from its newest stored checkpoint."""
    store = cloud.store()
    for job in args.jobs:
        if not job.startswith(("smoke_", "bench/")) and not args.real_run:
            sys.exit(f"{job} is not a smoke or benchmark job: pass --real-run to delete the results of a real run")
        keys = store.list(f"results/{job}/")
        weights = sum(key.endswith(".pth") for key in keys)
        print(f"results/{job}/: {len(keys)} objects, {weights} of them checkpoints")
        if args.yes and keys:
            store.delete_dir(f"results/{job}")
            print("  deleted")
    if not args.yes:
        print("nothing deleted: pass --yes. Reset a job only while no node is running it.")


def cmd_status(cloud, args):
    store = cloud.store()
    if isinstance(store, node.S3Store):
        groups = cloud.call(
            "autoscaling", "describe-auto-scaling-groups",
            query="AutoScalingGroups[?starts_with(AutoScalingGroupName, 'holotype-node-')]"
            ".[AutoScalingGroupName, DesiredCapacity, Instances[0].InstanceId, Instances[0].LifecycleState]",
        )  # fmt: skip
        for group, desired, instance, state in groups or []:
            print(f"group {group}: desired {desired}, instance {instance or '-'} {state or ''}")
    jobs = []
    for key in store.list("specs/plans/"):
        jobs += [node.job_name(job) for job in plan_jobs(json.loads(store.read_text(key)))]
    node_keys = store.list("nodes/")
    for name in sorted({key.split("/")[1] for key in node_keys}):
        updated = ""
        if f"nodes/{name}/status.json" in node_keys:
            status = json.loads(store.read_text(f"nodes/{name}/status.json"))
            updated = status["updated"]
            print(
                f"node {name}: {status['state']}, plan {status['plan']}, stage {status['stage']}, updated {updated},"
                f" {(status.get('instance') or {}).get('instance-id') or 'no instance id'}"
            )
            if status.get("spot_interruption_notice"):
                print(f"  Spot interruption notice: {status['spot_interruption_notice']}")
            for line in (status.get("error") or "").strip().splitlines()[-8:]:
                print(f"  ERROR: {line}")
        if f"nodes/{name}/bootstrap_failed.log" in node_keys:  # user data gave up before the supervisor ran
            text = store.read_text(f"nodes/{name}/bootstrap_failed.log")
            failed = re.findall(r"bootstrap failed at (\S+): (.*)", text)
            if failed and failed[-1][0] > updated:
                print(
                    f"node {name}: BOOT FAILED at {failed[-1][0]}: {failed[-1][1]} (nodes/{name}/bootstrap_failed.log)"
                )
    for name in dict.fromkeys(jobs):
        if not store.exists(f"results/{name}/status.json"):
            continue
        status = json.loads(store.read_text(f"results/{name}/status.json"))
        facts = status.get("facts") or {}
        marker = next((m for m in ("DONE", "FAILED") if store.exists(f"results/{name}/{m}")), "")
        pace = ""
        if status.get("minutes_per_epoch"):
            pace = f" {status['minutes_per_epoch']} min per epoch, about {status['hours_left']} h left,"
        print(
            f"{name}: {marker or status['state']}, epoch {facts.get('epoch')} of {status.get('last_epoch')},{pace}"
            f" LR {facts.get('lr')}, launches {status['launches']}, newest stored checkpoint"
            f" e{status.get('newest_stored_epoch')}, updated {status['updated']}"
        )
        for problem in status.get("problems") or []:
            print(f"  CHECK: {problem}")
        if args.tail:
            for line in status.get("log_tail") or []:
                print(f"    {line}")


def cmd_fetch(cloud, args):
    store = cloud.store()
    if not store.list(f"results/{args.job}/"):
        sys.exit(f"nothing under results/{args.job}/ in {store}")
    target = os.path.join(os.path.expanduser(args.to), args.job)
    store.download_dir(f"results/{args.job}/files", target)
    wanted = [item.strip() for item in args.checkpoints.split(",") if item.strip()]
    found = set()
    for key in store.list(f"results/{args.job}/checkpoints/"):
        name = os.path.basename(key)
        epoch = node.checkpoint_epoch(name)
        matched = {item for item in wanted if item.isdigit() and int(item) == epoch}
        matched |= {"final"} & set(wanted) if name == "final_model.pth" else set()
        found |= matched
        if (matched or "all" in wanted) and not os.path.exists(os.path.join(target, "checkpoints", name)):
            print(f"  {key}")
            store.download(key, os.path.join(target, "checkpoints", name))
    print(f"{args.job} -> {target}")
    absent = [item for item in wanted if item != "all" and item not in found]
    if absent:
        sys.exit(f"NOT in the store, so not fetched: {', '.join(absent)} (results/{args.job}/checkpoints/)")


def cmd_bench_plan(cloud, args):
    """Write a plan that benchmarks checkpoints, one per GPU: items are run:checkpoint:split, with checkpoint an
    epoch of the run's results, "final", or a store key."""
    store = cloud.store()
    if not store.exists("tools/node/eval_per_sample.py"):
        sys.exit("tools/node/eval_per_sample.py is not in the store: run `stage --bench-tool <path>` first")
    specs = load_specs()
    jobs = []
    for item in args.items:
        run, checkpoint, split = item.split(":")
        if run not in specs:
            sys.exit(f"{item}: no run spec named {run}")
        stored = store.list(f"results/{run}/checkpoints/")
        if checkpoint == "final":
            matches = [key for key in stored if os.path.basename(key) == "final_model.pth"]
        elif checkpoint.isdigit():
            matches = [key for key in stored if node.checkpoint_epoch(key) == int(checkpoint)]
        else:
            matches = [checkpoint] if store.exists(checkpoint) else []
        if not matches:
            sys.exit(f"{item}: no such checkpoint in the store (looked in results/{run}/checkpoints/)")
        jobs.append({"bench": run, "checkpoint": matches[0], "split": split})
    stages = [jobs[i : i + args.gpus] for i in range(0, len(jobs), args.gpus)]
    for stage in stages:
        for gpu, job in enumerate(stage):
            job["gpus"] = [gpu]
    plan = {"name": args.name, "description": "benchmarks", "gpus": args.gpus, "stages": stages}
    node.check_plan(plan, specs)
    store.write_text(f"specs/plans/{args.name}.json", json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2))
    print(f"run it with: deploy-node <node> --plan {args.name} ..., then start <node>")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default=os.environ.get("AWS_PROFILE", "holotype"))
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--store", help="store to use instead of the base stack's bucket (s3://... or a directory)")
    commands = parser.add_subparsers(dest="command", required=True)
    review = {"action": "store_true", "help": "create the change set but do not execute it"}

    stage = commands.add_parser("stage", help="copy tools, specs, code and inputs to the store")
    stage.add_argument("--inputs-from", action="append", default=[], help="directory to look for input files in")
    stage.add_argument("--runs", help="only the inputs of these runs (comma-separated)")
    stage.add_argument("--skip-inputs", action="store_true", help="tools, specs and code only")
    stage.add_argument("--plan-file", action="append", default=[], help="an extra plan JSON to stage")
    stage.add_argument("--bench-tool", help="path of eval_per_sample.py, staged unchanged for benchmark jobs")

    base = commands.add_parser("deploy-base", help="create or update the bucket, role and security group")
    base.add_argument("--vpc", help="VPC id (default on create: the Region's default VPC; on update: unchanged)")
    base.add_argument("--review", **review)

    budget = commands.add_parser("deploy-budget", help=f"create or update the cost alert (a stack in {BUDGET_REGION})")
    budget.add_argument("--email", help="address for the alerts (on update: unchanged if not given)")
    budget.add_argument("--limit", type=int, help="monthly USD at which the alerts fire (default 3000)")
    budget.add_argument("--review", **review)

    deploy = commands.add_parser("deploy-node", help="create or update a stopped node's stack (starts nothing)")
    deploy.add_argument("name")
    deploy.add_argument("--plan", required=True)
    deploy.add_argument("--instance-type", default="p5.48xlarge")
    deploy.add_argument("--market", choices=("on-demand", "spot"), default="on-demand")
    deploy.add_argument("--on-finish", choices=("scale_to_zero", "keep"), default="scale_to_zero")
    deploy.add_argument("--subnets", help="comma list of subnet ids (default: the VPC's public subnets)")
    deploy.add_argument(
        "--image-parameter",
        default="/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id",
        help="public Systems Manager parameter the AMI id is first read from",
    )
    deploy.add_argument("--image-id", help="use this AMI and record it")
    deploy.add_argument("--refresh-ami", action="store_true", help="read the AMI parameter again and record its id")
    deploy.add_argument("--force", action="store_true", help="deploy although the node is running")
    deploy.add_argument("--review", **review)

    start = commands.add_parser("start", help="launch a node's instance")
    start.add_argument("name")
    start.add_argument("--force", action="store_true", help="start although every job has a marker or the alarm rings")
    commands.add_parser("stop", help="terminate a node's instance").add_argument("name")

    reset = commands.add_parser("reset", help="delete the results of smoke or benchmark jobs, to run them again")
    reset.add_argument("jobs", nargs="+", metavar="JOB", help="e.g. smoke_sticks_fold2_cooldown")
    reset.add_argument("--yes", action="store_true", help="delete; without it the command only counts")
    reset.add_argument("--real-run", action="store_true", help="allow jobs that are not smoke_* or bench/*")

    status = commands.add_parser("status", help="nodes and jobs, from the store")
    status.add_argument("--tail", action="store_true", help="show the last log lines of every job")

    fetch = commands.add_parser("fetch", help="download a job's logs, config and plots, and chosen checkpoints")
    fetch.add_argument("job")
    fetch.add_argument("--to", required=True)
    fetch.add_argument(
        "--checkpoints", default="final", help="comma list of epochs, 'final', 'all' or '' (default: final)"
    )

    bench = commands.add_parser("bench-plan", help="write a plan that benchmarks checkpoints")
    bench.add_argument("name")
    bench.add_argument("items", nargs="+", metavar="RUN:CHECKPOINT:SPLIT")
    bench.add_argument("--gpus", type=int, default=8)

    args = parser.parse_args()
    globals()["cmd_" + args.command.replace("-", "_")](Cloud(args), args)


if __name__ == "__main__":
    main()
