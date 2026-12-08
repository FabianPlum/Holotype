# Training on AWS

Runs Holotype training and benchmark jobs on disposable EC2 GPU nodes. One S3 bucket holds every input and every
result. A node reads a plan from the bucket, runs it, copies logs and checkpoints back while it works, and shuts
itself down when the plan has ended. If a node disappears (Spot interruption, hardware fault), its replacement
resumes each run from the newest checkpoint in the bucket.

There is no scheduler and no cluster. The parts:

| Part | File | What it is |
|---|---|---|
| Base stack | `cfn/holotype-training-base.yaml` | the private bucket, the nodes' role and security group |
| Budget stack | `cfn/holotype-training-budget.yaml` | cost alerts by e-mail (always in us-east-1) |
| Node stack | `cfn/holotype-training-node.yaml` | one node: launch template and an Auto Scaling group of 0 or 1 instance |
| Supervisor | `node/holotype_node.py` | runs on the node; standard library only |
| Workstation tool | `holotype_aws.py` | stage inputs, deploy stacks, start and stop nodes, status, fetch results |
| Run specs | `runs/*.json` | what a run is: code commit, trainer, config, inputs, samples per optimizer step |
| Plans | `plans/*.json` | what a node does: stages of jobs with their GPUs, batch size and accumulation |
| Configs | `configs/*.json` | the training configs exactly as they ran on CLAIX (the specs hold their md5) |
| Input hashes | `inputs.sha256` | sha256 of every dataset, model file and resume checkpoint |

## Runbook

All commands run from the repository root on the workstation, with a valid login for the AWS profile
(`--profile`, default `$AWS_PROFILE` or `holotype`; `--region`, default `us-east-2`).

1. **Quota.** New accounts have 0 vCPUs for GPU instances in every Region. Request an increase in Service Quotas,
   in the Region you will use, for the market you will use:

   | Instance type | vCPUs per node | Quota (On-Demand / Spot) |
   |---|---|---|
   | `p5.48xlarge` (8 x H100 80 GB) | 192 | "Running On-Demand P instances" / "All P Spot Instance Requests" |
   | `p4d.24xlarge`, `p4de.24xlarge` (8 x A100) | 96 | the same two |
   | `g6e.48xlarge` (8 x L40S 48 GB) | 192 | "Running On-Demand G and VT instances" / "All G and VT Spot Instance Requests" |

   Large requests go to AWS Support and can take days. Two nodes at once need twice the vCPUs (384 for two
   `p5.48xlarge` on Spot).
2. **Base stack and cost alert.**

       python hpc_files/aws/holotype_aws.py deploy-base
       python hpc_files/aws/holotype_aws.py deploy-budget --email you@example.org --limit 3000

   `--review` creates the change set without executing it. A parameter that is not given keeps its value on a
   later deploy. If the first create fails, the stack is left in `ROLLBACK_COMPLETE` and must be deleted
   (`aws cloudformation delete-stack`) before the next attempt. The budget counts usage before credits.
3. **Stage.** Copies the supervisor, specs, code archives of the runs' commits and the inputs.

       python hpc_files/aws/holotype_aws.py stage \
           --inputs-from <dir with the .h5 datasets> --inputs-from <dir with the model .pkl files> \
           --inputs-from <parent of checkpoints/> --bench-tool <path to eval_per_sample.py>

   An input such as `checkpoints/stick_blocked/checkpoint_epoch_0599.pth` is looked for under each directory as
   that whole path, without its first folder (`stick_blocked/checkpoint_epoch_0599.pth`) and as the bare file
   name; the directories are not searched any deeper. The file must match `inputs.sha256`. Each input is uploaded
   with its sha256 as object metadata; a stored input whose recorded sha256 differs is replaced (objects staged
   without one are compared by size, and the nodes check every hash anyway). `--bench-tool` is needed for benchmark
   jobs: the wrapper (`diagnostics/results_wrapup_2026-11/eval_per_sample.py` on the author's workstation) is staged
   unchanged.
4. **Prepare** (no GPU quota needed). A small instance builds the conda environment and the ViT-L weights
   cache once and checks every input in the bucket against its hash:

       python hpc_files/aws/holotype_aws.py deploy-node prep --plan prepare --instance-type m5.xlarge --market on-demand
       python hpc_files/aws/holotype_aws.py start prep        # ends itself; then: status

5. **Smoke test** on the real node type: two epochs of each kind of run on a sliver of data, then four benchmarks.
   The cooldowns run at their real per-GPU batch sizes; run 1 runs at 64 per GPU on 4 GPUs, the same 256 samples
   per step as its 32 x 8 in the real plans (its world size of 8 is first seen in the real run). `smoke_8gpu` is
   for 80 GB GPUs, `smoke_8gpu_40gb` for 40 to 48 GB.

       python hpc_files/aws/holotype_aws.py deploy-node a --plan smoke_8gpu --instance-type p5.48xlarge --market spot
       python hpc_files/aws/holotype_aws.py start a
       python hpc_files/aws/holotype_aws.py status --tail

   Every smoke job is marked `FAILED` after one launch without a new checkpoint and killed after 20 minutes of
   silent log (benchmarks 30): a hang costs minutes, not the hours a real run may wait out.

   It has passed when
   - every job is `DONE` with `launches 1` and without a `CHECK:` line, and each job's `results/<job>/files/logs/`
     holds exactly one `*_launch*.log`. A relaunch is reported as a `CHECK:` line ("launch N ended with ..."), so a
     trainer that crashes after each checkpoint, e.g. in its plots, cannot pass. A Spot replacement counts launches
     from 1 again, so only the log files show a crash before it. The one exception is a trainer you end by hand to
     see a resume (through Session Manager, while it runs).
   - each training job's visualisation folders (`vis*` under `results/smoke_*/files/`) hold output for both epochs
     and its final plots (`plots*/final_*.png`) exist. The smoke runs too few epochs for a periodic history plot,
   - the benchmark reports (`results/bench/<run>/<job>/files/out/benchmark_*/benchmark_report.txt`; each says
     "TEST SPLIT" in its heading and lists all three split sizes even when it scores val, as the wrapper documents)
     match the workstation. Counts that depend only on the labels must match exactly; the metrics may move in the
     third decimal (the workstation ran torch 2.1.1 and pytorch3d 0.7.7 on an RTX 4090), and a larger difference
     means looking before the real runs, not a failed smoke by itself:

     | Job | `Test:` (scored) | 2D joint errors count | 3D samples with GT / 3D joint errors | MPJPE | PCK@5px native |
     |---|---|---|---|---|---|
     | `sticks_fold2_cooldown/e0599_val` | 5064 | 1061592 | 5064 / 212517 | 2.0634 mm | 0.4786 |
     | `mouse_fold2_cooldown/e0299_val` | 2250 | 488407 | 2250 / 60276 | printed `0.0063` (the merged mouse file is in metres) | 0.4775 |
     | `sticks_fold2_cooldown/e0601_val` | 5064 | 1061592 | 5064 / 212517 | about e0599's: the smoke's few steps at the cooldown's learning rate move it far less than the 0.1 to 0.4 mm between neighbouring main-run checkpoints | about e0599's |

     (Workstation references: `diagnostics/results_wrapup_2026-11/bench/stick_blocked_e0599_val/` and
     `bench_mouse_bs1/mouse_blocked_e0299_val/`.) e0601 is the only benchmark of a multi-view model trained on
     the node; clearly worse than e0599 means looking at the cooldown's log before starting the real runs.
   - `nodes/a/holotype-node.log` shows PyTorch 2.3.1, CUDA 11.8 and pytorch3d 0.7.8, and the node has ended itself.

   Also look at, while it runs or after:
   - the smoke trainers run with `NCCL_DEBUG=INFO` (real runs: `WARN`). Their logs should show NCCL's channels
     `via P2P` between the GPUs (NVSwitch); `via SHM` or a `NET/Plugin` loaded would explain a slow or hanging run.
   - through Session Manager: `systemctl show holotype-node -p TasksMax` (thousands of OpenCV threads run under the
     unit: it should be in the hundreds of thousands), and the CPU the system's own daemons use with the trainers
     left out (`top -b -n 1`): the idle alarm fires below 0.25% of 192 vCPUs, i.e. 0.48 vCPU, and the smoke never
     idles long enough to test that on this node type.

   Before a repeat, clear the old results of every job of the plan, benchmarks included: a job with a marker is
   skipped, and one without resumes from its newest stored checkpoint.

       python hpc_files/aws/holotype_aws.py reset --plan smoke_8gpu --yes

6. **Run.** Point the stopped nodes at the real plans and start them. `start` says what a node will do with each
   job (skip, resume, start) before it launches the instance. The decided setup is two nodes:

       python hpc_files/aws/holotype_aws.py deploy-node a --plan two_nodes_8x80gb_a --instance-type p5.48xlarge --market spot
       python hpc_files/aws/holotype_aws.py deploy-node b --plan two_nodes_8x80gb_b --instance-type p5.48xlarge --market spot
       python hpc_files/aws/holotype_aws.py start a
       python hpc_files/aws/holotype_aws.py start b
       python hpc_files/aws/holotype_aws.py status --tail

   With quota for one node only, use `one_node_8x80gb` on node a (everything in a row, about 57 h instead of 24 and
   33 h). Never run two plans that share a run at the same time: `start` refuses when another node reported one of
   the plan's jobs as running in the last 20 minutes, but it cannot see a node that has not reported yet.

   `deploy-node` starts nothing, and it refuses a node that is running: a new plan would apply to the next
   instance (after a Spot interruption, the replacement), and a change of market or subnets makes the group
   replace the running instance. The AMI id is resolved once, recorded in `specs/ami.json` in the bucket and
   reused, so the runs use the image the smoke test ran on (`--refresh-ami` takes the newest). `--market` has no
   default, so that a re-deploy cannot quietly change it.
   For run 1 (`sticks_mono_fold2`) also look at the first epochs' log by hand: `joint_limit_regularization` and
   `joint_twist_regularization` must be present and falling. The supervisor does not check them.

   A real run marked `FAILED` keeps its checkpoints. `reset --marker-only <run> --yes` removes only the marker, so
   that the next `start` resumes it from its newest stored checkpoint; `reset --real-run <run> --yes` deletes its
   results and starts it over.
7. **Benchmark.** A benchmark is a plan too:

       python hpc_files/aws/holotype_aws.py bench-plan picks sticks_fold2_cooldown:0749:val sticks_fold2_cooldown:final:test
       python hpc_files/aws/holotype_aws.py deploy-node a --plan picks --instance-type p5.48xlarge --market spot
       python hpc_files/aws/holotype_aws.py start a

   Which epochs to score comes from the validation lines in `results/<run>/files/logs/*.log` (one log per
   launch).
8. **Fetch.** `python hpc_files/aws/holotype_aws.py fetch sticks_fold2_cooldown --to <results dir> --checkpoints 0749,final`
   downloads logs, config and plots, and the named checkpoints; it fails if a named checkpoint is not there.
   A benchmark job has no checkpoints: `fetch bench/sticks_fold2_cooldown/e0749_val --to <results dir>` downloads
   its logs and `out/` (report and `per_sample_errors.npz`).
   `training_history.json` is written by the multi-view trainer only, when a run finishes, and covers that last
   launch only. Run 1 writes none: its loss history is inside each checkpoint.
9. **Clean up.** `stop <node>` ends an instance at any time. Delete node stacks when done. The bucket is kept
   when the base stack is deleted.

To look inside a running node: Systems Manager, Session Manager, start a session on the instance. There is no SSH.
The supervisor's log is `/var/log/holotype-node.log`. It is copied to `nodes/<node>/` in the bucket every five
minutes while jobs run and after each step of the preparation.

If a node ends without results, `status` shows why: the supervisor's error from `nodes/<node>/status.json`, or the
line "BOOT FAILED" when the instance's start-up script gave up before the supervisor ran
(`nodes/<node>/bootstrap_failed.log`).

## Plans

A plan is a list of stages. The jobs of one stage run side by side; stages run one after another.

| Plan | Node | Stages |
|---|---|---|
| `one_node_8x80gb` | 8 GPUs of 80 GB | both stick cooldowns side by side (4 GPUs each), then the monocular run, then the two mouse cooldowns |
| `two_nodes_8x80gb_a`, `_b` | two such nodes | a: the monocular run. b: the four cooldowns |
| `one_node_8x40gb` | 8 GPUs of 40 to 48 GB | as the first, with smaller per-GPU batches and more accumulation |
| `smoke_8gpu`, `smoke_8gpu_40gb` | 8 GPUs of 80 GB, of 40 to 48 GB | functional test, results under `results/smoke_*` and `results/bench/` |
| `prepare` | any, no GPU | environment and weights cache, input check |
| `prepare_env` | any, no GPU | environment and weights cache only (while the inputs are still uploading) |

Each training job names its run, its GPUs, a rendezvous port, `batch_size` and `gradient_accumulation_steps`.
The supervisor refuses a plan in which `batch_size` x GPUs x accumulation differs from the run's
`samples_per_step` (256 for the stick runs, 64 for the mouse runs), in which a GPU or port is used twice in a
stage, or whose estimated memory (7.25 GiB + 0.325 GiB per image in the per-GPU batch) exceeds 90% of the GPUs'.
A job marked `"smoke": true` may override config keys and is exempt from the samples-per-step rule.
Any job may set `"max_restarts"` (default 2: three launches without a new checkpoint) and `"stall_minutes"`
(default 45, for a benchmark 120); the smoke plans set 0 and 20 (benchmarks 30).

The monocular run's commit (989989b7) ignores `gradient_accumulation_steps`, so its spec has
`"accumulation": false` and plans must reach 256 with batch size and GPU count alone.

A benchmark job scores one checkpoint on one GPU with the staged `eval_per_sample.py`, against the code of the
run's commit. Results land in `results/bench/<run>/<job>/`, where the job is `e<epoch as in the checkpoint
name>_<split>` (`e0749_val` for the multi-view runs, `e649_val` for run 1) or `final_model_<split>`. For run 1
(single view) the wrapper records per-sample 3D errors only: its `per_sample_errors.npz` has no 2D records, and
its 2D PCK exists only as the aggregate in `benchmark_report.txt`, so per-sample 2D analysis must skip run 1.

## What the supervisor does

- Restores the conda environment (`hpc_files/claix/environment_claix.yml`, the stack validated on CLAIX) from the
  bucket's cache to `/opt/holotype/env`, or builds it with micromamba and caches it. Checks the versions, and
  waits up to five minutes for the GPUs the plan needs (on NVSwitch nodes CUDA sees none until the fabric manager
  is done), logging `nvidia-smi -q`'s fabric state.
- Downloads each input once and checks its sha256. Unpacks the code archive of the run's commit.
- Writes the run's config: the CLAIX config with this node's paths, the job's batch size and accumulation, and
  nothing else changed. Fails the job if a path of another machine is left.
- Starts the trainer with `torchrun` as on CLAIX, with `CUDA_VISIBLE_DEVICES` set to the job's GPUs.
- Resumes from the newest checkpoint under `results/<run>/checkpoints/`, else from the run's `resume_from`.
- Uploads every periodic checkpoint once it is complete (the zip opens and passes its CRC check) and keeps only
  the newest two on the node. `best_model.pth` is not uploaded (issue #154).
- Every five minutes: logs and plots to `results/<run>/files/`, and `results/<run>/status.json` with the epoch,
  the learning rate, the time per epoch and the spec's health checks: dropped keypoint losses, skipped steps,
  replicas out of sync, wrong or missing resume, wrong world size, a rank that did not join NCCL or a fall-back
  to gloo, wrong first learning rate (head and, for run 1, backbone). Problems are reported, not acted on.
- Relaunches a job that exits or whose log is silent for 45 minutes (120 for a benchmark, whose loop prints
  nothing; a plan may set other limits per job, see Plans). Every relaunch is kept as a problem in the status and the marker ("launch N ended with ..."). Three
  launches in a row without a new checkpoint, or a run the trainer stopped as diverged, mark it `FAILED`. A job is
  `DONE` when its `final_model.pth` is in the bucket; a trainer that fails after writing it is reported as a
  problem on the marker. Markers are files in `results/<run>/`; a node skips jobs that have one.
- Keeps the jobs apart: an error while looking at one job (the bucket does not answer, a bad checkpoint) is
  logged and tried again, or fails that job only. The other jobs of the stage keep running. A job whose
  checkpoints or final model are still only on the node is never given up for failed looks. Store calls outside
  the looks (preparation, the marker check before each stage) are tried six times a minute apart.
- Ends every process of a launch, also workers torchrun started in sessions of their own after their launcher has
  died: each launch's processes carry a marker in their environment (`HOLOTYPE_LAUNCH`).
- Sets aside (`stale_<time>/`, not deleted) local checkpoints of a run of which the store holds none, so that a
  work directory reused after `reset` (dry runs) cannot pass an old run's files off as new.
- When the plan has ended, sets its Auto Scaling group to 0, which terminates the instance. If that call keeps
  failing, the supervisor exits with 1, and the service unit runs it again to repeat the ending.

Two things end a node that the supervisor does not: a CloudWatch alarm sets the group to 0 after an hour below
0.25% CPU, and `holotype_aws.py stop <node>`. After the alarm has fired, `start` waits until it has cleared.

### Spot

With `--market spot` the node costs about half and can be taken back with two minutes' notice. The supervisor
sees the notice, uploads every complete checkpoint at once, launches nothing new and writes the notice into the
node's status. When the instance is stopped, it ends the trainers, saves what they wrote, marks nothing as failed
and leaves the group's capacity at 1, so the group launches a replacement that resumes each job from its newest
stored checkpoint. At most the epochs since the last periodic checkpoint are lost (five with the shipped
configs). If the plan's last jobs end within the notice window, the plan ends normally and the group goes to 0.
An instance still running ten minutes after a notice carries on as if there had been none. Two rare cases of a
notice that is not followed by the termination are not handled: a notice standing when a stage ends ends the plan
as `stopped` (the idle alarm then ends the node; `start` resumes the plan), and a job that ended during the notice
stays `interrupted` (also resumed by the next `start`).

## Dry run without AWS

The supervisor and the workstation tool accept a directory in place of the bucket. The shipped plans need eight
GPUs and every input, so a dry run brings its own small plan, staged with `--plan-file`:

    cat > /scratch/local_smoke.json <<'EOF'
    {"name": "local_smoke", "gpus": 1, "gpu_mem_gib": 24, "stages": [[
      {"run": "sticks_fold2_cooldown", "gpus": [0], "port": 29531, "batch_size": 4, "smoke": true,
       "overrides": {"training.num_epochs": 602, "dataset.train_sub_sampling": 0.004, "output.save_checkpoint_every": 1}}]]}
    EOF
    python hpc_files/aws/holotype_aws.py --store /scratch/store stage --runs sticks_fold2_cooldown \
        --inputs-from <dirs as above> --plan-file /scratch/local_smoke.json
    python hpc_files/aws/node/holotype_node.py --store /scratch/store --node local --plan local_smoke \
        --work /scratch/work --python $(which python) --hf-home ~/.cache/huggingface --on-finish keep

`tests/test_aws_node.py` runs the supervisor this way against a stand-in trainer that is killed, stopped and
made to fail after its final model.
