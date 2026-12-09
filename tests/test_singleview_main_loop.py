"""The single-view trainer's main loop on a stand-in dataset and model (CPU; no SMIL fit, backbone or HDF5).

A finished run writes final_model.pth, which the CLAIX chain takes as "run finished" (hpc_files/claix/train.sbatch).
A run stopped by TrainingDiverged must not write it: the chain would take the diverged run as done. A batch with a
non-finite loss is left out of the epoch's training loss.
The optimizer groups carry the model's group names, and only the backbone group trains at the backbone multiplier.
Optimizer steps are clipped at the config's optimizer.gradient_clip_norm. A resume checkpoint that cannot be loaded
stops the run.
"""

import copy
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

import smal_fitter.neuralSMIL.train_smil_regressor as trainer
from smal_fitter.neuralSMIL.configs import load_config
from smal_fitter.neuralSMIL.smil_image_regressor import SMILImageRegressor
from smal_fitter.neuralSMIL.training_config import TrainingConfig
from smal_fitter.neuralSMIL.training_guards import MAX_CONSECUTIVE_SKIPPED_STEPS, TrainingDiverged


class _Dataset(torch.utils.data.Dataset):
    """20 items, split 12 / 4 / 4: 6 optimizer steps per epoch at batch size 2."""

    def __len__(self):
        return 20

    def __getitem__(self, index):
        return {"index": index}, {}

    def get_input_resolution(self):
        return 8

    def get_target_resolution(self):
        return 8


class _Regressor(nn.Module):
    """Enough of SMILImageRegressor for main(): two layers and a loss on the items' indices, NaN when `diverged`."""

    diverged = False
    head_type = "transformer_decoder"
    transformer_config = {}

    def __init__(self, **kwargs):
        super().__init__()
        self.backbone = nn.Linear(1, 1)
        self.transformer_head = nn.Linear(1, 1)

    def get_trainable_parameters(self):
        return [{"params": list(m.parameters()), "name": name} for name, m in self.named_children()]

    def predict_from_batch(self, x_data_batch, y_data_batch):
        return {"x": torch.tensor([[x["index"] / 20.0] for x in x_data_batch])}, None, None

    def compute_batch_loss(self, predicted, targets, auxiliary_data, return_components=True, loss_weights=None):
        loss = self.transformer_head(self.backbone(predicted["x"])).pow(2).mean()
        loss = loss * float("nan") if self.diverged else loss
        return loss, {"total": loss.detach()}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """main() on the stand-ins, writing below tmp_path. It changes TrainingConfig's class-level dicts, the global RNGs
    and the cuDNN flags, which are put back."""
    config_state = {name: copy.deepcopy(value) for name, value in vars(TrainingConfig).items() if name.isupper()}
    rng_state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    cudnn_state = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    monkeypatch.delenv("PYTEST_TEMP_DIR", raising=False)  # test mode would write no checkpoints
    monkeypatch.setattr(trainer.UnifiedSMILDataset, "from_path", staticmethod(lambda *args, **kwargs: _Dataset()))
    monkeypatch.setattr(trainer, "SMILImageRegressor", _Regressor)

    def run(num_epochs, checkpoint=None, **sections):
        output = {name: str(tmp_path / name) for name in ("checkpoints", "plots", "visualizations")}
        override = {
            "training_params": {"num_epochs": num_epochs, "batch_size": 2, "num_workers": 0, "seed": 0},
            "split_config": {"val_size": 0.2, "test_size": 0.2},
            "output_config": {
                "checkpoint_dir": output["checkpoints"],
                "plots_dir": output["plots"],
                "visualizations_dir": output["visualizations"],
                "save_checkpoint_every": 1,
                "generate_visualizations_every": 10**6,
                "plot_history_every": 10**6,
            },
            "device_override": "cpu",
        }
        for section, values in sections.items():  # more keys of a config section, e.g. model_config={...}
            override.setdefault(section, {}).update(values)
        trainer.main(checkpoint_path=checkpoint, config_override=override)
        return tmp_path / "checkpoints"

    yield run
    for name, value in config_state.items():
        setattr(TrainingConfig, name, value)
    torch.set_rng_state(rng_state[0])
    np.random.set_state(rng_state[1])
    random.setstate(rng_state[2])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_state


def _same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_a_finished_run_writes_final_model(run, capsys):
    checkpoints = run(num_epochs=2)
    final, last = (torch.load(checkpoints / name) for name in ("final_model.pth", "checkpoint_epoch_1.pth"))
    # The content of a periodic checkpoint, after the last epoch
    assert final.keys() == last.keys() and final["epoch"] == 1
    assert _same_weights(final["model_state_dict"], last["model_state_dict"])
    assert (final["train_loss"], final["val_loss"]) == (last["train_loss"], last["val_loss"])
    assert final["train_losses"] == last["train_losses"] and len(final["train_losses"]) == 2
    # Every epoch summary reports the pre-clip gradient norms of its 6 steps
    assert capsys.readouterr().out.count("\n  Grad norm (pre-clip): mean ") == 2

    # A chain link that starts after the last epoch (the one before ended between the last checkpoint and
    # final_model.pth) trains nothing and writes it
    (checkpoints / "final_model.pth").unlink()
    run(num_epochs=2, checkpoint=str(checkpoints / "checkpoint_epoch_1.pth"))
    out = capsys.readouterr().out
    assert "Resuming from epoch 2" in out and "Grad norm" not in out
    resumed = torch.load(checkpoints / "final_model.pth")
    assert resumed["epoch"] == 1 and _same_weights(resumed["model_state_dict"], last["model_state_dict"])
    assert (resumed["train_loss"], resumed["train_losses"]) == (last["train_loss"], last["train_losses"])
    # Also when the config now ends before the checkpoint's epoch: final_model.pth keeps the epoch it holds
    run(num_epochs=1, checkpoint=str(checkpoints / "checkpoint_epoch_1.pth"))
    assert torch.load(checkpoints / "final_model.pth")["epoch"] == 1


def test_a_diverged_run_stops_without_final_model(run, monkeypatch, tmp_path):
    monkeypatch.setattr(_Regressor, "diverged", True)
    # Every step is skipped, 6 per epoch: main() carries the streak across epochs, up to the limit in epoch 3
    assert MAX_CONSECUTIVE_SKIPPED_STEPS == 20
    with pytest.raises(TrainingDiverged, match="epoch 3, mini-batch 1"):
        run(num_epochs=5)
    written = sorted(p.name for p in (tmp_path / "checkpoints").iterdir())
    assert written == ["checkpoint_epoch_0.pth", "checkpoint_epoch_1.pth", "checkpoint_epoch_2.pth"]


def test_a_non_finite_batch_is_left_out_of_the_epoch_loss(run, monkeypatch, capsys):
    calls = iter(range(10**6))
    loss_on_indices = _Regressor.compute_batch_loss

    def nan_in_the_second_batch(self, *args, **kwargs):
        loss, components = loss_on_indices(self, *args, **kwargs)
        if next(calls) == 1:  # its optimizer step is skipped, and its loss would make the epoch's average NaN
            loss = loss * float("nan")
            components = {"total": loss.detach()}
        return loss, components

    monkeypatch.setattr(_Regressor, "compute_batch_loss", nan_in_the_second_batch)
    final = torch.load(run(num_epochs=1) / "final_model.pth")
    assert np.isfinite(final["train_losses"]).all() and np.isfinite(final["train_loss"])
    assert "Warning: epoch 0: 1 non-finite training batches, 1 optimizer steps skipped" in capsys.readouterr().out


def test_the_regressor_names_its_parameter_groups():
    def layer():
        return nn.Linear(1, 1)

    backbone = SimpleNamespace(get_trainable_parameters=lambda: list(layer().parameters()))
    model = SimpleNamespace(freeze_backbone=False, backbone=backbone, head_type="transformer_decoder")
    model.transformer_head = layer()
    names = [group["name"] for group in SMILImageRegressor.get_trainable_parameters(model)]
    assert names == ["backbone", "transformer_head"]
    mlp_head = ["fc1", "fc2", "fc3", "regressor", "ln1", "ln2", "ln3"]
    model = SimpleNamespace(freeze_backbone=True, head_type="mlp", **{name: layer() for name in mlp_head})
    assert [group["name"] for group in SMILImageRegressor.get_trainable_parameters(model)] == mlp_head


def test_only_the_backbone_group_trains_at_the_backbone_multiplier(run, capsys, tmp_path):
    def groups(checkpoint):
        return [(g["name"], g["lr"]) for g in torch.load(checkpoint)["optimizer_state_dict"]["param_groups"]]

    lr = TrainingConfig.get_learning_rate_for_epoch(0)
    # Single-view-from-multiview with an unfrozen backbone, as the stick and mouse configs train
    finetune = {"dataset": {"from_multiview": True}, "model_config": {"freeze_backbone": False}}
    finetune["model_config"]["backbone_lr_multiplier"] = 0.1
    checkpoints = run(num_epochs=1, **finetune)
    assert groups(checkpoints / "checkpoint_epoch_0.pth") == [("backbone", lr * 0.1), ("transformer_head", lr)]
    out = capsys.readouterr().out  # one line per group when training starts
    assert f"  backbone: lr {lr * 0.1:g}, 2 parameters\n  transformer_head: lr {lr:g}, 2 parameters\n" in out

    # A checkpoint written before the groups had names holds '' for both, and loading the optimizer state brings its
    # group settings along: the resumed run still goes by the current names
    old = torch.load(checkpoints / "checkpoint_epoch_0.pth")
    for group in old["optimizer_state_dict"]["param_groups"]:
        group["name"] = ""
    torch.save(old, tmp_path / "unnamed_groups.pth")
    run(num_epochs=2, checkpoint=str(tmp_path / "unnamed_groups.pth"), **finetune)
    assert groups(checkpoints / "checkpoint_epoch_1.pth") == [("backbone", lr * 0.1), ("transformer_head", lr)]

    # Elsewhere (here: not from a multi-view file) every group trains at the scheduled rate, as before
    checkpoints = run(num_epochs=1, model_config={"freeze_backbone": False, "backbone_lr_multiplier": 0.1})
    assert groups(checkpoints / "checkpoint_epoch_0.pth") == [("backbone", lr), ("transformer_head", lr)]
    # The MLP head's groups are head groups too
    assert trainer._group_learning_rate("fc1", lr, 0.1, scale_backbone=True) == lr


def test_steps_are_clipped_at_the_configs_gradient_clip_norm(run, capsys, tmp_path):
    # optimizer.gradient_clip_norm of a JSON config reaches main() in the legacy dict's training_params
    (tmp_path / "config.json").write_text(json.dumps({"mode": "singleview", "optimizer": {"gradient_clip_norm": 0.25}}))
    assert load_config(str(tmp_path / "config.json")).to_legacy_dict()["training_params"]["gradient_clip_norm"] == 0.25
    # Without a JSON config the legacy TrainingConfig sets it, to the JSON configs' default
    default = load_config(expected_mode="singleview").optimizer.gradient_clip_norm
    assert TrainingConfig.TRAINING_PARAMS["gradient_clip_norm"] == default == 1.0
    # main() clips at the configured value, whatever the head type: every step, or none
    for clip_norm, clipped in ((1e-9, 6), (1e9, 0)):
        run(num_epochs=1, training_params={"gradient_clip_norm": clip_norm})
        assert f"; {clipped} of 6 steps clipped" in capsys.readouterr().out


def test_a_resume_checkpoint_that_cannot_be_loaded_stops_the_run(run, tmp_path):
    checkpoints = run(num_epochs=1)
    best = (checkpoints / "best_model.pth").read_bytes()
    # A checkpoint cut short, given on the command line, and a file that is no checkpoint, given in the config.
    # Training from scratch instead would overwrite the run's best_model.pth and checkpoints.
    (tmp_path / "truncated.pth").write_bytes((checkpoints / "checkpoint_epoch_0.pth").read_bytes()[:500])
    torch.save({"weights": torch.zeros(1)}, tmp_path / "other.pth")
    with pytest.raises(RuntimeError, match="Could not resume from checkpoint .*truncated.pth"):
        run(num_epochs=2, checkpoint=str(tmp_path / "truncated.pth"))
    with pytest.raises(RuntimeError, match="Could not resume from checkpoint .*other.pth: KeyError"):
        run(num_epochs=2, training_params={"resume_checkpoint": str(tmp_path / "other.pth")})
    with pytest.raises(FileNotFoundError):
        run(num_epochs=2, checkpoint=str(tmp_path / "missing.pth"))
    assert (checkpoints / "best_model.pth").read_bytes() == best
    assert not (checkpoints / "checkpoint_epoch_1.pth").exists()
