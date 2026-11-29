"""The single-view trainer's main loop on a stand-in dataset and model (CPU; no SMIL fit, backbone or HDF5).

A finished run writes final_model.pth, which the CLAIX chain takes as "run finished" (hpc_files/claix/train.sbatch).
A run stopped by TrainingDiverged must not write it: the chain would take the diverged run as done.
"""

import copy
import random

import numpy as np
import pytest
import torch
import torch.nn as nn

import smal_fitter.neuralSMIL.train_smil_regressor as trainer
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

    def run(num_epochs, checkpoint=None):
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


def test_a_diverged_run_stops_without_final_model(run, monkeypatch, tmp_path):
    monkeypatch.setattr(_Regressor, "diverged", True)
    # Every step is skipped, 6 per epoch: main() carries the streak across epochs, up to the limit in epoch 3
    assert MAX_CONSECUTIVE_SKIPPED_STEPS == 20
    with pytest.raises(TrainingDiverged, match="epoch 3, mini-batch 1"):
        run(num_epochs=5)
    written = sorted(p.name for p in (tmp_path / "checkpoints").iterdir())
    assert written == ["checkpoint_epoch_0.pth", "checkpoint_epoch_1.pth", "checkpoint_epoch_2.pth"]
