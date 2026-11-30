"""SMILImageRegressor._compute_rendered_outputs rasterises the silhouette only when it is asked for.

Rasterising a batch at 512 x 512 takes about 2.3 GB per sample. Without the silhouette loss it was still done for every
batch: at batch 16 on a 24 GB GPU every batch ran out of memory, and the caller then dropped the batch's keypoint
losses. The joints are projected without the rasterisation, so asking for joints only must not rasterise.
"""

import types

import torch

import config
from smal_fitter.neuralSMIL.smil_image_regressor import SMILImageRegressor


class _Renderer:
    image_size = 512

    def __init__(self):
        self.calls = []

    def set_camera_parameters(self, R, T, fov):
        pass

    def __call__(self, verts, joints, faces, joints_only=False):
        self.calls.append(joints_only)
        points = joints[..., :2] * 100.0
        return (None if joints_only else torch.ones(verts.shape[0], 1, 8, 8)), points


def _model():
    n_joints = config.N_POSE + 1

    def smal_model(betas, pose, betas_logscale=None, betas_trans=None, propagate_scaling=None):
        b = betas.shape[0]
        return torch.zeros(b, 10, 3), torch.rand(b, n_joints, 3), None, None

    smal_model.faces = torch.zeros(4, 3, dtype=torch.long)
    return types.SimpleNamespace(
        rotation_representation="axis_angle",
        smal_model=smal_model,
        propagate_scaling=True,
        use_ue_scaling=False,
        allow_mesh_scaling=False,
        renderer=_Renderer(),
    )


def _params(b=2):
    return {
        "global_rot": torch.zeros(b, 3),
        "joint_rot": torch.zeros(b, config.N_POSE, 3),
        "betas": torch.zeros(b, 4),
        "trans": torch.zeros(b, 3),
        "fov": torch.ones(b, 1),
        "cam_rot": torch.eye(3).expand(b, 3, 3),
        "cam_trans": torch.zeros(b, 3),
    }


def test_joints_only_unless_the_silhouette_is_asked_for():
    model = _model()
    joints, silhouette, joints_3d = SMILImageRegressor._compute_rendered_outputs(
        model, _params(), compute_joints=True, compute_silhouette=False, compute_joints_3d=True
    )
    assert model.renderer.calls == [True]  # not rasterised
    assert joints.shape == (2, len(config.CANONICAL_MODEL_JOINTS), 2) and silhouette is None
    assert joints_3d is not None

    _, silhouette, _ = SMILImageRegressor._compute_rendered_outputs(model, _params(), compute_silhouette=True)
    assert model.renderer.calls == [True, False] and silhouette.shape == (2, 1, 8, 8)
