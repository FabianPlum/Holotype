"""Native Blender checks for Holotype #92, nearest-neighbor items 3 and 12.

Run from the checkout:
    blender -b --factory-startup --python-exit-code 1 -P tests/blender_nearest_neighbors.py
"""

from pathlib import Path
import sys
import warnings

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3D_model_prep"))
from smil_importer.core_mesh import find_nearest_neighbors, export_J_regressor_to_npy


def verify(vertices, joints, n, size):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        indices, weights = find_nearest_neighbors(vertices, joints, n)
    assert indices.shape == weights.shape == (len(joints), size)
    assert np.all(indices >= 0) and np.all(indices < len(vertices))
    assert all(len(set(row)) == size for row in indices)
    assert np.all(np.isfinite(weights)) and np.all(weights >= 0)
    # Float32 summation can differ by one ULP even for the unchanged legacy
    # algorithm; random ordinary cases separately require exact old weights.
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=3e-7)
    return indices, weights


def ordinary():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [4, 0, 0], [10, 0, 0]], dtype=np.float32)
    joints = np.array([[0.5, 0, 0], [3, 0, 0]], dtype=np.float32)
    indices, weights = verify(vertices, joints, 2, 2)
    for i, joint in enumerate(joints):
        distances = np.linalg.norm(vertices - joint, axis=1)
        expected_ids = np.argpartition(distances, 2)[:2]
        expected = 1.0 / distances[expected_ids]
        expected /= expected.sum()
        np.testing.assert_array_equal(indices[i], expected_ids)
        np.testing.assert_array_equal(weights[i], expected)


def coincidence():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    joints = vertices[:1]
    indices, weights = verify(vertices, joints, 2, 2)
    np.testing.assert_array_equal(weights[0], indices[0] == 0)


def duplicate_coincidence():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [2, 0, 0]], dtype=np.float32)
    joints = vertices[:1]
    indices, weights = verify(vertices, joints, 3, 3)
    np.testing.assert_allclose(weights[0], 0.5 * (indices[0] != 1) * (indices[0] != 3))


def all_vertices(n):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    joints = np.array([[0.3, 0, 0]], dtype=np.float32)
    indices, weights = verify(vertices, joints, n, 3)
    expected = 1.0 / np.linalg.norm(vertices - joints[0], axis=1)
    expected /= expected.sum()
    np.testing.assert_allclose(weights[0], expected[indices[0]])


def random_ordinary():
    rng = np.random.default_rng(42)
    for _ in range(50):
        vertices = rng.normal(size=(20, 3)).astype(np.float32)
        joints = rng.normal(size=(5, 3)).astype(np.float32)
        for n in (1, 5, 10, 19):
            indices, weights = verify(vertices, joints, n, n)
            for i, joint in enumerate(joints):
                distances = np.linalg.norm(vertices - joint, axis=1)
                expected_ids = np.argpartition(distances, n)[:n]
                expected = 1.0 / distances[expected_ids]
                expected /= expected.sum()
                np.testing.assert_array_equal(indices[i], expected_ids)
                np.testing.assert_array_equal(weights[i], expected)


def one_vertex():
    vertices = np.array([[0, 0, 0]], dtype=np.float32)
    indices, weights = verify(vertices, vertices, 10, 1)
    np.testing.assert_array_equal(indices, [[0]])
    np.testing.assert_array_equal(weights, [[1.0]])


def invalid_input():
    joints = np.array([[0, 0, 0]], dtype=np.float32)
    for vertices, n in ((np.empty((0, 3)), 10), (joints, 0), (joints, -1)):
        try:
            find_nearest_neighbors(vertices, joints, n)
        except ValueError as exc:
            assert "at least one vertex" in str(exc), exc
        else:
            raise AssertionError("Expected a meaningful ValueError")


def actual_regressor():
    mesh = bpy.data.meshes.new("NN fixture")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [],
                     [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
    obj = bpy.data.objects.new("NN mesh", mesh)
    bpy.context.collection.objects.link(obj)
    armature = bpy.data.armatures.new("NN fixture")
    arm = bpy.data.objects.new("NN armature", armature)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    root = armature.edit_bones.new("root")
    root.head, root.tail = (0, 0, 0), (0, 0, 0.5)
    bpy.ops.object.mode_set(mode="OBJECT")
    # Real mesh and armature passed to both public regressor paths.
    for method in ("inverse_distance", "boundary_weights"):
        result = export_J_regressor_to_npy(
            obj, arm, n=10, influence_type=method, export_as_csv=False,
            kintree_table=np.array([[-1], [0]]), weights=np.ones((4, 1)))
        assert result.shape == (1, 4) and np.all(np.isfinite(result)), result
        np.testing.assert_array_equal(result, [[1, 0, 0, 0]])


def main():
    cases = [("ordinary", ordinary), ("coincidence", coincidence),
             ("duplicate coincidence", duplicate_coincidence),
             ("n equals vertex count", lambda: all_vertices(3)),
             ("n exceeds vertex count", lambda: all_vertices(10)),
             ("one vertex", one_vertex), ("invalid input", invalid_input),
             ("random ordinary", random_ordinary), ("real mesh armature", actual_regressor)]
    failed = []
    for name, run in cases:
        try:
            run()
            print("PASS", name)
        except Exception as exc:
            failed.append(name)
            print("FAIL", name, type(exc).__name__, str(exc))
    print(f"{len(cases) - len(failed)}/{len(cases)} passed")
    assert not failed, failed


if __name__ == "__main__":
    main()
