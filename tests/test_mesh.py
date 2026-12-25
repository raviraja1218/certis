import numpy as np
import pytest

from sim import mesh
from tools import config

POINTS, TETS = mesh.flap()
FACES = mesh.surface(TETS)


def test_counts_match_the_contract():
    wanted = config.contract()["mesh"]
    assert len(POINTS) == wanted["points"] and len(TETS) == wanted["tetrahedra"]
    assert len(np.unique(POINTS, axis=0)) == len(POINTS)
    assert np.array_equal(np.unique(TETS), np.arange(len(POINTS)))
    assert len(mesh.clamped(POINTS)) == 48 and len(FACES) == 1752


@pytest.mark.parametrize("thickness", [4.0, 6.0, 8.0, 10.0, 12.0])
@pytest.mark.parametrize("fine", [False, True])
def test_volume_and_no_inverted_elements(thickness, fine):
    points, tets = mesh.flap(thickness, fine)
    volume = mesh.volumes(points, tets)
    assert config.meets("inverted_elements", int((volume <= 0).sum()))
    assert volume.sum() == pytest.approx(80 * 50 * thickness, rel=1e-12)


def test_thickness_keeps_the_numbering():
    points, tets = mesh.flap(8.0)
    assert np.array_equal(tets, TETS)
    assert np.array_equal(points[:, :2], POINTS[:, :2])


def test_surface_is_closed_and_points_outwards():
    edges = np.concatenate([FACES[:, [0, 1]], FACES[:, [1, 2]], FACES[:, [2, 0]]])
    forward, backward = {tuple(e) for e in edges}, {tuple(e) for e in edges[:, ::-1]}
    assert len(forward) == len(edges) and forward == backward
    a, b, c = np.transpose(POINTS[FACES], (1, 0, 2))
    assert np.einsum("ij,ij->", a, np.cross(b, c)) / 6 == pytest.approx(24000)


@pytest.mark.parametrize("width", [8.0, 12.0, 15.0])
def test_band_is_next_to_the_clamped_edge(width):
    inside = mesh.band(POINTS, TETS, width)
    centres = POINTS[TETS].mean(1)[:, 0]
    assert len(inside) > 0 and centres[inside].max() <= width
    assert np.delete(centres, inside).min() > width


@pytest.mark.parametrize("y", np.linspace(0, 50, 11))
def test_grip_works_anywhere_on_the_free_edge(y):
    held = mesh.grip(POINTS, (80.0, y))
    assert len(held) >= 9 and set(POINTS[held][:, 2]) == {0.0, 3.0, 6.0}
    assert POINTS[held][:, 0].min() > 15


def test_saved_file_matches_the_code():
    saved = np.load(mesh.OUT / "mesh.npz")
    assert np.array_equal(saved["points_mm"], POINTS) and np.array_equal(saved["tetrahedra"], TETS)
    assert np.array_equal(saved["surface"], FACES)
    assert np.array_equal(saved["clamped"], mesh.clamped(POINTS))
