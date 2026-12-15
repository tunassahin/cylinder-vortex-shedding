import numpy as np
import pytest

import lbm


def test_lattice_weights_and_symmetry():
    assert lbm.W.sum() == pytest.approx(1.0)
    assert (lbm.W * lbm.EX).sum() == pytest.approx(0.0)
    assert (lbm.W * lbm.EX * lbm.EX).sum() == pytest.approx(1 / 3)      # c_s^2
    for i, o in enumerate(lbm.OPP):
        assert lbm.EX[o] == -lbm.EX[i] and lbm.EY[o] == -lbm.EY[i]


def test_geometry_matches_benchmark():
    s = lbm.Setup(d=20)
    assert s.nx == 440 and s.ny - 2 == 82                               # 22 D x 4.1 D
    assert s.u_mean * s.d / s.nu == pytest.approx(100.0)                # Re = 100
    solid, cyl = lbm.build_masks(s)
    assert abs(cyl.sum() - np.pi * (s.d / 2) ** 2) / cyl.sum() < 0.05


def test_wall_distances_are_valid():
    s = lbm.Setup(d=20)
    solid, cyl = lbm.build_masks(s)
    q = lbm.wall_distances(s, solid, cyl)
    links = q[q >= 0]
    assert len(links) > 4 * s.d                                         # every surface cell is reached
    assert links.min() > 0 and links.max() <= 1.0


def test_inlet_profile_mean_velocity():
    s = lbm.Setup(d=40)
    u = lbm.inlet_profile(s)[1:-1]
    assert u.max() == pytest.approx(s.u_max, rel=1e-3)
    assert u.mean() == pytest.approx(s.u_mean, rel=2e-3)


@pytest.fixture(scope="module")
def coarse_run():
    s = lbm.Setup(d=20)
    return lbm.analyse(lbm.run(s))


def test_strouhal_number(coarse_run):
    lo, hi = lbm.REFERENCE["St"]
    assert lo <= coarse_run["St"] <= hi


def test_lift_amplitude_close_to_reference(coarse_run):
    assert coarse_run["Cl_max"] == pytest.approx(1.0, rel=0.08)


def test_mean_drag_close_to_reference(coarse_run):
    assert coarse_run["Cd_mean"] == pytest.approx(3.23, rel=0.05)
