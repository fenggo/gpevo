"""``uspexkit.calc`` matches on the search's already-relaxed geometry.

The query feature is a single-point irff evaluation of the Individuals.traj
frame; no GULP/ReaxFF re-relaxation, so it stays in the same feature space as
the MACE-relaxed training database (feature_mlp.csv).
"""
from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.trajectory import TrajectoryWriter


def _atoms():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[8.0, 8.0, 8.0], pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-12.5)
    return atoms


def test_calc_uses_input_geometry_without_relaxation(tmp_path, monkeypatch):
    import gpevo.uspexkit.core as core

    res = tmp_path / "results4"
    res.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    atoms = _atoms()
    with TrajectoryWriter(str(res / "Individuals.traj"), "w") as traj:
        traj.write(atoms)
    with TrajectoryWriter(str(data / "structures.traj"), "w") as traj:
        traj.write(atoms)
    # Two rows so np.loadtxt yields a 2-D feature matrix.
    row = ",".join(str(v) for v in range(10))
    body = "0," + row + "\n1," + row + "\n"
    (data / "feature_mlp.csv").write_text(", etot, ...\n" + body)
    (data / "feature.csv").write_text(", etot, ...\n" + body)

    seen = {}

    def fake_irff_feature(a, **kwargs):
        seen["atoms"] = a
        return tuple(np.zeros(13) for _ in range(4))

    def fake_search(feature, D, tolerance=0.01):
        seen["feature"] = feature
        return ((np.array([0]),), 0, 0.0)

    def forbid(name):
        def _raise(*args, **kwargs):
            raise AssertionError(f"{name} must not be called")
        return _raise

    for name in ("get_gulp_energy", "opt", "siesta_opt", "mace_opt",
                 "get_feature", "get_hbond_feature"):
        monkeypatch.setattr(core, name, forbid(name))
    monkeypatch.setattr(core, "get_irff_feature", fake_irff_feature)
    monkeypatch.setattr(core, "search_structure", fake_search)
    monkeypatch.chdir(res)

    core.calc(t="Individuals.traj", ids="1", ncpu=4)

    expected_density = (np.sum(atoms.get_masses()) / atoms.get_volume()
                        / 0.602214129)
    assert np.allclose(seen["atoms"].positions, atoms.positions)
    assert np.allclose(seen["atoms"].cell, atoms.cell)
    assert seen["feature"][-1] == pytest.approx(expected_density)
    assert (res / "1" / "POSCAR.1_opt").exists()
    assert len((res / "density.log").read_text().splitlines()) == 2
