"""``gpevo`` CLI dispatch to vendored uspexkit helpers (lib / ffield / sample)."""
from __future__ import annotations

import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write


def test_lib_and_ffield_cli_dispatch(monkeypatch):
    import gpevo.uspexkit.core as core
    from gpevo.cli import main

    calls = []
    monkeypatch.setattr(core, "lib", lambda **kw: calls.append(("lib", kw)))
    monkeypatch.setattr(core, "ffield",
                        lambda **kw: calls.append(("ffield", kw)))

    main(["lib", "--json", "a.json", "--lib", "b.lib"])
    main(["ffield", "--jsonfile", "c.json", "--ffield", "d"])

    assert calls == [
        ("lib", {"jsonfile": "a.json", "libfile": "b.lib"}),
        ("ffield", {"jsonfile": "c.json", "ffieldfile": "d"}),
    ]


def test_lib_and_ffield_registered():
    from gpevo.cli import _build_parser

    sub_action = next(a for a in _build_parser()._actions
                      if isinstance(getattr(a, "choices", None), dict))
    assert "lib" in sub_action.choices
    assert "ffield" in sub_action.choices
    for name in ("lib", "ffield"):
        dests = {a.dest for a in sub_action.choices[name]._actions}
        assert "jsonfile" in dests


def test_sample_cli_dispatch(monkeypatch):
    import gpevo.uspexkit.core as core
    from gpevo.cli import main

    calls = []
    monkeypatch.setattr(core, "sample", lambda **kw: calls.append(kw))

    main(["sample", "--ind", "1 3 5"])
    main(["sample", "--ind", "0 2", "--t", "structures.traj"])

    assert calls == [
        {"ind": "1 3 5", "t": None},
        {"ind": "0 2", "t": "structures.traj"},
    ]


def test_sample_registered():
    from gpevo.cli import _build_parser

    sub_action = next(a for a in _build_parser()._actions
                      if isinstance(getattr(a, "choices", None), dict))
    assert "sample" in sub_action.choices
    dests = {a.dest for a in sub_action.choices["sample"]._actions}
    assert "ind" in dests
    assert "t" in dests


def _h2(energy=None):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[6.0, 6.0, 6.0], pbc=True)
    if energy is not None:
        atoms.calc = SinglePointCalculator(atoms, energy=energy)
    return atoms


def test_sample_cli_fills_missing_energies(tmp_path, monkeypatch):
    """Frames without a usable energy get 0.0; real energies are preserved.

    irff calls get_potential_energy() on every frame and raises
    ``RuntimeError: Atoms object has no calculator`` when it is missing.
    """
    from gpevo.cli import main

    frames = [_h2(-1.5), _h2(), _h2(-2.5), _h2(float("nan"))]
    write(str(tmp_path / "input.traj"), frames)
    monkeypatch.chdir(tmp_path)

    main(["sample", "--ind", "0 1 2 3", "--t", "input.traj"])

    out = read(str(tmp_path / "samples.traj"), index=":")
    assert len(out) == 4
    energies = [atoms.get_potential_energy() for atoms in out]  # must not raise
    assert energies[0] == pytest.approx(-1.5)
    assert energies[1] == pytest.approx(0.0)
    assert energies[2] == pytest.approx(-2.5)
    assert energies[3] == pytest.approx(0.0)


def test_sample_cli_fills_poscar_branch_energies(tmp_path, monkeypatch):
    from gpevo.cli import main

    folder = tmp_path / "7"
    folder.mkdir()
    write(str(folder / "POSCAR.7_opt"), _h2(), format="vasp")
    monkeypatch.chdir(tmp_path)

    main(["sample", "--ind", "7"])

    out = read(str(tmp_path / "samples.traj"), index=":")
    assert len(out) == 1
    assert out[0].get_potential_energy() == pytest.approx(0.0)
