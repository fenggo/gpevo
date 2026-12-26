"""Tests for ``pack`` density filtering."""
from __future__ import annotations

from ase import Atoms
from ase.io import write

from gpevo.uspexkit.core import _crystal_density, pack


def _crystal(cell):
    return Atoms("C4", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                 cell=[cell, cell, cell], pbc=True)


def _headers(path):
    with open(path, encoding="utf-8") as fp:
        return [line.split()[0] for line in fp if line.startswith("EA")]


def test_crystal_density():
    assert abs(_crystal_density(_crystal(5.0)) - 0.6382314553765644) < 1e-6
    assert _crystal_density(Atoms("C", positions=[[0, 0, 0]],
                                 cell=[0, 0, 0], pbc=False)) == float("-inf")


def test_pack_traj_min_density(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    traj = tmp_path / "frames.traj"
    write(traj, [_crystal(5.0), _crystal(8.0), _crystal(4.0)])

    pack(output="POSCARS", traj=str(traj), range_="0:3", min_density=0.5)
    assert _headers("POSCARS") == ["EA1", "EA3"]

    pack(output="POSCARS_ALL", traj=str(traj), range_="0:3")
    assert _headers("POSCARS_ALL") == ["EA1", "EA2", "EA3"]


def test_pack_poscars_min_density(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    write("POSCAR.1", _crystal(8.0), format="vasp")
    write("POSCAR.2", _crystal(4.0), format="vasp")

    pack(output="POSCARS", min_density=0.5)
    assert _headers("POSCARS") == ["EA2"]


def test_pack_cli_dispatch(monkeypatch):
    from gpevo.cli import _build_parser, main
    import gpevo.uspexkit.core as core

    parsed = vars(_build_parser().parse_args(
        ["pack", "--traj", "x.traj", "--range", "0:5", "--min-density", "1.2"]))
    assert parsed["min_density"] == 1.2

    calls = []
    monkeypatch.setattr(core, "pack", lambda **kw: calls.append(kw))
    main(["pack", "--traj", "x.traj", "--range", "0:5", "--min-density", "1.2"])
    assert calls == [{"output": "POSCARS", "traj": "x.traj", "range_": "0:5",
                      "min_density": 1.2}]
