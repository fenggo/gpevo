"""abinitioCode 1 = in-process ReaxFF-nn (irff) relaxation.

Mirrors test_mace_relax.py / test_calcdata_mace.py: the dispatch points and
the on-disk format (GULP-style output reused by the existing Read_GULP path)
are covered with stubs, plus one light smoke test with real irff.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from gpevo.runtime import G, struct
from gpevo.FunctionFolder.AbinitCode.Write_MACE import (
    _atoms, _write_gulp_like, _OPTIMIZERS)
from gpevo.FunctionFolder.AbinitCode import Write_IRFF
from gpevo.FunctionFolder.USPEX.src.gp_ml import gp_feature_code


def test_helpers_are_reused_from_write_mace():
    assert Write_IRFF._atoms is _atoms
    assert Write_IRFF._write_gulp_like is _write_gulp_like
    assert Write_IRFF._OPTIMIZERS is _OPTIMIZERS
    assert set(_OPTIMIZERS) == {"bfgs", "lbfgs", "fire"}


def test_as_bool():
    assert Write_IRFF._as_bool(1) is True
    assert Write_IRFF._as_bool("yes") is True
    assert Write_IRFF._as_bool("ON") is True
    assert Write_IRFF._as_bool(0) is False
    assert Write_IRFF._as_bool("false") is False
    assert Write_IRFF._as_bool(None, False) is False
    assert Write_IRFF._as_bool("bogus", True) is True


def test_write_abinit_code_dispatches_code1(monkeypatch):
    import gpevo.FunctionFolder.AbinitCode.Write_AbinitCode as module

    calls = []
    monkeypatch.setattr(module, "run_irff_relax", lambda ind: calls.append(ind))
    module.Write_AbinitCode(1, 7)
    assert calls == [7]


def test_read_abinit_code_dispatches_code1(monkeypatch):
    import gpevo.FunctionFolder.AbinitCode.Read_AbinitCode as module

    calls = []
    monkeypatch.setattr(module, "Read_GULP",
                        lambda flag, ID=None: calls.append((flag, ID)) or 42)
    assert module.Read_AbinitCode(1, 1, "ID") == 42
    assert calls == [(1, "ID")]


def test_submit_nonparallel_code1_skips_external_command(monkeypatch):
    from gpevo.FunctionFolder.Submission import submitJob

    monkeypatch.setitem(G, "ORG_STRUC", struct(
        homePath="/tmp", commandExecutable=[""], abinitioCode=[1], gp=0))
    monkeypatch.setitem(G, "POP_STRUC", struct(
        POPULATION=[struct(Folder=1, Step=1)]))

    called = []
    monkeypatch.setattr(submitJob.subprocess, "run",
                        lambda *a, **k: called.append(1))

    assert submitJob._submit_nonparallel(0, 1, 1, "Random") == 100
    assert not called


def test_code_exec_line_never_launches_vasp_for_code1():
    from gpevo.FunctionFolder.Submission.submitJob import _code_exec_line
    from gpevo.runtime import struct

    ORG = struct(commandExecutable=["mpirun -n 24 gulp< input > output"],
                 abinitioCode=[1], gp=0)
    assert _code_exec_line(ORG, 1, 1) == ""
    assert _code_exec_line(ORG, 5, 1) == ""


def test_gp_feature_code_defaults_to_irff_for_code1():
    assert gp_feature_code(struct(abinitioCode=[1])) == 5
    assert gp_feature_code(struct(abinitioCode=[1, 1])) == 5
    assert gp_feature_code(struct(abinitioCode=[3, 1])) == 5


def test_gp_feature_code_obeys_unified_knob_for_code1():
    assert gp_feature_code(struct(abinitioCode=[1, 1], gpFeatureCode=4)) == 4
    assert gp_feature_code(struct(abinitioCode=[1, 1],
                                  gpFeatureCode="lammps")) == 4
    assert gp_feature_code(struct(abinitioCode=[1, 1],
                                  gpFeatureCode="irff")) == 5
    # The knob applies to every relaxation backend now.
    assert gp_feature_code(struct(abinitioCode=[3, 4], gpFeatureCode=3)) == 3


def test_input_knobs_parsed_from_input(tmp_path):
    from gpevo.FunctionFolder.USPEX.src.createORG_AbinitCode import (
        createORG_AbinitCode)
    from gpevo.FunctionFolder.USPEX.src.createORGDefault import createORGDefault

    (tmp_path / "INPUT.txt").write_text(
        "abinitioCode\n1\nENDabinit\n"
        "irffLibfile : custom.lib\n"
        "irffOptimizer : fire\n"
        "irffNN : 0\n"
        "irffEps : 0.07\n"
        "irffMaxStep : 7\n"
        "irffMaxMove : 0.2\n")
    G["ORG_STRUC"] = createORGDefault()
    createORG_AbinitCode(str(tmp_path / "INPUT.txt"))
    ORG = G["ORG_STRUC"]

    assert ORG.abinitioCode == [1]
    assert ORG.irffLibfile == "custom.lib"
    assert ORG.irffOptimizer == "fire"
    assert ORG.irffNN == 0
    assert ORG.irffEps == pytest.approx(0.07)
    assert ORG.irffMaxStep == pytest.approx(7.0)
    assert ORG.irffMaxMove == pytest.approx(0.2)


def test_resolve_irff_libfile_from_specific(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    specific = tmp_path / "Specific"
    specific.mkdir()
    (specific / "ffield.json").write_bytes(b"{}")
    ORG = struct(homePath=str(tmp_path), abinitioCode=[1])

    assert Write_IRFF.resolve_irff_libfile(ORG) == "ffield.json"
    assert (tmp_path / "ffield.json").read_bytes() == b"{}"


def test_resolve_irff_libfile_absolute_wins(tmp_path):
    explicit = tmp_path / "custom.json"
    explicit.write_bytes(b"{}")
    ORG = struct(homePath=str(tmp_path), abinitioCode=[1],
                 irffLibfile=str(explicit))
    assert Write_IRFF.resolve_irff_libfile(ORG) == str(explicit)


def test_resolve_irff_libfile_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ORG = struct(homePath=str(tmp_path), abinitioCode=[1])
    with pytest.raises(FileNotFoundError, match="Specific/ffield.json"):
        Write_IRFF.resolve_irff_libfile(ORG)


def test_resolve_irff_libfile_finds_repo_specific(tmp_path, monkeypatch):
    from gpevo.uspexkit.core import resolve_irff_libfile

    monkeypatch.chdir(tmp_path)
    found = resolve_irff_libfile()
    assert os.path.exists(found)
    assert os.path.basename(found) == "ffield.json"
    assert os.path.basename(os.path.dirname(found)) == "Specific"


def test_run_irff_relax_stubbed(tmp_path, monkeypatch):
    """Dispatch + on-disk format, with a stub calculator and optimizer."""
    import ase.filters
    import ase.optimize
    from gpevo.FunctionFolder.AbinitCode.Read_GULP import Read_GULP
    from gpevo.FunctionFolder.AbinitCode.Read_GULP_Structure import (
        Read_GULP_Structure)
    from ase.units import GPa

    monkeypatch.chdir(tmp_path)
    lib = tmp_path / "ffield.json"
    lib.write_text("{}")
    scaled = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]])
    ORG = struct(homePath=str(tmp_path), atomType=[6], abinitioCode=[1],
                 irffLibfile=str(lib), irffEps=0.07, irffMaxStep=7,
                 irffMaxMove=0.2, ExternalPressure=1.0,
                 irffOptimizer="bfgs")
    s = struct(numIons=[2], LATTICE=np.eye(3) * 10.0, COORDINATES=scaled)
    monkeypatch.setitem(G, "ORG_STRUC", ORG)
    monkeypatch.setitem(G, "POP_STRUC", struct(POPULATION=[s]))

    seen = {}

    class ConstCalc(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def calculate(self, atoms=None, properties=None,
                      system_changes=all_changes):
            Calculator.calculate(self, atoms, properties, system_changes)
            self.results = {
                "energy": -123.456,
                "forces": np.zeros((len(self.atoms), 3)),
                "stress": np.zeros(6),
            }

    monkeypatch.setattr(Write_IRFF, "_irff_calculator",
                        lambda libfile, nn=True: ConstCalc())

    class FakeFilter:
        def __init__(self, atoms, scalar_pressure=None):
            seen["pressure"] = scalar_pressure
            self.atoms = atoms

    class FakeOpt:
        def __init__(self, atoms, **kwargs):
            seen["init"] = kwargs
            self.atoms = atoms

        def run(self, fmax=None, steps=None):
            seen["run"] = (fmax, steps)

    monkeypatch.setattr(ase.filters, "FrechetCellFilter", FakeFilter)
    monkeypatch.setattr(ase.optimize, "BFGS", FakeOpt)

    energy = Write_IRFF.run_irff_relax(0)

    assert energy == pytest.approx(-123.456)
    assert seen["pressure"] == pytest.approx(1.0 * GPa)
    assert seen["run"] == (0.07, 7)
    assert seen["init"]["maxstep"] == pytest.approx(0.2)
    assert seen["init"]["trajectory"] == "calc.traj"
    assert Read_GULP(0) == 1
    assert Read_GULP(1) == pytest.approx(-123.456)
    coords, lattice = Read_GULP_Structure()
    assert np.allclose(coords, scaled)
    assert np.allclose(lattice, np.eye(3) * 10.0, atol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec("irff") is None,
                    reason="irff not installed")
def test_irff_opt_smoke():
    from ase.build import molecule
    from gpevo.uspexkit.core import irff_opt

    lib = os.path.join(os.path.dirname(__file__), "..", "Specific",
                       "ffield.json")
    atoms = molecule("CH4")
    atoms.center(vacuum=4.0)
    atoms.pbc = True
    relaxed = irff_opt(atoms, libfile=lib, max_step=2, eps=0.1)

    assert relaxed is not atoms
    assert relaxed.get_chemical_symbols() == atoms.get_chemical_symbols()
    # irff_opt detaches the calculator like mace_opt, so check the relaxed
    # geometry rather than asking Atoms for the energy.
    assert np.all(np.isfinite(relaxed.get_positions()))
    assert np.all(np.isfinite(relaxed.cell.array))


def test_calcdata_irff_uses_irff_opt_and_irff_features(tmp_path, monkeypatch):
    from ase import Atoms as _Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io.trajectory import TrajectoryWriter

    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    atoms = _Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                   cell=[8.0, 8.0, 8.0], pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-12.5)
    with TrajectoryWriter(str(tmp_path / "structures.traj"), "w") as traj:
        traj.write(atoms)

    calls = {"irff": 0, "opt": 0, "get_feature": 0, "hbond": 0,
             "irff_feature": 0}
    opts = {}

    def fake_irff(a, **kwargs):
        calls["irff"] += 1
        opts.update(kwargs)
        return a

    monkeypatch.setattr(core, "irff_opt", fake_irff)
    monkeypatch.setattr(core, "opt",
                        lambda a, **k: calls.__setitem__("opt", calls["opt"] + 1) or a)
    monkeypatch.setattr(core, "get_feature",
                        lambda a, **k: calls.__setitem__(
                            "get_feature", calls["get_feature"] + 1)
                        or np.arange(13, dtype=float))
    monkeypatch.setattr(core, "get_hbond_feature",
                        lambda a, **k: calls.__setitem__(
                            "hbond", calls["hbond"] + 1)
                        or np.arange(13, dtype=float))
    monkeypatch.setattr(core, "get_irff_feature",
                        lambda a, **k: calls.__setitem__(
                            "irff_feature", calls["irff_feature"] + 1)
                        or tuple(np.arange(13, dtype=float) for _ in range(4)))
    monkeypatch.setattr(core, "get_nmol", lambda a: 1)

    core.calcdata(traj="structures.traj", n=1, c="irff",
                  irffEps=0.07, step=7)

    assert calls == {"irff": 1, "opt": 0, "get_feature": 0, "hbond": 0,
                     "irff_feature": 1}
    assert opts["eps"] == 0.07
    assert opts["max_step"] == 7
    mlp = (tmp_path / "feature_mlp.csv").read_text().splitlines()
    assert len(mlp) == 2


def test_cli_calcdata_exposes_irff_options():
    from gpevo.cli import _build_parser

    args = _build_parser().parse_args([
        "calcdata", "--c=irff", "--irff-libfile=/tmp/f.json",
        "--irff-nn=0", "--irff-optimizer=fire", "--irff-eps=0.02",
        "--step=5", "--irff-max-move=0.2", "--code=gulp",
    ])
    assert args.c == "irff"
    assert args.irff_libfile == "/tmp/f.json"
    assert args.irff_nn == 0
    assert args.irff_optimizer == "fire"
    assert args.irff_eps == 0.02
    assert args.step == 5
    assert args.irff_max_move == pytest.approx(0.2)


def test_cli_calcdata_dispatch_passes_irff_options(monkeypatch):
    import gpevo.cli as cli
    import gpevo.uspexkit.core as core

    captured = {}

    def fake_calcdata(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(core, "calcdata", fake_calcdata)

    cli.main(["calcdata", "--c=irff", "--irff-eps=0.03"])
    assert captured["c"] == "irff"
    assert captured["irffEps"] == 0.03
    assert captured["code"] == "irff"


def test_get_irff_feature_uses_irff_not_gulp(tmp_path, monkeypatch):
    """Real single-point feature via irff: 4 x 14 components, no GULP call."""
    from ase import Atoms as _Atoms
    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(core, "get_feature",
                        lambda *a, **k: pytest.fail("GULP feature called"))
    a = _Atoms('CHO', positions=[[0, 0, 0], [1.1, 0, 0], [3.5, 0, 0]],
               cell=[16, 16, 16], pbc=True)
    e, e_cho, e_chn, e_chc = core.get_irff_feature(a)
    assert len(e) == 14 and abs(e[0] - sum(e[1:])) < 1e-9
    assert e[11] < 0.0
    assert abs(e_cho[11]) > abs(e[11])
    assert abs(e_chn[11]) < 1e-12 and abs(e_chc[11]) < 1e-12


def test_calcdata_irff_code_gulp_still_uses_gulp(tmp_path, monkeypatch):
    """Explicit --code=gulp remains available as an opt-in."""
    from ase import Atoms as _Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io.trajectory import TrajectoryWriter
    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    atoms = _Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                   cell=[8.0, 8.0, 8.0], pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-12.5)
    with TrajectoryWriter(str(tmp_path / "structures.traj"), "w") as traj:
        traj.write(atoms)
    calls = {"gulp": 0, "hbond": 0, "irff_feature": 0}
    monkeypatch.setattr(core, "irff_opt", lambda a, **k: a)
    monkeypatch.setattr(core, "get_feature",
                        lambda a, **k: (calls.__setitem__(
                            "gulp", calls["gulp"] + 1)
                            or np.arange(13, dtype=float)))
    monkeypatch.setattr(core, "get_hbond_feature",
                        lambda a, **k: (calls.__setitem__(
                            "hbond", calls["hbond"] + 1)
                            or np.arange(13, dtype=float)))
    monkeypatch.setattr(core, "get_irff_feature",
                        lambda a, **k: calls.__setitem__(
                            "irff_feature", calls["irff_feature"] + 1))
    monkeypatch.setattr(core, "get_nmol", lambda a: 1)

    core.calcdata(traj="structures.traj", n=1, c="irff", code="gulp")
    assert calls == {"gulp": 1, "hbond": 3, "irff_feature": 0}
