"""``calcdata --c mace`` relaxes with MACE and extracts features with irff.

MACE itself is heavy, so the dispatch tests stub the calculator; one resolver
test checks that the potential shipped in Specific/ is found.  Feature
extraction is always single-point (no second geometry optimisation); GULP and
LAMMPS remain opt-in via ``--code``.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.trajectory import TrajectoryWriter



def _write_traj(path, energy=-12.5):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[8.0, 8.0, 8.0], pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=energy)
    with TrajectoryWriter(str(path), "w") as traj:
        traj.write(atoms)


def test_resolve_mace_model_finds_repo_specific(tmp_path, monkeypatch):
    from gpevo.uspexkit.core import resolve_mace_model

    monkeypatch.chdir(tmp_path)
    found = resolve_mace_model()
    assert os.path.exists(found)
    assert os.path.basename(found) == "mace_pot.model"
    assert os.path.basename(os.path.dirname(found)) == "Specific"


def test_resolve_mace_model_prefers_explicit(tmp_path):
    from gpevo.uspexkit.core import resolve_mace_model

    model = tmp_path / "custom.model"
    model.write_bytes(b"x")
    assert resolve_mace_model(str(model)) == str(model.resolve())


def test_calcdata_mace_uses_irff_single_point_features(tmp_path, monkeypatch):
    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    _write_traj(tmp_path / "structures.traj")
    calls = {"mace": 0, "opt": 0, "get_feature": 0, "hbond": 0,
             "irff_feature": 0}
    opts = {}

    def fake_mace(atoms, **kwargs):
        calls["mace"] += 1
        opts.update(kwargs)
        return atoms

    def fake_opt(atoms, **kwargs):
        calls["opt"] += 1
        return atoms

    def fake_gulp(atoms, **kwargs):
        calls["get_feature"] += 1
        return np.arange(13, dtype=float)

    def fake_hbond(atoms, **kwargs):
        calls["hbond"] += 1
        return np.arange(13, dtype=float)

    def fake_irff(atoms, **kwargs):
        calls["irff_feature"] += 1
        return tuple(np.arange(13, dtype=float) for _ in range(4))

    monkeypatch.setattr(core, "mace_opt", fake_mace)
    monkeypatch.setattr(core, "opt", fake_opt)
    monkeypatch.setattr(core, "get_feature", fake_gulp)
    monkeypatch.setattr(core, "get_hbond_feature", fake_hbond)
    monkeypatch.setattr(core, "get_irff_feature", fake_irff)
    monkeypatch.setattr(core, "get_nmol", lambda atoms: 1)

    core.calcdata(traj="structures.traj", n=1, c="mace",
                  maceEps=0.07, step=7)

    assert calls == {"mace": 1, "opt": 0, "get_feature": 0, "hbond": 0,
                     "irff_feature": 1}
    assert opts["eps"] == 0.07
    assert opts["max_step"] == 7
    # one header + one data row, and the trajectory got the relaxed geometry
    mlp = (tmp_path / "feature_mlp.csv").read_text().splitlines()
    assert len(mlp) == 2
    from ase.io import read
    frames = read(str(tmp_path / "structures_mlp.traj"), index=":")
    assert len(frames) == 1


def test_calcdata_nn_still_relaxes_with_reaxff(tmp_path, monkeypatch):
    """The existing c='nn' path is untouched (opt() still called)."""
    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    _write_traj(tmp_path / "structures.traj")
    calls = {"mace": 0, "opt": 0}

    monkeypatch.setattr(core, "mace_opt",
                        lambda a, **k: (calls.__setitem__("mace", 1) or a))

    def fake_reaxff_opt(**kwargs):
        calls["opt"] = 1
        return kwargs["atoms"]

    monkeypatch.setattr(core, "opt", fake_reaxff_opt)
    monkeypatch.setattr(core, "get_irff_feature",
                        lambda a, **k: tuple(np.arange(13, dtype=float)
                                            for _ in range(4)))
    monkeypatch.setattr(core, "get_nmol", lambda atoms: 1)

    core.calcdata(traj="structures.traj", n=1, c="nn")
    assert calls == {"mace": 0, "opt": 1}


def test_mace_opt_divergence_fails_fast(tmp_path, monkeypatch):
    """calcdata must stop with a clear error instead of hanging on a bad cell."""
    import ase.filters
    import ase.optimize
    import gpevo.uspexkit.core as core
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as wm
    from test_mace_relax import _ConstCalc

    monkeypatch.chdir(tmp_path)
    calc = _ConstCalc()
    monkeypatch.setattr(core, "resolve_mace_model",
                        lambda model=None: "mace_pot.model")
    monkeypatch.setattr(wm, "_mace_calculator", lambda path, device: calc)
    monkeypatch.setattr(wm, "_release_memory", lambda device=None: None)

    class FakeFilter:
        def __init__(self, atoms, scalar_pressure=None):
            self.atoms = atoms

    class FakeOpt:
        def __init__(self, atoms, **kwargs):
            self.atoms = atoms

        def attach(self, function, interval=1):
            self.guard = function

        def run(self, fmax=None, steps=None):
            calc.results = {"energy": -1.0e15,
                            "forces": np.full((2, 3), 1.0e12),
                            "stress": np.zeros(6)}
            self.guard()

    monkeypatch.setattr(ase.filters, "ExpCellFilter", FakeFilter)
    monkeypatch.setattr(ase.optimize, "BFGS", FakeOpt)

    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[8.0] * 3, pbc=True)
    with pytest.raises(RuntimeError, match="MACE relaxation diverged"):
        core.mace_opt(atoms, device="cpu")


def test_calcdata_mace_uses_input_code5_options(tmp_path, monkeypatch):
    """calcdata --c mace relaxes with the search's INPUT.txt code-5 knobs."""
    import gpevo.uspexkit.core as core

    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "INPUT.txt").write_text(
        "% abinitioCode\n5 5\n% ENDabinit\n"
        "0.02 : maceEps\n"
        "0.2 : maceMaxMove\n"
        "fire : maceOptimizer\n"
        "cpu : maceDevice\n"
        "3.0 : ExternalPressure (GPa)\n")
    monkeypatch.chdir(data)
    _write_traj(data / "structures.traj")

    opts = {}

    def fake_mace(atoms, **kwargs):
        opts.update(kwargs)
        return atoms

    monkeypatch.setattr(core, "mace_opt", fake_mace)
    monkeypatch.setattr(core, "get_irff_feature",
                        lambda a, **k: tuple(np.arange(13, dtype=float)
                                             for _ in range(4)))
    monkeypatch.setattr(core, "get_nmol", lambda a: 1)

    core.calcdata(traj="structures.traj", n=1, c="mace", step=7)

    assert opts["eps"] == 0.02
    assert opts["max_move"] == 0.2
    assert opts["optimizer"] == "fire"
    assert opts["device"] == "cpu"
    assert opts["pressure"] == 3.0
    assert opts["max_step"] == 7       # calcdata's --step, not code-5's 500


def test_calcdata_mace_cli_overrides_input(tmp_path, monkeypatch):
    """An explicit CLI MACE option still wins over INPUT.txt."""
    import gpevo.uspexkit.core as core

    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "INPUT.txt").write_text("0.02 : maceEps\n0.2 : maceMaxMove\n")
    monkeypatch.chdir(data)
    _write_traj(data / "structures.traj")
    opts = {}
    monkeypatch.setattr(core, "mace_opt",
                        lambda atoms, **kwargs: (opts.update(kwargs) or atoms))
    monkeypatch.setattr(core, "get_irff_feature",
                        lambda a, **k: tuple(np.arange(13, dtype=float)
                                             for _ in range(4)))
    monkeypatch.setattr(core, "get_nmol", lambda a: 1)

    core.calcdata(traj="structures.traj", n=1, c="mace", step=7,
                  maceEps=0.07, maceMaxMove=0.4, maceOptimizer="lbfgs")

    assert opts["eps"] == 0.07
    assert opts["max_move"] == 0.4
    assert opts["optimizer"] == "lbfgs"


def test_cli_calcdata_mace_defaults_follow_input():
    from gpevo.cli import _build_parser

    args = _build_parser().parse_args(["calcdata", "--c=mace"])
    assert args.mace_eps is None
    assert args.mace_max_move is None
    assert args.mace_optimizer is None
    assert args.step == 1000


def test_cli_calcdata_exposes_mace_options():
    from gpevo.cli import _build_parser

    args = _build_parser().parse_args([
        "calcdata", "--c=mace", "--mace-model=/tmp/m.model",
        "--mace-eps=0.02", "--step=5", "--mace-device=cpu",
        "--mace-optimizer=fire", "--code=gulp",
    ])
    assert args.c == "mace"
    assert args.code == "gulp"
    assert _build_parser().parse_args(["calcdata"]).code == "irff"
    assert args.mace_model == "/tmp/m.model"
    assert args.mace_eps == 0.02
    assert args.step == 5
    assert args.mace_device == "cpu"
    assert args.mace_optimizer == "fire"


def test_cli_calcdata_dispatch_passes_mace_options(monkeypatch):
    import gpevo.cli as cli

    captured = {}

    class FakeCore:
        @staticmethod
        def calcdata(**kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(cli, "calcdata", FakeCore.calcdata, raising=False)
    # cli imports calcdata from core inside main(); stub that import target.
    import gpevo.uspexkit.core as core
    monkeypatch.setattr(core, "calcdata", FakeCore.calcdata)

    cli.main(["calcdata", "--c=mace", "--mace-eps=0.03"])
    assert captured["c"] == "mace"
    assert captured["maceEps"] == 0.03
    assert captured["code"] == "irff"


def test_mace_opt_reuses_shared_calculator_and_cleans_up(tmp_path, monkeypatch):
    import ase.filters
    import ase.optimize
    import gpevo.uspexkit.core as core
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module
    from test_mace_relax import _ConstCalc

    monkeypatch.chdir(tmp_path)
    calc = _ConstCalc()
    seen = {}

    monkeypatch.setattr(core, "resolve_mace_model",
                        lambda model=None: "mace_pot.model")
    monkeypatch.setattr(module, "_mace_calculator",
                        lambda path, device: (seen.__setitem__("path", path)
                                               or calc))
    monkeypatch.setattr(module, "_release_memory",
                        lambda device=None: seen.__setitem__("released", device))

    class FakeFilter:
        def __init__(self, atoms, scalar_pressure=None):
            seen["filter"] = "ExpCellFilter"
            self.atoms = atoms

    class FakeOpt:
        def __init__(self, atoms, **kwargs):
            self.atoms = atoms

        def attach(self, function, interval=1):
            pass

        def run(self, fmax=None, steps=None):
            seen["run"] = (fmax, steps)

    monkeypatch.setattr(ase.filters, "ExpCellFilter", FakeFilter)
    monkeypatch.setattr(ase.optimize, "BFGS", FakeOpt)

    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[8.0, 8.0, 8.0], pbc=True)
    relaxed = core.mace_opt(atoms, device="cpu", eps=0.07, max_step=7)

    assert relaxed is not atoms
    assert relaxed.calc is None
    assert calc.atoms is None
    assert seen == {"path": "mace_pot.model", "run": (0.07, 7),
                    "released": "cpu", "filter": "ExpCellFilter"}
