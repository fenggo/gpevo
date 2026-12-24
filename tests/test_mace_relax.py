"""abinitioCode 5 = in-process MACE relaxation.

MACE itself is not installed in every environment, so these tests cover the
dispatch points and the on-disk format (GULP-style output reused by the
existing Read_GULP / Read_GULP_Structure path).  The actual MACE optimisation
is a thin ASE call in Write_MACE.run_mace_relax.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from gpevo.runtime import G, struct
from gpevo.FunctionFolder.AbinitCode.Write_MACE import _write_gulp_like
from gpevo.FunctionFolder.USPEX.src.gp_ml import gp_feature_code


class _ConstCalc(Calculator):
    """Stub MACE calculator with the ASE reset/results protocol."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self):
        Calculator.__init__(self)
        self.resets = 0

    def calculate(self, atoms=None, properties=None,
                  system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        self.results = {"energy": -123.456,
                        "forces": np.zeros((len(self.atoms), 3)),
                        "stress": np.zeros(6)}

    def reset(self):
        Calculator.reset(self)
        self.resets += 1


def test_gulp_like_output_roundtrip(tmp_path, monkeypatch):
    from gpevo.FunctionFolder.AbinitCode.Read_GULP import Read_GULP
    from gpevo.FunctionFolder.AbinitCode.Read_GULP_Structure import (
        Read_GULP_Structure)

    monkeypatch.chdir(tmp_path)
    scaled = [[0.10, 0.10, 0.10], [0.20, 0.10, 0.10],
              [0.10, 0.20, 0.10], [0.10, 0.10, 0.20]]
    atoms = Atoms("CHHH", scaled_positions=scaled,
                  cell=[10.0, 11.0, 12.0], pbc=True)
    _write_gulp_like(atoms, -123.456)

    coords, lattice = Read_GULP_Structure()
    assert np.allclose(coords, np.asarray(scaled))
    assert np.allclose(lattice, atoms.cell.array, atol=1e-5)
    assert Read_GULP(0) == 1
    assert Read_GULP(1) == pytest.approx(-123.456)


def test_write_abinit_code_dispatches_code5(monkeypatch):
    import gpevo.FunctionFolder.AbinitCode.Write_AbinitCode as module

    calls = []
    monkeypatch.setattr(module, "run_mace_relax", lambda ind: calls.append(ind))
    module.Write_AbinitCode(5, 7)
    assert calls == [7]


def test_read_abinit_code_dispatches_code5(monkeypatch):
    import gpevo.FunctionFolder.AbinitCode.Read_AbinitCode as module

    calls = []
    monkeypatch.setattr(module, "Read_GULP",
                        lambda flag, ID=None: calls.append((flag, ID)) or 42)
    assert module.Read_AbinitCode(5, 1, "ID") == 42
    assert calls == [(1, "ID")]


def test_submit_nonparallel_code5_skips_external_command(monkeypatch):
    from gpevo.FunctionFolder.Submission import submitJob

    monkeypatch.setitem(G, "ORG_STRUC", struct(
        homePath="/tmp", commandExecutable=[""], abinitioCode=[5], gp=0))
    monkeypatch.setitem(G, "POP_STRUC", struct(
        POPULATION=[struct(Folder=1, Step=1)]))

    called = []
    monkeypatch.setattr(submitJob.subprocess, "run",
                        lambda *a, **k: called.append(1))

    assert submitJob._submit_nonparallel(0, 1, 5, "Random") == 100
    assert not called


def test_gp_feature_code_defaults_to_irff_for_mace():
    assert gp_feature_code(struct(abinitioCode=[3, 5])) == 5
    assert gp_feature_code(struct(abinitioCode=[3, 4])) == 5
    assert gp_feature_code(struct(abinitioCode=[3])) == 5
    # ReaxFF-nn in-process relaxation (code 1) behaves like MACE.
    assert gp_feature_code(struct(abinitioCode=[1, 1])) == 5


def test_gp_feature_code_obeys_unified_knob():
    assert gp_feature_code(struct(abinitioCode=[3, 5], gpFeatureCode=4)) == 4
    assert gp_feature_code(struct(abinitioCode=[3, 5], gpFeatureCode=3)) == 3
    assert gp_feature_code(struct(abinitioCode=[3, 5], gpFeatureCode=5)) == 5
    assert gp_feature_code(struct(abinitioCode=[3, 5],
                                  gpFeatureCode="lammps")) == 4
    assert gp_feature_code(struct(abinitioCode=[3, 5],
                                  gpFeatureCode="irff")) == 5
    assert gp_feature_code(struct(abinitioCode=[3, 5],
                                  gpFeatureCode="bogus")) == 5
    # The knob applies to every relaxation backend.
    assert gp_feature_code(struct(abinitioCode=[1, 1], gpFeatureCode=4)) == 4
    assert gp_feature_code(struct(abinitioCode=[3, 4], gpFeatureCode=3)) == 3


def test_gp_feature_code_parsed_from_input(tmp_path):
    from gpevo.FunctionFolder.USPEX.src.createORG_AbinitCode import (
        createORG_AbinitCode)
    from gpevo.FunctionFolder.USPEX.src.createORGDefault import createORGDefault
    from gpevo.runtime import G

    (tmp_path / "INPUT.txt").write_text(
        "abinitioCode\n5\nENDabinit\n4 : gpFeatureCode\n")
    G["ORG_STRUC"] = createORGDefault()
    createORG_AbinitCode(str(tmp_path / "INPUT.txt"))
    assert G["ORG_STRUC"].gpFeatureCode == 4
    assert gp_feature_code(G["ORG_STRUC"]) == 4


def test_read_gulp_structure_roundtrip(tmp_path, monkeypatch):
    from gpevo.uspexkit.core import read_gulp_structure

    monkeypatch.chdir(tmp_path)
    scaled = [[0.10, 0.10, 0.10], [0.20, 0.10, 0.10], [0.10, 0.20, 0.10]]
    atoms = Atoms("CHO", scaled_positions=scaled, cell=[10.0, 11.0, 12.0],
                  pbc=True)
    _write_gulp_like(atoms, -42.0)
    read_back = read_gulp_structure("optimized.structure")
    assert read_back.get_chemical_symbols() == ["C", "H", "O"]
    assert np.allclose(read_back.get_scaled_positions(), scaled)
    assert np.allclose(read_back.cell.array, atoms.cell.array, atol=1e-4)


def test_gp_mace_branch_is_single_point_only(tmp_path, monkeypatch):
    """With no GULP `input`, gp() features come from irff, not opt()."""
    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[8.0, 8.0, 8.0], pbc=True)
    calls = {"get_feature": 0, "hbond": 0, "opt": 0, "run_gulp": 0,
             "irff_feature": 0}

    monkeypatch.setattr(core, "exists", lambda path: False)
    monkeypatch.setattr(core, "read_gulp_structure",
                        lambda path="optimized.structure": atoms)
    monkeypatch.setattr(core, "get_feature",
                        lambda a, n=1, lib="reaxff_nn": (
                            calls.__setitem__("get_feature", calls["get_feature"] + 1)
                            or np.arange(13, dtype=float)))
    monkeypatch.setattr(core, "get_hbond_feature",
                        lambda a, n=1, elements="": (
                            calls.__setitem__("hbond", calls["hbond"] + 1)
                            or np.arange(13, dtype=float)))
    monkeypatch.setattr(core, "get_irff_feature",
                        lambda a, **k: (
                            calls.__setitem__("irff_feature",
                                              calls["irff_feature"] + 1)
                            or tuple(np.arange(13, dtype=float)
                                     for _ in range(4))))
    monkeypatch.setattr(core, "opt",
                        lambda *a, **k: calls.__setitem__("opt", calls["opt"] + 1))
    monkeypatch.setattr(core, "run_gulp",
                        lambda *a, **k: calls.__setitem__(
                            "run_gulp", calls["run_gulp"] + 1))

    # gp() fails later on the missing ../data/feature_mlp.csv; we only care
    # about which feature path it took before that point.
    with pytest.raises(Exception):
        core.gp(dat="data", n=1)

    assert calls == {"get_feature": 0, "hbond": 0, "opt": 0,
                     "run_gulp": 0, "irff_feature": 1}


def test_gp_gulp_feature_code_is_single_point_only(tmp_path, monkeypatch):
    """Explicit code=3 keeps the GULP single-point feature path."""
    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[8.0, 8.0, 8.0], pbc=True)
    calls = {"get_feature": 0, "hbond": 0, "opt": 0, "run_gulp": 0}

    monkeypatch.setattr(core, "exists", lambda path: False)
    monkeypatch.setattr(core, "read_gulp_structure",
                        lambda path="optimized.structure": atoms)
    monkeypatch.setattr(core, "get_feature",
                        lambda a, n=1, lib="reaxff_nn": (
                            calls.__setitem__("get_feature", calls["get_feature"] + 1)
                            or np.arange(13, dtype=float)))
    monkeypatch.setattr(core, "get_hbond_feature",
                        lambda a, n=1, elements="": (
                            calls.__setitem__("hbond", calls["hbond"] + 1)
                            or np.arange(13, dtype=float)))
    monkeypatch.setattr(core, "opt",
                        lambda *a, **k: calls.__setitem__("opt", calls["opt"] + 1))
    monkeypatch.setattr(core, "run_gulp",
                        lambda *a, **k: calls.__setitem__(
                            "run_gulp", calls["run_gulp"] + 1))

    with pytest.raises(Exception):
        core.gp(dat="data", n=1, code=3)

    assert calls == {"get_feature": 1, "hbond": 3, "opt": 0, "run_gulp": 0}


def test_gp_irff_branch_reads_lammps_coo_and_gulp_cif(tmp_path, monkeypatch):
    """With code=5, geometry is read from coo or gulp.cif, never re-relaxed."""
    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[8.0, 8.0, 8.0], pbc=True)
    seen = {"irff_feature": 0, "atoms": None}
    monkeypatch.setattr(core, "exists", lambda path: True)
    monkeypatch.setattr(core, "read",
                        lambda path, **k: (seen.__setitem__("atoms", path)
                                           or atoms))
    monkeypatch.setattr(core, "get_irff_feature",
                        lambda a, **k: (seen.__setitem__(
                            "irff_feature", seen["irff_feature"] + 1)
                            or tuple(np.arange(13, dtype=float)
                                     for _ in range(4))))
    monkeypatch.setattr(core, "write_output", lambda e=None: None)
    monkeypatch.setattr(core, "run_gulp",
                        lambda *a, **k: pytest.fail("run_gulp called"))
    monkeypatch.setattr(core, "get_lammps_energies",
                        lambda *a, **k: pytest.fail("lammps called"))

    with pytest.raises(Exception):
        core.gp(dat="data", n=1)
    assert seen == {"irff_feature": 1, "atoms": "coo"}


def test_gp_lammps_backend_after_mace_reads_relaxed_geometry(tmp_path, monkeypatch):
    """With gpFeatureCode=4, MACE's geometry is handed to LAMMPS."""
    import gpevo.uspexkit.core as core

    monkeypatch.chdir(tmp_path)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[8.0, 8.0, 8.0], pbc=True)
    seen = {"read": 0, "feature_atoms": None, "hbond_atoms": None}

    monkeypatch.setattr(core, "exists", lambda path: False)
    monkeypatch.setattr(core, "read_gulp_structure",
                        lambda path="optimized.structure": (
                            seen.__setitem__("read", seen["read"] + 1) or atoms))
    monkeypatch.setattr(core, "get_lammps_feature",
                        lambda a, n=1, ffield="ffield", step=1000: (
                            seen.__setitem__("feature_atoms", a)
                            or np.arange(13, dtype=float)))
    monkeypatch.setattr(core, "get_lammps_hbond_feature",
                        lambda n=1, target="cho", atoms=None, step=1000: (
                            seen.__setitem__("hbond_atoms", atoms)
                            or np.arange(13, dtype=float)))

    with pytest.raises(Exception):
        core.gp(dat="data", n=1, code=4)

    assert seen["read"] == 1
    assert seen["feature_atoms"] is atoms
    assert seen["hbond_atoms"] is atoms


def test_mace_model_read_from_specific(tmp_path, monkeypatch):
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module

    monkeypatch.chdir(tmp_path)
    specific = tmp_path / "Specific"
    specific.mkdir()
    (specific / "mace_pot.model").write_bytes(b"dummy-model")
    ORG = struct(homePath=str(tmp_path), atomType=[6], abinitioCode=[5])

    assert module.resolve_mace_model(ORG) == "mace_pot.model"
    assert (tmp_path / "mace_pot.model").read_bytes() == b"dummy-model"


def test_run_mace_relax_requires_potential(tmp_path, monkeypatch):
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(G, "ORG_STRUC", struct(
        homePath=str(tmp_path), atomType=[6], abinitioCode=[5]))
    monkeypatch.setitem(G, "POP_STRUC", struct(POPULATION=[struct()]))

    with pytest.raises(FileNotFoundError, match="Specific/mace_pot.model"):
        module.run_mace_relax(0)


def test_mace_relax_options_shared_with_calcdata():
    """Both relaxation paths read the same code-5 knobs from one helper."""
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module

    ORG = struct(maceDevice="cpu", maceOptimizer="lbfgs", maceEps=0.02,
                 maceMaxMove=0.3, ExternalPressure=2.0)
    assert module.mace_relax_options(ORG) == {
        "device": "cpu", "optimizer": "lbfgs", "eps": 0.02,
        "max_move": 0.3, "pressure": 2.0}
    assert module.mace_relax_options() == {
        "device": None, "optimizer": "bfgs", "eps": 0.05,
        "max_move": 0.1, "pressure": 0.0}


def test_mace_calculator_is_cached_per_model_and_device(tmp_path, monkeypatch):
    """One GPU-resident model per (model, device), not one per structure."""
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "_CALCULATOR_CACHE", {})
    built = []

    class FakeMACECalculator:
        def __init__(self, model_paths, device):
            built.append((model_paths, device))

    # Stub the optional mace package without importing it.
    fake_pkg = types.ModuleType("mace")
    fake_calcs = types.ModuleType("mace.calculators")
    fake_calcs.MACECalculator = FakeMACECalculator
    fake_pkg.calculators = fake_calcs
    monkeypatch.setitem(sys.modules, "mace", fake_pkg)
    monkeypatch.setitem(sys.modules, "mace.calculators", fake_calcs)

    first = module._mace_calculator("mace_pot.model", "cpu")
    assert module._mace_calculator("mace_pot.model", "cpu") is first
    assert module._mace_calculator("other.model", "cpu") is not first
    assert module._mace_calculator("mace_pot.model", "cuda") is not first
    assert len(built) == 3


def test_check_relaxation_rejects_diverged_results():
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module
    from ase import Atoms as _Atoms

    atoms = _Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]],
                   cell=[8.0] * 3, pbc=True)
    calc = _ConstCalc()
    calc.results = {"energy": -30.0, "forces": np.zeros((2, 3)),
                    "stress": np.zeros(6)}
    atoms.calc = calc
    module._check_relaxation(atoms)          # physical values pass

    for energy, forces in ((float("nan"), np.zeros((2, 3))),
                           (-1.0e12, np.zeros((2, 3))),
                           (-30.0, np.full((2, 3), 1.0e9))):
        calc.results = {"energy": energy, "forces": forces,
                        "stress": np.zeros(6)}
        with pytest.raises(module._RelaxationDiverged):
            module._check_relaxation(atoms)


def test_guard_escalates_complex_cell_logm():
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module

    class FakeOpt:
        def attach(self, function, interval=1):
            pass

    with pytest.raises(module._RelaxationDiverged):
        with module.guard_mace_relaxation(FakeOpt(), None):
            import warnings
            warnings.warn(
                "Casting complex values to real discards the imaginary part",
                module._COMPLEX_WARNING)


def test_release_memory_only_empties_cuda_cache_for_cuda(monkeypatch):
    import torch
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module

    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache",
                        lambda: calls.append(1))

    module._release_memory("cpu")       # must not initialise a CUDA context
    module._release_memory("cuda")
    assert calls == [1]


def test_run_mace_relax_reuses_calculator_and_cleans_up(tmp_path, monkeypatch):
    import ase.filters
    import ase.optimize
    from ase.units import GPa
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module

    monkeypatch.chdir(tmp_path)
    scaled = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]])
    monkeypatch.setitem(G, "ORG_STRUC", struct(
        homePath=str(tmp_path), atomType=[6], abinitioCode=[5],
        maceDevice="cpu", maceEps=0.07, maceMaxStep=7, maceMaxMove=0.2,
        ExternalPressure=1.0))
    monkeypatch.setitem(G, "POP_STRUC", struct(POPULATION=[struct(
        numIons=[2], LATTICE=np.eye(3) * 10.0, COORDINATES=scaled)]))
    monkeypatch.setattr(module, "resolve_mace_model",
                        lambda ORG: "mace_pot.model")

    calc = _ConstCalc()
    calls, releases, seen = [], [], {}

    def fake_calculator(path, device):
        calls.append((path, device))
        return calc

    monkeypatch.setattr(module, "_mace_calculator", fake_calculator)
    monkeypatch.setattr(module, "_release_memory",
                        lambda device=None: releases.append(device))

    class FakeFilter:
        def __init__(self, atoms, scalar_pressure=None):
            seen["pressure"] = scalar_pressure
            seen["atoms"] = atoms
            self.atoms = atoms

    class FakeOpt:
        def __init__(self, atoms, **kwargs):
            seen["init"] = kwargs
            self.atoms = atoms

        def attach(self, function, interval=1):
            pass

        def run(self, fmax=None, steps=None):
            seen["run"] = (fmax, steps)

    monkeypatch.setattr(ase.filters, "ExpCellFilter", FakeFilter)
    monkeypatch.setattr(ase.optimize, "BFGS", FakeOpt)

    assert module.run_mace_relax(0) == pytest.approx(-123.456)
    assert module.run_mace_relax(0) == pytest.approx(-123.456)

    assert calls == [("mace_pot.model", "cpu")] * 2
    assert releases == ["cpu", "cpu"]
    assert calc.resets == 4          # before/after each relaxation
    assert calc.atoms is None
    assert seen["atoms"].calc is None
    assert "trajectory" not in seen["init"]
    assert seen["pressure"] == pytest.approx(1.0 * GPa)
    assert seen["run"] == (0.07, 7)
    assert seen["init"]["maxstep"] == pytest.approx(0.2)


def test_run_mace_relax_divergence_discards_stale_outputs(tmp_path, monkeypatch):
    """A diverged relaxation must not let Reading() reuse the previous geometry."""
    import ase.filters
    import ase.optimize
    import gpevo.FunctionFolder.AbinitCode.Write_MACE as module

    monkeypatch.chdir(tmp_path)
    (tmp_path / "optimized.structure").write_text("dump\n")
    (tmp_path / "output").write_text(" Total lattice energy : -18709.0 eV\n")

    scaled = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]])
    monkeypatch.setitem(G, "ORG_STRUC", struct(
        homePath=str(tmp_path), atomType=[6], abinitioCode=[5],
        maceDevice="cpu"))
    monkeypatch.setitem(G, "POP_STRUC", struct(POPULATION=[struct(
        numIons=[2], LATTICE=np.eye(3) * 10.0, COORDINATES=scaled)]))
    monkeypatch.setattr(module, "resolve_mace_model",
                        lambda ORG: "mace_pot.model")

    calc = _ConstCalc()
    released = []
    monkeypatch.setattr(module, "_mace_calculator",
                        lambda path, device: calc)
    monkeypatch.setattr(module, "_release_memory",
                        lambda device=None: released.append(device))

    class FakeFilter:
        def __init__(self, atoms, scalar_pressure=None):
            self.atoms = atoms

    class FakeOpt:
        def __init__(self, atoms, **kwargs):
            self.atoms = atoms

        def attach(self, function, interval=1):
            self.guard = function

        def run(self, fmax=None, steps=None):
            calc.results = {"energy": 1.0e12,
                            "forces": np.full((2, 3), 1.0e9),
                            "stress": np.zeros(6)}
            self.guard()      # ASE observer fires after a step

    monkeypatch.setattr(ase.filters, "ExpCellFilter", FakeFilter)
    monkeypatch.setattr(ase.optimize, "BFGS", FakeOpt)

    assert module.run_mace_relax(0) is None
    assert not (tmp_path / "optimized.structure").exists()
    assert not (tmp_path / "output").exists()
    assert released == ["cpu"]
