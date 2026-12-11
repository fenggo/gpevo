"""abinitioCode 5 = in-process MACE relaxation.

MACE itself is not installed in every environment, so these tests cover the
dispatch points and the on-disk format (GULP-style output reused by the
existing Read_GULP / Read_GULP_Structure path).  The actual MACE optimisation
is a thin ASE call in Write_MACE.run_mace_relax.
"""
from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from gpevo.runtime import G, struct
from gpevo.FunctionFolder.AbinitCode.Write_MACE import _write_gulp_like
from gpevo.FunctionFolder.USPEX.src.gp_ml import gp_feature_code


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


def test_gp_feature_code_falls_back_to_lammps():
    assert gp_feature_code(struct(abinitioCode=[3, 5])) == 4
    assert gp_feature_code(struct(abinitioCode=[3, 4])) == 4
    assert gp_feature_code(struct(abinitioCode=[3])) == 3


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
