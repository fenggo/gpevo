"""Python equivalent of Write_AbinitCode.m (codes 1, 3, 4 and 5)."""
from __future__ import annotations

from gpevo.FunctionFolder.AbinitCode.Write_GULP import Write_GULP
from gpevo.FunctionFolder.AbinitCode.Write_IRFF import run_irff_relax
from gpevo.FunctionFolder.AbinitCode.Write_LAMMPS import Write_LAMMPS
from gpevo.FunctionFolder.AbinitCode.Write_MACE import run_mace_relax


def Write_AbinitCode(code, ind):
    if code == 1:                       # ReaxFF-nn (irff), in-process
        return run_irff_relax(ind)
    if code == 3:
        return Write_GULP(ind)
    if code == 4:
        return Write_LAMMPS(ind)
    if code == 5:                       # MACE, in-process
        return run_mace_relax(ind)
    raise NotImplementedError(f"abinitioCode {code} is not ported yet")
