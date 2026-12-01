"""Python equivalent of Write_AbinitCode.m (codes 3 and 4)."""
from __future__ import annotations

from gpevo.FunctionFolder.AbinitCode.Write_GULP import Write_GULP
from gpevo.FunctionFolder.AbinitCode.Write_LAMMPS import Write_LAMMPS


def Write_AbinitCode(code, ind):
    if code == 3:
        return Write_GULP(ind)
    if code == 4:
        return Write_LAMMPS(ind)
    raise NotImplementedError(f"abinitioCode {code} is not ported yet")
