"""Python equivalent of Read_AbinitCode.m (codes 3 and 4)."""
from __future__ import annotations

from gpevo.FunctionFolder.AbinitCode.Read_GULP import Read_GULP
from gpevo.FunctionFolder.AbinitCode.Read_LAMMPS import Read_LAMMPS


def Read_AbinitCode(code, flag, ID=None):
    if code == 3:
        return Read_GULP(flag, ID)
    if code == 4:
        return Read_LAMMPS(flag)
    raise NotImplementedError(f"abinitioCode {code} is not ported yet")
