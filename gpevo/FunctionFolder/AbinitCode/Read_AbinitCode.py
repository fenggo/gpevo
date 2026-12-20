"""Python equivalent of Read_AbinitCode.m (codes 1, 3, 4 and 5)."""
from __future__ import annotations

from gpevo.FunctionFolder.AbinitCode.Read_GULP import Read_GULP
from gpevo.FunctionFolder.AbinitCode.Read_LAMMPS import Read_LAMMPS


def Read_AbinitCode(code, flag, ID=None):
    if code == 1:                       # ReaxFF-nn (irff) writes GULP-style output
        return Read_GULP(flag, ID)
    if code == 3:
        return Read_GULP(flag, ID)
    if code == 4:
        return Read_LAMMPS(flag)
    if code == 5:                       # MACE writes GULP-style output
        return Read_GULP(flag, ID)
    raise NotImplementedError(f"abinitioCode {code} is not ported yet")
