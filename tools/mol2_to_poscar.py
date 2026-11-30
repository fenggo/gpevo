#!/usr/bin/env python3
"""
把带 @<TRIPOS>CRYSIN 的 mol2（CSD 导出的不对称单元）转换为 POSCAR。

pymatgen 不能直接读 mol2，因此：
  1) 手工解析 ATOM 段（笛卡尔坐标）和 CRYSIN 段（晶胞 + 空间群号）
  2) 用 pymatgen 的 Lattice 建晶胞，按空间群对称操作展开不对称单元
  3) 用 pymatgen 的 Poscar 写出

运行：/home/feng/.local/anaconda/bin/python mol2_to_poscar.py
"""
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar
from pymatgen.symmetry.groups import SpaceGroup

SRC = Path("882013.mol2")
DST = Path("POSCAR.882013")

# CRYSIN 只给出空间群编号 14，未给设置符号。
# 已验证 P2_1/c 展开合理，P2_1/n 和 P2_1/a 会产生原子重叠。
SG_SYMBOL = "P 1 21/c 1"


def read_mol2(path):
    atoms, mode = [], None
    for ln in path.read_text().splitlines():
        if ln.startswith("@<TRIPOS>ATOM"):
            mode = "atom"
            continue
        if ln.startswith("@<TRIPOS>"):
            mode = None
            continue
        if mode == "atom" and ln.strip():
            f = ln.split()
            atoms.append((f[5].split(".")[0], list(map(float, f[2:5]))))

    # 最后一行非注释内容是 CRYSIN：a b c alpha beta gamma spacegroup Z
    crys = [ln for ln in path.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")][-1].split()
    a, b, c, alpha, beta, gamma = map(float, crys[:6])
    sg_number = int(crys[6])
    return atoms, (a, b, c, alpha, beta, gamma), sg_number


def main():
    atoms, cell, sg_number = read_mol2(SRC)
    assert sg_number == 14, f"预期空间群 14，实际 {sg_number}，需重新确认设置"
    print(f"[mol2] 不对称单元 {len(atoms)} 原子；晶胞 {cell}；空间群 {sg_number}")

    lattice = Lattice.from_parameters(*cell)
    frac = np.array([xyz for _, xyz in atoms]) @ np.linalg.inv(lattice.matrix)

    species, coords = [], []
    for op in SpaceGroup(SG_SYMBOL).symmetry_ops:
        for el, f in zip([e for e, _ in atoms], frac):
            species.append(el)
            coords.append(np.mod(op.operate(f), 1.0))

    structure = Structure(lattice, species, coords,
                          coords_are_cartesian=False).get_sorted_structure()
    Poscar(structure).write_file(DST)
    print(f"[POSCAR] 已写出 {DST}：{len(structure)} 原子，{structure.composition.formula}")


if __name__ == "__main__":
    main()
