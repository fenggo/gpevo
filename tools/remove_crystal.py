#!/usr/bin/env python
"""从 structures.traj 中剔除指定序号的晶体，其余保留。

序号按 1-based 理解：序号 5 表示第 5 个晶体（0-based 索引 4）。
"""

from ase.io import read, write

INPUT = "structures.traj"
OUTPUT = "structures_no5.traj"
REMOVE_INDEX_1BASED = 5  # 要剔除的晶体序号（从 1 开始数）

# 读取全部帧
frames = read(INPUT, index=":")

idx = REMOVE_INDEX_1BASED - 1  # 转换为 0-based
if not 0 <= idx < len(frames):
    raise IndexError(
        f"序号 {REMOVE_INDEX_1BASED} 超出范围（共 {len(frames)} 个晶体）"
    )

removed = frames.pop(idx)
print(f"共 {len(frames) + 1} 个晶体，已剔除第 {REMOVE_INDEX_1BASED} 个 "
      f"({removed.get_chemical_formula()})，保留 {len(frames)} 个")

# 写出剩余晶体
write(OUTPUT, frames)
print(f"已写入 {OUTPUT}")
