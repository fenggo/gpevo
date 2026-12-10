#!/usr/bin/env python3
"""清掉 Seeds/POSCARS_2 里体积异常膨胀的种子结构。

背景
----
bt22/results6 的 ``ORG.latVolume`` 失控（累积 mean(det(LATTICE)) 从 1692
涨到 41836），源头之一是 ``bt22/Seeds/POSCARS_2`` 中 10 个体积 8.7万~46万
A^3 的污染结构（正常种子 <2000 A^3，密度 ~1.8 g/cm^3）。它们把累积均值一步
拉高，导致之后每代由 Random 生成的结构体积逐代暴涨。这 10 个其实是 5 个
结构各重复 2 次。

做法
----
按 ``gpevo/.../pick_Seeds.py:_read_poscar_blocks`` 的同一套规则划分块，然后
**按原始行区间切片删除**，保留块的文本逐字节不变，不重新排版 POSCAR。

默认 dry-run（只报告不写盘）；``--apply`` 才写回，写回前自动备份为
``POSCARS_2.bak``（已存在则加时间戳），原子替换，并重新解析做完整性校验。

用法
----
    python tools/clean_inflated_seeds.py                    # dry-run
    python tools/clean_inflated_seeds.py --apply           # 写回并备份
    python tools/clean_inflated_seeds.py --threshold 5000  # 自定义阈值
    python tools/clean_inflated_seeds.py <其它文件> --apply
"""
from __future__ import annotations

import argparse
import os
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parents[1] / "bt22" / "Seeds" / "POSCARS_2"
DEFAULT_THRESHOLD = 10000.0  # A^3；正常种子 <2000，膨胀种子 >87000


def _floats(line):
    """整行都是数字才返回 float 列表，否则 None（同 pick_Seeds.py）。"""
    tokens = line.split()
    if not tokens:
        return None
    try:
        return [float(t) for t in tokens]
    except ValueError:
        return None


def _ints(line):
    values = _floats(line)
    return None if values is None else [int(round(v)) for v in values]


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def parse_blocks(raw):
    """返回每个块的原始行区间 [start, end)、体积与注释。

    规则与 pick_Seeds._read_poscar_blocks 一致。遇到格式不完整的块直接抛错，
    绝不静默少读一块（否则会误删）。
    """
    stripped = [line.rstrip("\r\n") for line in raw]
    n = len(stripped)
    blocks = []
    i = 0
    while i < n:
        while i < n and not stripped[i].strip():
            i += 1
        if i >= n:
            break
        start = i
        comment = stripped[i]
        i += 1

        scale_tokens = _floats(stripped[i]) if i < n else None
        if scale_tokens is None:
            break
        scale = scale_tokens[0]
        i += 1
        if i + 2 >= n:
            break
        try:
            lattice = [[v * scale for v in _floats(stripped[i + k])[:3]]
                       for k in range(3)]
        except (TypeError, IndexError):
            break
        i += 3

        counts = _ints(stripped[i]) if i < n else None
        if counts is None:                     # 元素符号行 + 计数行
            i += 1
            if i >= n:
                break
            counts = _ints(stripped[i])
        i += 1
        if counts is None:
            break

        if i < n and stripped[i].strip().lower().startswith("s"):
            i += 1                             # Selective dynamics
        if i < n and stripped[i].strip() and stripped[i].strip().lower()[0] in "dck":
            i += 1                             # direct / cartesian / kpoints

        natoms = int(sum(counts))
        got = 0
        while got < natoms and i < n and len(stripped[i].split()) >= 3:
            i += 1
            got += 1
        if got != natoms:
            raise ValueError(f"块 {len(blocks)} 坐标行数不足：期望 {natoms}，实得 {got}"
                             f"（起始行 {start + 1}）")

        blocks.append(dict(start=start, end=i, vol=abs(_det3(lattice)),
                           comment=comment, natoms=natoms))

    # 完整性校验：块必须首尾相接并覆盖全文（仅允许尾部空行）
    for k in range(len(blocks) - 1):
        if blocks[k]["end"] != blocks[k + 1]["start"]:
            raise ValueError(f"块 {k} 与 {k + 1} 之间存在未解析内容，拒绝处理")
    if blocks:
        tail = stripped[blocks[-1]["end"]:]
        if any(line.strip() for line in tail):
            raise ValueError("文件尾部存在未解析内容，拒绝处理")
    return blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", type=Path, default=DEFAULT_FILE,
                    help=f"待清理的 POSCARS 文件（默认 {DEFAULT_FILE}）")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"体积阈值 A^3，超过即判为膨胀（默认 {DEFAULT_THRESHOLD}）")
    ap.add_argument("--apply", action="store_true", help="真正写回（默认仅 dry-run）")
    args = ap.parse_args()

    path = args.file
    if not path.is_file():
        sys.exit(f"找不到文件：{path}")

    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        sys.exit(f"文件不是 UTF-8，拒绝处理：{exc}")
    raw = text.splitlines(keepends=True)
    blocks = parse_blocks(raw)

    volumes = [b["vol"] for b in blocks]
    median = statistics.median(volumes) if volumes else 0.0
    bad = [b for b in blocks if b["vol"] > args.threshold]

    print(f"文件      : {path}")
    print(f"总块数    : {len(blocks)}")
    print(f"体积中位  : {median:.1f} A^3   最大: {max(volumes):.1f} A^3"
          f"   最小: {min(volumes):.1f} A^3")
    print(f"判定阈值  : > {args.threshold:g} A^3（≈ {args.threshold / median:.1f}× 中位数）"
          if median else f"判定阈值  : > {args.threshold:g} A^3")
    print(f"待删除    : {len(bad)} 块；保留 {len(blocks) - len(bad)} 块")
    if bad:
        print("\n删除清单（块序号 / 行区间 / 体积 / 注释）：")
        for k, b in enumerate(blocks):
            if b["vol"] > args.threshold:
                print(f"  #{k:3d}  L{b['start'] + 1:5d}-{b['end']:5d}"
                      f"  {b['vol']:10.0f} A^3  {b['comment'][:56]}")
        unique = {b["comment"].split()[0] for b in bad}
        print(f"\n  按注释 ID 去重后为 {len(unique)} 个结构（其余为重复副本）。")

    if not bad:
        print("\n无需清理。")
        return
    if not args.apply:
        print("\n[dry-run] 未写盘。确认无误后加 --apply 执行。")
        return

    # 备份
    backup = path.with_name(path.name + ".bak")
    if backup.exists():
        backup = path.with_name(path.name + ".bak."
                                + datetime.now().strftime("%Y%m%d_%H%M%S"))
    shutil.copy2(path, backup)

    # 按原始行切片拼接，只保留非膨胀块
    kept = []
    for b in blocks:
        if b["vol"] <= args.threshold:
            kept.extend(raw[b["start"]:b["end"]])
    new_text = "".join(kept)

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(new_text.encode("utf-8"))
    os.replace(tmp, path)

    # 写回后重新解析校验
    raw2 = path.read_bytes().decode("utf-8").splitlines(keepends=True)
    blocks2 = parse_blocks(raw2)
    if len(blocks2) != len(blocks) - len(bad):
        sys.exit(f"校验失败：清理后块数 {len(blocks2)}，期望 {len(blocks) - len(bad)}")
    if any(b["vol"] > args.threshold for b in blocks2):
        sys.exit("校验失败：仍存在超过阈值的块")
    print(f"\n已写回：{path}")
    print(f"备份    : {backup}")
    print(f"校验通过：{len(blocks2)} 块，最大体积 {max(b['vol'] for b in blocks2):.1f} A^3")


if __name__ == "__main__":
    main()
