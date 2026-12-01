"""Python equivalent of Read_LAMMPS_Structure.m (LAMMPS, code 4)."""
from __future__ import annotations

import numpy as np


def Read_LAMMPS_Structure():
    coords = None
    with open("out.xyz", errors="replace") as fp:
        lines = fp.readlines()
    i = 0
    while i < len(lines):
        try:
            n_atoms = int(lines[i].strip())
        except (ValueError, AttributeError):
            i += 1
            continue
        i += 2                      # atom count + comment line
        frame = []
        for _ in range(n_atoms):
            if i >= len(lines):
                break
            parts = lines[i].split()
            i += 1
            if len(parts) >= 4:
                frame.append([float(parts[1]), float(parts[2]),
                              float(parts[3])])
        if frame:
            coords = np.asarray(frame, dtype=float)   # last frame wins

    if coords is None:
        raise ValueError("no frames found in out.xyz")

    cell = None
    with open("lammps.out", errors="replace") as fp:
        lines = fp.readlines()
    for i, line in enumerate(lines):
        if "Lattice parameters" in line:
            rows = []
            for raw in lines[i + 1:i + 4]:
                parts = raw.split()
                if len(parts) >= 3:
                    rows.append([float(x) for x in parts[:3]])
            if len(rows) == 3:
                cell = np.asarray(rows, dtype=float)
            break
    if cell is None:
        raise ValueError("no Lattice parameters block in lammps.out")

    coor = coords @ np.linalg.inv(cell)
    return coor, cell
