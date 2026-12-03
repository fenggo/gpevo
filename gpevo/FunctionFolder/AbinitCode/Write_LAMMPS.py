"""Python equivalent of Write_LAMMPS.m (LAMMPS, code 4)."""
from __future__ import annotations

import os
import shutil

import numpy as np

from gpevo.runtime import G
from gpevo.matrix import latConverter


def Write_LAMMPS(ind_no):
    ORG = G["ORG_STRUC"]
    s = G["POP_STRUC"].POPULATION[ind_no]
    step = int(s.Step)

    template = f"lammps.in_{step}"
    if not os.path.exists(template):
        res = getattr(ORG, "resFolder", ".") or "."
        try:
            with open(os.path.join(res, "ERROR_param.txt"), "w") as fp:
                fp.write(f"param file is not present for step {step}")
        except OSError:
            pass
        raise FileNotFoundError(template)
    shutil.copyfile(template, "lammps.in")

    num_ions = [int(v) for v in s.numIons]
    # Write_LAMMPS.m runs latConverter twice: 3x3 -> 6 params -> 3x3 lower
    # triangular, the form a LAMMPS data file expects.
    lat = latConverter(latConverter(
        np.asarray(s.LATTICE, dtype=float).reshape(3, 3)))
    coor = np.asarray(s.COORDINATES, dtype=float).reshape(-1, 3)
    pos = coor @ lat

    # Reduce tilt vectors exactly as Write_LAMMPS.m:23-25.
    lat[1, 0] -= round(lat[1, 0] / lat[0, 0]) * lat[0, 0]
    shift = round(lat[2, 1] / lat[1, 1])
    lat[2, :] -= shift * lat[1, :]
    lat[2, 0] -= round(lat[2, 0] / lat[0, 0]) * lat[0, 0]

    coor = pos @ np.linalg.inv(lat)
    coor = coor - np.floor(coor)
    pos = coor @ lat

    lines = ["USPEX", "", f"{sum(num_ions)} atoms",
             f"{len(num_ions)} atom types", ""]
    lines.append(f"0.0 {lat[0, 0] + 1e-5:6.7f} xlo xhi")
    lines.append(f"0.0 {lat[1, 1] + 1e-5:6.7f} ylo yhi")
    lines.append(f"0.0 {lat[2, 2] + 1e-5:6.7f} zlo zhi")
    lines.append(f"{lat[1, 0]:6.7f} {lat[2, 0]:6.7f} "
                 f"{lat[2, 1]:6.7f} xy xz yz")

    # Masses let LAMMPS (and ASE, which the GP feature step uses to read coo)
    # map atom types to elements.  Without them ASE assumes every atom is H,
    # which corrupts the density feature.
    atom_types = [int(z) for z in getattr(ORG, "atomType", [])]
    if len(atom_types) == len(num_ions):
        from ase.data import atomic_masses

        lines += ["", "Masses", ""]
        for atom_type, z in enumerate(atom_types, 1):
            lines.append(f"{atom_type} {atomic_masses[z]:.4f}")
    lines += ["", "Atoms", ""]
    idx = 0
    for atom_type, n in enumerate(num_ions, 1):
        for _ in range(n):
            idx += 1
            x, y, z = pos[idx - 1]
            # ReaxFF uses atom_style charge: id type q x y z.  No partial
            # charges are available at this point, so start from zero.
            lines.append(f"{idx}  {atom_type} 0.0000 "
                         f"{x:8.4f} {y:8.4f} {z:8.4f}")
    lines.append("")
    with open("coo", "w") as fp:
        fp.write("\n".join(lines) + "\n")

    for name in ("out.xyz", "lammps.out"):
        if os.path.exists(name):
            os.remove(name)
