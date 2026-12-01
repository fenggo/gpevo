"""Python equivalent of Read_LAMMPS.m (LAMMPS, code 4)."""
from __future__ import annotations

import os
import shutil


def _grep(token, filename):
    if not os.path.exists(filename):
        return False
    with open(filename, errors="replace") as fp:
        return any(token in line for line in fp)


def _press_from_input():
    """Port of Read_LAMMPS.m:34-58: the target pressure of ``iso`` fix."""
    if not os.path.exists("lammps.in"):
        return 0.0
    with open("lammps.in", errors="replace") as fp:
        for line in fp:
            text = line.strip()
            if not text or text[0] in ("#", "!", "%"):
                continue
            if "iso" not in text:
                continue
            parts = text.split()
            if len(parts) < 6:
                continue
            if parts[3] == "box/relax":          # MATLAB tmp3{4}, tmp3{6}
                return float(parts[5])
            if parts[3] == "npt" and len(parts) >= 11:   # MATLAB tmp3{11}
                return float(parts[10])
    return 0.0


def _energy_volume():
    """Port of Read_LAMMPS.m:60-83: values printed right after labels."""
    if not os.path.exists("lammps.out"):
        return None, None
    with open("lammps.out", errors="replace") as fp:
        lines = fp.readlines()
    energy = vol = None
    for i, line in enumerate(lines[:-1]):
        low = line.lower()
        nxt = lines[i + 1].split()
        if not nxt:
            continue
        try:
            value = float(nxt[0])
        except ValueError:
            continue
        if "energy" in low:
            energy = value
        elif "volume" in low:
            vol = value
    return energy, vol


def Read_LAMMPS(flag):
    if flag == -1:
        return 1 if _grep("Minimization stats", "lammps.out") else 0

    if flag == 0:
        good = (_grep("energy", "lammps.out")
                and _grep("volume", "lammps.out")
                and _grep("iso", "lammps.in"))
        if not good:
            for src, dst in (("lammps.in", "lammps.in.error"),
                             ("lammps.out", "lammps.out.error"),
                             ("coo", "coo.error")):
                if os.path.exists(src):
                    try:
                        shutil.copyfile(src, dst)
                    except OSError:
                        pass
        return 1 if good else 0

    if flag == 1:
        press = _press_from_input()
        energy, vol = _energy_volume()
        if energy is None or vol is None:
            return 100000.0
        # ReaxFF templates use ``units real``: energy in kcal/mol, press in
        # atm, vol in Ang^3, while Enthalpies[] is in eV like GULP's output.
        # 1 kcal/mol = 0.0433641 eV; 1 atm*Ang^3 = 6.3242e-7 eV.
        return energy * 0.043364115 + vol * press * 6.324209e-7

    raise NotImplementedError(f"Read_LAMMPS flag {flag} is not ported")
