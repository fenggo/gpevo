"""Append finished and rejected structures to per-run trajectories.

``resFolder/Individuals.traj`` holds one frame per finished structure (see
below).  ``resFolder/rejected.traj`` holds the geometries the EA throws away
-- damaged molecules (readMOL) and fake low-energy structures (GP residual
screen) -- for later force-field training; those frames carry provenance only
and no single-point energy.  When a pre-GULP snapshot is available the frame
stores the geometry *fed to* GULP rather than the (possibly damaged) relaxed
one; ``atoms.info['geometry']`` records which of the two it is.  Both
trajectories use the same atom-type-grouped atom order (INPUT ``atomType``),
so frame *i* of each can be indexed atom by atom.

``gatheredPOSCARS`` (and ``Individuals``) are plain text, so reading a run back
for analysis needs a parser.  ``Individuals.traj`` is the ASE-readable twin of
``gatheredPOSCARS``: one frame per structure, written from memory at the same
moment the POSCAR block is appended (``WriteIndividualOutput_310``), so the two
files can never drift apart.

Frame <-> row correspondence
---------------------------
``uspexkit`` indexes the trajectory by the global structure id
(``images[id - 1]`` in ``calc``/``pred``), and ids are handed out in completion
order (``POP.bodyCount`` in ReadJobs_310) -- exactly the order frames are
appended here, so frame *i* always is the structure whose Individuals ID is
*i + 1*.

The ``Individuals`` table itself lists a generation's structures in
``POP.POPULATION`` order, so the frame sequence equals the file order whenever
structures finish in that order -- always true for ``numParallelCalcs = 1``
(the common single-CalcFold setup) and the order used by ``gatheredPOSCARS``
in any case.

Frame contents
--------------
``atoms.info`` carries the Individuals columns needed to cross-reference a
frame without parsing the text file (Number / generation / Origin / SYMMETRY /
Enthalpy / Density), plus the GP predictions when the structure has them.  The
enthalpy is also attached as a single-point energy, so ``get_potential_energy()``
works directly on a frame.

Like ``gp_plot`` this never raises: a missing ASE or an unwritable file only
warns, the run itself must not depend on the convenience file.
"""
from __future__ import annotations

import math
import os

import numpy as np

from gpevo.log_utils import console_print
from gpevo.runtime import G
from gpevo.FunctionFolder.sys.Write_POSCAR import _symbol

# Keys of the gp()/pred() result dict that are reported per structure; they are
# stored under the same names in atoms.info.
_GP_FIELDS = ("energy_pred", "uncertainty_eng", "density_gp", "uncertainty")


def _num(value):
    """float(value) when it is a finite number, else None."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _gp_info(s):
    """GP prediction fields of a structure, from its dict or its attributes."""
    values = {}
    gp = getattr(s, "gp", None)
    if isinstance(gp, dict):
        values.update({k: _num(gp.get(k)) for k in _GP_FIELDS})
    for key, attr in (("energy_pred", "energy_gp"), ("uncertainty_eng", "uq_eng"),
                      ("density_gp", "density_gp"), ("uncertainty", "uq")):
        if values.get(key) is None:
            values[key] = _num(getattr(s, attr, None))
    return {k: v for k, v in values.items() if v is not None}


def _symbols(atom_type, num_ions):
    """Element symbols, in the same order Write_POSCAR writes them."""
    out = []
    for i, n in enumerate(num_ions):
        count = int(n)
        if count <= 0:
            continue
        symbol = _symbol(atom_type[i]) if i < len(atom_type) else "X"
        out.extend([symbol] * count)
    return out


def _atoms(s, atom_type):
    """ASE Atoms of the relaxed structure (fractional coordinates)."""
    from ase import Atoms

    num_ions = [int(n) for n in np.asarray(s.numIons, dtype=float).reshape(-1)]
    lattice = np.asarray(s.LATTICE, dtype=float).reshape(3, 3)
    coor = np.asarray(s.COORDINATES, dtype=float).reshape(-1, 3)
    symbols = _symbols(atom_type, num_ions)
    if not symbols or len(symbols) != len(coor):
        raise ValueError(f"numIons/COORDINATES mismatch: {len(symbols)} symbols "
                         f"vs {len(coor)} coordinates")
    if not np.all(np.isfinite(lattice)) or not np.all(np.isfinite(coor)):
        raise ValueError("non-finite lattice or coordinates")
    return Atoms(symbols=symbols, cell=lattice, scaled_positions=coor, pbc=True)


def append_individuals_traj(res_folder, s, atom_type, generation=0):
    """Append one structure to ``resFolder/Individuals.traj``.

    Returns True when a frame was written.  Any problem (no ASE, bad geometry,
    unwritable file) is reported on the terminal and swallowed -- the caller is
    in the middle of writing the run's bookkeeping files.
    """
    path = os.path.join(res_folder, "Individuals.traj")
    try:
        atoms = _atoms(s, atom_type)
    except Exception as exc:
        console_print(f"  Warning: Individuals.traj skipped structure "
                      f"{getattr(s, 'Number', '?')}: {exc}")
        return False

    number = getattr(s, "Number", None)
    try:
        number = int(number)
    except (TypeError, ValueError):
        number = None

    info = {"generation": int(generation)}
    if number:
        info["Number"] = number
    for key, attr in (("howCome", "howCome"), ("symg", "symg")):
        value = getattr(s, attr, None)
        if value is not None and str(value).strip() != "":
            info[key] = value
    enthalpy = None
    try:
        enthalpy = _num(np.asarray(s.Enthalpies, dtype=float).reshape(-1)[-1])
    except (AttributeError, IndexError, TypeError, ValueError):
        enthalpy = None
    if enthalpy is not None:
        info["enthalpy"] = enthalpy
    try:
        from gpevo.FunctionFolder.sys.elementMass import calc_density

        volume = float(np.linalg.det(np.asarray(s.LATTICE, dtype=float).reshape(3, 3)))
        density = _num(calc_density(list(s.numIons), atom_type, volume))
    except Exception:
        density = None
    if density is not None:
        info["density"] = density
    info.update(_gp_info(s))
    atoms.info.update(info)

    if enthalpy is not None:
        try:
            from ase.calculators.singlepoint import SinglePointCalculator

            atoms.calc = SinglePointCalculator(atoms, energy=enthalpy)
        except Exception:
            pass                            # info alone is still useful

    try:
        from ase.io.trajectory import TrajectoryWriter

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # mode='a' keeps the frame count in the file header correct across the
        # separate open/close cycles of per-structure appends; ase.io.write with
        # append=True does not (it leaves the count at 0 and the file unreadable).
        writer = TrajectoryWriter(path, mode="a")
        try:
            writer.write(atoms)
        finally:
            writer.close()
    except ImportError:
        console_print("  Warning: ASE is not installed, Individuals.traj not written")
        return False
    except Exception as exc:
        console_print(f"  Warning: cannot append to Individuals.traj: {exc}")
        return False
    return True


# Rejected structures (damaged molecules / fake low-energy) are kept in a
# separate trajectory for later force-field training.  They share _atoms() and
# the never-raise policy with Individuals.traj, but carry only geometry plus
# provenance: the 100000 enthalpy sentinel is deliberately NOT attached as a
# single-point energy (it is a failure marker, not a physical label).
_REJECTED_FLAG = "rejectedTrajSaved"

# Pre-GULP geometry snapshot.  ``Write_GULP_MOL`` builds GULP's ``input`` from
# ``MOLECULES[].MOLCOORS`` (Cartesian, molecule-sequential), not from
# ``s.COORDINATES`` -- the latter is stale for mutated offspring, which only
# rewrite MOLCOORS.  ``Reading`` calls snapshot_pre_gulp() just before it
# overwrites the individual with the relaxed structure; a rejected structure
# then keeps the geometry that actually went into GULP.
_PRE_GULP_MOLCOOR = "MOLCOORS_pre_gulp"
_PRE_GULP_LATTICE = "LATTICE_pre_gulp"


def snapshot_pre_gulp(s):
    """Copy the geometry handed to GULP onto *s* before Reading() overwrites it.

    Called once per relaxation step, before ``Read_GULP_Structure`` results
    replace ``s.COORDINATES``/``s.LATTICE`` and ``readMOL`` rebuilds
    ``s.MOLECULES``.  Never raises: this is only training-data bookkeeping.
    """
    try:
        molecules = list(getattr(s, "MOLECULES", None) or [])
        if not molecules:
            return
        coor = [np.asarray(mol.MOLCOORS, dtype=float).reshape(-1, 3)
                for mol in molecules]
        setattr(s, _PRE_GULP_MOLCOOR, np.concatenate(coor, axis=0).copy())
        setattr(s, _PRE_GULP_LATTICE,
                np.asarray(s.LATTICE, dtype=float).copy())
    except Exception:
        pass


def _atoms_pre_gulp(s, atom_type):
    """ASE Atoms of the snapshot geometry fed to GULP, or None if unusable.

    ``MOLCOORS`` and ``typesAList`` are molecule-sequential (Write_GULP_MOL),
    but ``Individuals.traj`` is written in atom-type-grouped order
    (``_atoms``/``_symbols``, INPUT ``atomType``).  Reorder both here so the
    two trajectories share one atom indexing convention -- otherwise a
    trainer reading frame *i* of each file pairs the wrong atoms.
    """
    mol_coor = getattr(s, _PRE_GULP_MOLCOOR, None)
    lattice = getattr(s, _PRE_GULP_LATTICE, None)
    types = getattr(s, "typesAList", None)
    if mol_coor is None or lattice is None or types is None:
        return None
    from ase import Atoms

    mol_coor = np.asarray(mol_coor, dtype=float).reshape(-1, 3)
    lattice = np.asarray(lattice, dtype=float).reshape(3, 3)
    types = [int(z) for z in np.asarray(types, dtype=float).reshape(-1)]
    if not types or len(types) != len(mol_coor):
        return None
    # Same grouping as readMOL.py:64-72, applied to Cartesian coordinates.
    order = []
    for z in atom_type:
        order.extend(i for i, t in enumerate(types) if t == int(z))
    if len(order) != len(types):        # typesAList value outside atomType
        return None
    symbols = [_symbol(types[i]) for i in order]
    mol_coor = mol_coor[order]
    if not np.all(np.isfinite(lattice)) or not np.all(np.isfinite(mol_coor)):
        return None
    return Atoms(symbols=symbols, positions=mol_coor, cell=lattice, pbc=True)


def append_rejected_traj(s, reason, generation=0):
    """Append one rejected structure to ``resFolder/rejected.traj``.

    Called from both rejection paths -- ``readMOL._check_molecules`` (damaged
    molecule) and ``residual_check.mark_fake_residual`` (fake low-energy) --
    once per structure.  A per-structure flag makes repeat calls no-ops, so a
    structure damaged at several relaxation steps or rejected by both paths is
    stored once; the first reason wins.

    Args:
        s:          population individual being rejected.
        reason:     short provenance string, e.g. ``"molecule_damaged"`` or
                    ``"fake_residual"``.
        generation: generation number, stored in ``atoms.info``.

    Returns True when a frame was written.  Like the other traj helper this
    never raises: a bad geometry or an unwritable file only warns.
    """
    if getattr(s, _REJECTED_FLAG, False):
        return False
    ORG = G.get("ORG_STRUC")
    if ORG is None:
        return False
    res_folder = (getattr(G.get("POP_STRUC"), "resFolder", None)
                  or getattr(ORG, "resFolder", "") or ".")
    # _check_molecules runs inside Reading()'s CalcFoldN chdir, so anchor a
    # relative resFolder to the run home instead of the current directory.
    if not os.path.isabs(res_folder):
        home = getattr(ORG, "homePath", None)
        if home:
            res_folder = os.path.join(home, res_folder)
    atom_type = list(getattr(ORG, "atomType", []))
    generation = int(generation or getattr(G.get("POP_STRUC"), "generation", 0) or 0)
    path = os.path.join(res_folder, "rejected.traj")
    geometry = "post_gulp"
    try:
        atoms = _atoms_pre_gulp(s, atom_type)
        if atoms is not None:
            geometry = "pre_gulp"
        else:
            atoms = _atoms(s, atom_type)
    except Exception as exc:
        console_print(f"  Warning: rejected.traj skipped structure "
                      f"{getattr(s, 'Number', '?')}: {exc}")
        return False

    info = {"reason": str(reason), "generation": generation,
            "geometry": geometry}
    number = getattr(s, "Number", None)
    try:
        number = int(number)
    except (TypeError, ValueError):
        number = None
    if number:
        info["Number"] = number
    marker = getattr(s, "moleculeCheck", None)
    if marker is not None and str(marker).strip():
        info["moleculeCheck"] = str(marker).strip()
    for attr in ("residual", "distance"):
        value = _num(getattr(s, attr, None))
        if value is not None:
            info[attr] = value
    atoms.info.update(info)
    # No SinglePointCalculator: Enthalpies[-1] is 100000 on a rejected
    # structure, a failure sentinel that must not become a training label.

    try:
        from ase.io.trajectory import TrajectoryWriter

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        writer = TrajectoryWriter(path, mode="a")
        try:
            writer.write(atoms)
        finally:
            writer.close()
    except ImportError:
        console_print("  Warning: ASE is not installed, rejected.traj not written")
        return False
    except Exception as exc:
        console_print(f"  Warning: cannot append to rejected.traj: {exc}")
        return False
    setattr(s, _REJECTED_FLAG, True)
    return True
