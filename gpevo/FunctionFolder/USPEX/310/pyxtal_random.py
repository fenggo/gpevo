"""Random molecular-crystal generation with PyXtal (INPUT ``generator : pyxtal``).

This is an alternative to the USPEX ``random_cell_mol`` generator (the default
``generator : uspex`` path in ``symope_310``).  PyXtal builds the complete
molecular crystal -- lattice, Wyckoff positions, molecular orientations -- so
there is no need to reconstruct USPEX's operation arrays; the resulting
molecules are converted directly into gpevo's ``pop.MOLECULES`` format and
validated with the same ``distanceCheck`` / ``newMolCheck`` as the legacy path.

Failure semantics deliberately match ``Random_Init_310``:

* ``(1, None)`` -- PyXtal could not build the structure for this space group
  (``valid == False`` or an exception).  The caller removes this group from
  ``ORG.nsym`` (except sg 1 / P1).
* ``(0, None)`` -- geometry checks failed.  The caller just retries; the group
  is kept.
* ``(0, pop)`` -- success; ``pop`` has exactly the fields the USPEX path writes.

PyXtal is an optional dependency; it is imported lazily inside
``generate_pyxtal_310`` so the default path never pays for it.
"""
from __future__ import annotations

import numpy as np

from gpevo.log_utils import console_print
from gpevo.matrix import Cart2Frac
from gpevo.runtime import G, AttrDict
from gpevo.FunctionFolder.USPEX.src.GetPOP_MOL import GetPOP_MOL
from gpevo.FunctionFolder.USPEX.src.NEW_coord2Zmatrix import NEW_coord2Zmatrix
from gpevo.FunctionFolder.sys.distanceCheck import distanceCheck
from gpevo.FunctionFolder.USPEX.src.newMolCheck import newMolCheck

# pymatgen molecule templates are immutable for the whole run; rebuild only
# when the STDMOL list changes (cheap identity check).
_TEMPLATE_CACHE = {}


def _templates(num_mols):
    """Return (active 0-based indices, pymatgen Molecule list, counts).

    Zero-count molecule types are dropped; ``active`` is used to remap PyXtal's
    0-based ``site.type`` back to gpevo's 1-based molecule type.
    """
    from pymatgen.core import Molecule

    ORG = G["ORG_STRUC"]
    key = id(ORG)
    cached = _TEMPLATE_CACHE.get(key)
    if cached is not None and cached[0] == tuple(int(c) for c in num_mols):
        return cached[1], cached[2], cached[3]

    active = [i for i, c in enumerate(num_mols) if int(c) > 0]
    pmols = []
    for i in active:
        std = ORG.STDMOL[i]
        species = []
        for t in std.types:
            if t > 0 and int(t) <= len(ORG.atomType):
                species.append(int(ORG.atomType[int(t) - 1]))
            else:
                # Unknown element: keep the atom count so NEW_coord2Zmatrix can
                # still index std.format, falling back to the first species.
                species.append(int(ORG.atomType[0]) if ORG.atomType else 1)
                console_print("  Warning: PyXtal: unknown molecule atom type; "
                              "using the first species")
        pmols.append(Molecule(species, np.asarray(std.molecule, dtype=float)))

    result = (tuple(int(c) for c in num_mols), active, pmols,
              [int(num_mols[i]) for i in active])
    _TEMPLATE_CACHE.clear()
    _TEMPLATE_CACHE[key] = result
    return result[1], result[2], result[3]


def _lattice(nsym, lat1):
    """Build a PyXtal Lattice: fixed matrix when constLattice, else target volume."""
    from pyxtal import Group, Lattice

    lat1 = np.asarray(lat1, dtype=float).ravel()
    if lat1.size == 9:
        return Lattice.from_matrix(lat1.reshape(3, 3))
    if lat1.size == 3:
        volume = float(np.mean(lat1))
    elif lat1.size == 1:
        volume = float(lat1[0])
    else:
        raise ValueError(f"PyXtal: unexpected lattice input of size {lat1.size}")
    return Lattice(Group(nsym, dim=3).lattice_type, volume=volume)


def _to_gpevo_molecules(crystal, active, mtype_list):
    """Convert PyXtal mol_sites into gpevo molecules in canonical type order."""
    ORG = G["ORG_STRUC"]
    by_type = {}
    for site in crystal.mol_sites:
        gtype = active[int(site.type)] + 1
        bucket = by_type.setdefault(gtype, [])
        for i in range(int(site.wp.multiplicity)):
            bucket.append(np.asarray(site.get_mol_object(i).cart_coords,
                                     dtype=float))

    molecules = []
    for gtype in mtype_list:
        bucket = by_type.get(int(gtype)) or []
        if not bucket:
            raise ValueError(f"PyXtal produced no molecule of type {gtype}")
        coords = bucket.pop(0)
        mol = AttrDict()
        mol.MOLCOORS = coords
        mol.MOLCENTER = np.mean(coords, axis=0)
        mol.ZMATRIX = NEW_coord2Zmatrix(coords, ORG.STDMOL[int(gtype) - 1].format)
        mol.ID = len(molecules) + 1
        mol.Operation = None          # never read downstream; placeholder
        mol.P = [1, 2, 3]
        mol.PB = [1, 2, 3]
        mol.order = 0
        molecules.append(mol)
    return molecules


def generate_pyxtal_310(nsym, num_mols, lat1, center_min, seed=None):
    """Generate one random molecular crystal with PyXtal.

    Returns ``(err_n, pop)``; see the module docstring for the three cases.
    """
    ORG = G["ORG_STRUC"]
    try:
        from pyxtal.molecular_crystal import molecular_crystal
    except ImportError as exc:
        console_print(f"  Warning: PyXtal is not installed ({exc}); "
                      "falling back is not possible in generator=pyxtal mode")
        return 1, None

    _, mtype_list, _ = GetPOP_MOL(num_mols)
    try:
        active, pmols, counts = _templates(num_mols)
        lattice = _lattice(nsym, lat1)
        crystal = molecular_crystal(3, int(nsym), pmols, counts,
                                    lattice=lattice, seed=seed)
    except Exception as exc:
        console_print(f"  Warning: PyXtal could not build space group {nsym}: {exc}")
        return 1, None
    if not getattr(crystal, "valid", False):
        return 1, None

    lattice = np.asarray(crystal.lattice.matrix, dtype=float)
    try:
        molecules = _to_gpevo_molecules(crystal, active, mtype_list)
    except Exception as exc:
        # The requested composition could not be realised for this group.
        console_print(f"  Warning: PyXtal produced an incomplete cell for "
                      f"space group {nsym}: {exc}")
        return 1, None

    centers = np.asarray([m.MOLCENTER for m in molecules], dtype=float)
    frac = Cart2Frac(centers, lattice)
    if not distanceCheck(frac, lattice, np.asarray(num_mols, dtype=int),
                         center_min - 0.2):
        return 0, None
    if not newMolCheck(molecules, lattice, mtype_list, ORG.minDistMatrice):
        return 0, None

    atom_types, mtype_list, num_ions = GetPOP_MOL(num_mols)
    pop = AttrDict()
    pop.MOLECULES = molecules
    pop.numMols = list(map(int, num_mols))
    pop.MtypeLIST = mtype_list
    pop.typesAList = atom_types
    pop.numIons = num_ions
    pop.LATTICE = lattice
    pop.howCome = "  Random  "
    return 0, pop
