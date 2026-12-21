"""In-process ReaxFF-nn relaxation via the irff ASE calculator (abinitioCode 1).

A code-1 step runs the I-ReaxFF ``IRFF`` ASE calculator inside the gpevo
process (there is no external scheduler command), relaxing atoms and cell with
an ``ExpCellFilter`` exactly like the MACE code-5 path.  The relaxed geometry
and energy are written in the same on-disk form GULP uses -- ``optimized.structure``
(GULP ``dump`` format) and ``output`` -- so the existing ``Read_GULP`` /
``Read_GULP_Structure`` path consumes the result unchanged.

The irff package is imported lazily: it is optional, and a run that never
selects code 1 must not need irff installed.
"""
from __future__ import annotations

import os
import shutil

from gpevo.log_utils import console_print
from gpevo.runtime import G

# Reuse the MACE helpers rather than duplicating them (core.mace_opt does the
# same).  This module itself does not import irff at import time.
from gpevo.FunctionFolder.AbinitCode.Write_MACE import (
    _atoms, _write_gulp_like, _OPTIMIZERS)

_DEFAULT_LIBFILE = "ffield.json"
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def _as_bool(value, default=True):
    """Parse an INPUT scalar into a bool (0/1/true/false/yes/no/on/off)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in _TRUE:
        return True
    if token in _FALSE:
        return False
    return default


def resolve_irff_libfile(ORG):
    """Return the CalcFold-local path to the ReaxFF(-nn) potential.

    The canonical location is ``<home>/Specific/<name>``, exactly like GULP's
    ``Specific/*.psf`` and MACE's ``Specific/mace_pot.model``.  It is copied
    into the CalcFold so the ASE calculator only ever sees a local path.  An
    absolute ``irffLibfile`` takes precedence.
    """
    name = getattr(ORG, "irffLibfile", None) or _DEFAULT_LIBFILE
    source = (name if os.path.isabs(name)
              else os.path.join(getattr(ORG, "homePath", "") or "",
                                "Specific", name))
    if (not os.path.exists(name) and os.path.exists(source)
            and os.path.abspath(source) != os.path.abspath(name)):
        shutil.copyfile(source, name)
    if not os.path.exists(name):
        raise FileNotFoundError(f"ReaxFF-nn potential not found: {source}")
    return name


def _irff_calculator(libfile, nn=True):
    """Create the irff ASE calculator; isolated so tests can stub it."""
    from irff.irff import IRFF

    calc = IRFF(libfile=libfile, nn=nn, CalStress=True)
    if nn and not getattr(calc, "nn", True):
        # irff silently falls back to plain ReaxFF when the NN block is
        # incomplete; make that visible instead of changing the physics
        # unnoticed.
        console_print("  Warning: irff ReaxFF-nn block unavailable for this "
                      "potential; using plain ReaxFF")
    return calc


def run_irff_relax(ind_no):
    """Relax individual *ind_no* in-process with irff; write GULP-style output."""
    ORG = G["ORG_STRUC"]
    s = G["POP_STRUC"].POPULATION[ind_no]

    libfile = resolve_irff_libfile(ORG)
    nn = _as_bool(getattr(ORG, "irffNN", 1), True)
    optimizer = str(getattr(ORG, "irffOptimizer", "fire") or "fire").lower()
    if optimizer not in _OPTIMIZERS:
        console_print(f"  Warning: unknown irffOptimizer {optimizer!r}, using fire")
        optimizer = "fire"
    eps = float(getattr(ORG, "irffEps", 0.05))
    max_step = int(getattr(ORG, "irffMaxStep", 500))
    max_move = float(getattr(ORG, "irffMaxMove", 0.06))
    pressure = float(getattr(ORG, "ExternalPressure", 0.0) or 0.0)

    atoms = _atoms(s, list(getattr(ORG, "atomType", [])))
    atoms.calc = _irff_calculator(libfile, nn=nn)

    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS, FIRE, LBFGS
    from ase.units import GPa

    opt_cls = {"bfgs": BFGS, "lbfgs": LBFGS, "fire": FIRE}[optimizer]
    # FrechetCellFilter instead of ExpCellFilter: the latter's log-strain cell
    # forces are badly conditioned with the irff calculator and blow the cell
    # up on the first BFGS step (see core.irff_opt).
    ucf = FrechetCellFilter(atoms, scalar_pressure=pressure * GPa)
    kwargs = {"logfile": "aserelax.log", "trajectory": "calc.traj"}
    if opt_cls.__name__ != "FIRE":
        kwargs["maxstep"] = max_move
        kwargs["alpha"] = 30.0
    opt_cls(ucf, **kwargs).run(fmax=eps, steps=max_step)

    energy = float(atoms.get_potential_energy())
    _write_gulp_like(atoms, energy)
    atoms.calc = None
    return energy
