"""In-process MACE geometry relaxation (abinitioCode 5).

A code-5 step runs the MACE potential inside the gpevo process (there is no
external scheduler command).  The relaxed geometry and energy are written in
the same on-disk form GULP uses -- ``optimized.structure`` (GULP ``dump``
format) and ``output`` -- so the existing ``Read_GULP`` /
``Read_GULP_Structure`` path consumes the result unchanged.

The MACE package is imported lazily: it is optional, and a run that never
selects code 5 must not need torch/mace installed.
"""
from __future__ import annotations

import gc
import os
import shutil
import warnings
from contextlib import contextmanager

import numpy as np

from gpevo.log_utils import console_print
from gpevo.matrix import latConverter
from gpevo.runtime import G
from gpevo.FunctionFolder.sys.Write_POSCAR import _symbol

# Optimizer names accepted by INPUT `maceOptimizer` (default bfgs).
_OPTIMIZERS = ("bfgs", "lbfgs", "fire")

# Defaults of the abinitioCode-5 knobs in INPUT.txt.  `calcdata --c mace`
# shares them, except for its own --step (default 1000) as max_step.
_MACE_DEFAULTS = {"optimizer": "bfgs", "eps": 0.05, "max_step": 500,
                  "max_move": 0.1, "pressure": 0.0}


def mace_relax_options(ORG=None):
    """The code-5 relaxation knobs, shared by run_mace_relax and calcdata.

    ORG carries the INPUT.txt knobs (``maceDevice``/``maceOptimizer``/
    ``maceEps``/``maceMaxMove``/``ExternalPressure``); None uses the defaults.
    ``max_step`` is deliberately excluded: calcdata uses --step instead.
    """
    def get(key, default):
        return getattr(ORG, key, default) if ORG is not None else default

    optimizer = str(get("maceOptimizer", _MACE_DEFAULTS["optimizer"]) or "bfgs").lower()
    if optimizer not in _OPTIMIZERS:
        optimizer = "bfgs"
    return {"device": get("maceDevice", None),
            "optimizer": optimizer,
            "eps": float(get("maceEps", _MACE_DEFAULTS["eps"])),
            "max_move": float(get("maceMaxMove", _MACE_DEFAULTS["max_move"])),
            "pressure": float(get("ExternalPressure",
                                  _MACE_DEFAULTS["pressure"]) or 0.0)}


def _atoms(s, atom_type):
    """ASE Atoms of the individual, fractional coordinates in atom-type order."""
    from ase import Atoms

    num_ions = [int(n) for n in np.asarray(s.numIons, dtype=float).reshape(-1)]
    lattice = np.asarray(s.LATTICE, dtype=float).reshape(3, 3)
    coor = np.asarray(s.COORDINATES, dtype=float).reshape(-1, 3)
    symbols = []
    for i, n in enumerate(num_ions):
        z = atom_type[i] if i < len(atom_type) else 1
        symbols.extend([_symbol(int(z))] * n)
    if len(symbols) != len(coor) or not symbols:
        raise ValueError(f"MACE: numIons/COORDINATES mismatch "
                         f"({len(symbols)} symbols, {len(coor)} coordinates)")
    return Atoms(symbols=symbols, cell=lattice, scaled_positions=coor, pbc=True)


def _write_gulp_like(atoms, energy):
    """Write GULP-style ``optimized.structure`` and ``output``.

    ``Read_GULP_Structure`` parses the 6 lattice parameters after ``cell``
    (degrees) and the fractional ``core`` lines; ``Read_GULP._get_stuff_energy``
    reads a numeric fifth token on a ``total lattice energy ... ev`` line.
    """
    lat6 = latConverter(np.asarray(atoms.cell, dtype=float).reshape(3, 3)).reshape(-1)
    lat6[3:6] = np.degrees(lat6[3:6])
    lines = ["dump", "cell",
             " ".join(f"{x:10.6f}" for x in lat6[:6]),
             "fractional"]
    for atom in atoms:
        f = atom.scaled_position
        lines.append(f"{atom.symbol} core {f[0]:.8f} {f[1]:.8f} {f[2]:.8f}")
    with open("optimized.structure", "w") as fp:
        fp.write("\n".join(lines) + "\n")
    with open("output", "w") as fp:
        fp.write(f" Total lattice energy : {energy:.8f} eV\n")


def resolve_mace_model(ORG):
    """Return the CalcFold-local path to the MACE potential.

    The canonical location is ``<home>/Specific/mace_pot.model``, exactly like
    GULP's ``Specific/*.psf``.  It is copied into the CalcFold so the ASE
    calculator only ever sees a local path.  An absolute ``maceModel`` takes
    precedence.
    """
    model_name = getattr(ORG, "maceModel", "mace_pot.model") or "mace_pot.model"
    home = getattr(ORG, "homePath", None) or ""
    source = (model_name if os.path.isabs(model_name)
              else os.path.join(home, "Specific", model_name))
    model_path = model_name
    if (not os.path.exists(model_path) and os.path.exists(source)
            and os.path.abspath(source) != os.path.abspath(model_path)):
        shutil.copyfile(source, model_path)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"MACE potential not found: {source}")
    return model_path


# MACECalculator.__init__ does torch.load(map_location=device) + model.to(device),
# so every construction puts a full GPU-resident copy of the model on the device.
# The EA loop is a single long-lived process (EA_310.py), so keying a cache by
# the model/device pair loads the potential exactly once per run.
_CALCULATOR_CACHE = {}


def _mace_calculator(model_path, device):
    """Return the process-wide MACE calculator for (model_path, device).

    Isolated so tests can stub it.  ``core.mace_opt`` goes through here too.
    """
    key = (os.path.abspath(model_path), str(device))
    calc = _CALCULATOR_CACHE.get(key)
    if calc is None:
        from mace.calculators import MACECalculator

        calc = MACECalculator(model_paths=model_path, device=device)
        _CALCULATOR_CACHE[key] = calc
    return calc


def _release_memory(device=None):
    """Collect ASE optimizer cycles and release cached CUDA blocks.

    An ASE Dynamics keeps a bound method in ``self.observers`` (a reference
    cycle with its atoms), and the CUDA caching allocator never returns freed
    activation blocks to the driver.  Without this, a long run shows a
    monotonically rising nvidia-smi reading even with a cached calculator.
    ``empty_cache`` is CUDA-only so a CPU run never initialises a CUDA context.
    """
    gc.collect()
    if not str(device).startswith("cuda"):
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_COMPLEX_WARNING = getattr(np, "exceptions", np).ComplexWarning
# A physical MACE energy is a few hundred eV/atom at most; anything beyond
# these bounds means the cell/positions have exploded and BFGS must stop
# before the neighbour list on the pathological cell becomes unusable.
_MAX_ENERGY_PER_ATOM = 1000.0   # eV/atom
_MAX_FORCE = 1.0e6              # eV/A


class _RelaxationDiverged(Exception):
    """MACE relaxation reached a nonphysical state; abort this structure."""


def _check_relaxation(atoms):
    """Inspect the calculator's cached results, never triggering a MACE call."""
    results = getattr(atoms.calc, "results", {})
    energy = float(results.get("energy", float("nan")))
    forces = np.asarray(results.get("forces", []), dtype=float)
    max_force = float(np.max(np.abs(forces))) if forces.size else 0.0
    if (not np.isfinite(energy) or not np.all(np.isfinite(forces))
            or abs(energy) > _MAX_ENERGY_PER_ATOM * len(atoms)
            or max_force > _MAX_FORCE):
        raise _RelaxationDiverged(
            f"energy={energy:.3e} eV, max|F|={max_force:.3e} eV/A")


@contextmanager
def guard_mace_relaxation(opt, atoms):
    """Attach a per-step divergence check and fail on complex cell logm.

    ExpCellFilter.get_forces casts a complex ``logm(deform_grad)`` into a real
    matrix (ase/filters.py:839-841), which produces garbage cell forces once
    the cell is strongly sheared.  Escalating that specific warning to an error
    aborts before the geometry explodes.
    """
    opt.attach(lambda: _check_relaxation(atoms), interval=1)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message="Casting complex values to real discards the imaginary part",
            category=_COMPLEX_WARNING)
        try:
            yield
        except _COMPLEX_WARNING as exc:
            raise _RelaxationDiverged(str(exc)) from exc


def run_mace_relax(ind_no):
    """Relax individual *ind_no* in-process with MACE; write GULP-style output."""
    ORG = G["ORG_STRUC"]
    s = G["POP_STRUC"].POPULATION[ind_no]

    model_path = resolve_mace_model(ORG)
    opts = mace_relax_options(ORG)
    device = opts["device"]
    if not device:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    optimizer = opts["optimizer"]
    raw_optimizer = str(getattr(ORG, "maceOptimizer", "bfgs") or "bfgs").lower()
    if raw_optimizer not in _OPTIMIZERS:
        console_print(f"  Warning: unknown maceOptimizer {raw_optimizer!r}, using bfgs")
    eps = opts["eps"]
    max_step = int(getattr(ORG, "maceMaxStep", _MACE_DEFAULTS["max_step"]))
    max_move = opts["max_move"]
    pressure = opts["pressure"]

    atoms = _atoms(s, list(getattr(ORG, "atomType", [])))
    calc = _mace_calculator(model_path, device)
    calc.reset()                # drop the previous structure's cached results
    atoms.calc = calc

    from ase.filters import ExpCellFilter
    from ase.optimize import BFGS, FIRE, LBFGS
    from ase.units import GPa

    opt_cls = {"bfgs": BFGS, "lbfgs": LBFGS, "fire": FIRE}[optimizer]
    ucf = ExpCellFilter(atoms, scalar_pressure=pressure * GPa)
    # No trajectory: ASE attaches a bound-method observer to the optimizer,
    # which keeps atoms (and the shared calculator) alive in a GC cycle.
    kwargs = {"logfile": "aserelax.log"}
    if opt_cls.__name__ != "FIRE":
        kwargs["maxstep"] = max_move
    opt = opt_cls(ucf, **kwargs)
    energy = None
    try:
        with guard_mace_relaxation(opt, atoms):
            opt.run(fmax=eps, steps=max_step)
        energy = float(atoms.get_potential_energy())
        _write_gulp_like(atoms, energy)
    except _RelaxationDiverged as exc:
        console_print(f"  Warning: MACE relaxation diverged ({exc}); "
                      "discarding structure")
        # Remove stale results from the previous structure: Read_GULP(0) must
        # fail so Reading() marks this individual as an error instead of
        # reusing that geometry.
        for path in ("optimized.structure", "output"):
            try:
                os.remove(path)
            except OSError:
                pass
    finally:
        atoms.calc = None
        calc.reset()
        del opt, ucf, atoms
        _release_memory(device)
    return energy
