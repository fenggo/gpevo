"""Bridge from gpevo to the Gaussian-process (GP) routines of ``uspexkit``.

Every uspexkit call goes through the Python API (``uspexkit.gp(...)``) instead
of a shell command.  Two call sites are covered:

* ``run_gp``            — the GP evaluation step that ``1 : gp`` appends after
  the relaxations (used to be a ``uspexkit gp`` line in commandExecutable).
* ``gp_active_learning``— port of the "GPML active learning with EI top-K"
  block of CalcFitness_310.m:114-422, which used to shell out to
  ``uspexkit traj`` / ``uspexkit calc`` / ``uspexkit pred``.  The traj
  conversion is gone: ``WriteIndividualOutput_310`` appends a frame to
  ``Individuals.traj`` for every structure it writes to gatheredPOSCARS.

Both are configured from INPUT.txt: ``1 : gp`` (switch), ``data : <dir>`` and
``den : <density>``.  The 10-D ReaxFF feature is built by irff (single point,
no re-relaxation) by default; ``3 : gpFeatureCode`` switches it to GULP and
``4 : gpFeatureCode`` to LAMMPS.

gp() reads and writes relative paths (``gulp.cif``, ``output``, ``geometry``,
``gp.csv``, ``../<dat>/feature_mlp.csv``), so it must run with the CalcFold
directory as the working directory.  It also returns the very numbers it
appends to gp.csv, which is what gpevo now consumes instead of the file.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import pickle
import random
import shutil

import numpy as np

from gpevo.log_utils import console_only, console_print, tee_print
from gpevo.runtime import RESIDUAL_CUT

# Active-learning defaults of CalcFitness_310.m:124-129, used when the ORG has
# no INPUT.txt value (older pickles).
_EI_DEFAULTS = {"u": 0.04, "k": 1, "mode": "ei"}

# uspexkit reports the 95% confidence HALF-width 1.96*std in the
# ``uncertainty`` / ``uncertainty_eng`` fields (core.py:342,374).  EI's closed
# form needs the posterior standard deviation sigma, so the Python layer keeps
# both: ``s.uq`` stays 1.96*sigma for OUTPUT.txt / error bars / the ``u`` gate,
# ``s.sigma_gp`` is what the acquisition actually consumes.
UNCERT_SCALE = 1.96

_PKL_NAMES = ("gpr_density.pkl", "gpr_energy.pkl")

# Files uspexkit.gp() reads from ../<data> (see core.py:196-198).
_DB_FILES = ("feature_mlp.csv", "feature.csv", "structures.traj")

# Minimum number of labelled rows before uspexkit can train: both gp() and
# pred() index the training array as data[:, 1:], which raises on a single row.
_MIN_DB_ROWS = 2


def gp_data_paths(ORG):
    """``(home, resFolder, data_dir)`` used by the GP training database.

    ``uspexkit.calc`` resolves the database as ``<parent of cwd>/<dat>`` and is
    called with ``cwd=resFolder``, while ``gp()`` uses ``../<dat>`` relative to
    a CalcFold -- both land on ``<home>/<dat>``.
    """
    home = getattr(ORG, "homePath", None) or os.getcwd()
    res_folder = getattr(ORG, "resFolder", None) or ""
    data_dir = os.path.join(home, str(_opt(ORG, "gpData", "data") or "data"))
    return home, res_folder, data_dir


def csv_rows(path):
    """Number of data rows of a uspexkit csv (first line is the header)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            lines = [line for line in fp if line.strip()]
    except OSError:
        return 0
    return max(0, len(lines) - 1)


def _db_rows(data_dir):
    """Labelled rows of the training database, 0 when it is unusable."""
    if not data_dir or not os.path.isdir(data_dir):
        return 0
    for name in _DB_FILES:
        if not os.path.isfile(os.path.join(data_dir, name)):
            return 0
    rows = min(csv_rows(os.path.join(data_dir, "feature_mlp.csv")),
               csv_rows(os.path.join(data_dir, "feature.csv")))
    return max(0, rows)


def gp_db_ready(ORG):
    """True when uspexkit.gp() has something to train on."""
    _, _, data_dir = gp_data_paths(ORG)
    return _db_rows(data_dir) >= _MIN_DB_ROWS


# (generation, data_dir) already reported to the user.  Module level, so a
# resumed run starts clean and nothing lands in the ORG pickle.
_WARNED_NO_DB = set()


def gp_db_unavailable(ORG, generation=None):
    """Explain once per generation why the GP step produces nothing.

    Before the first generation has been labelled there is nothing for
    ``gp()`` to fit, and without this guard every structure would print its own
    failure line.
    """
    _, _, data_dir = gp_data_paths(ORG)
    key = (int(generation or 0), data_dir)
    if key in _WARNED_NO_DB:
        return
    _WARNED_NO_DB.add(key)
    console_print(f"  GP step skipped: {data_dir} holds fewer than "
                  f"{_MIN_DB_ROWS} labelled rows.")
    console_print("                   the training set is seeded at the end of "
                  "the generation.")


def _invalidate_pkl(home, res_folder, data_dir):
    """Drop cached models so the next prediction retrains on the grown set.

    ``gp()`` fits from the CalcFold it runs in, ``pred()`` from the database
    directory, so the pickles end up in several places; leaving any of them
    behind means the next call silently reuses the old model.
    """
    directories = [data_dir, res_folder]
    directories += sorted(glob.glob(os.path.join(str(home), "CalcFold*")))
    removed = []
    for directory in directories:
        if not directory or not os.path.isdir(directory):
            continue
        for name in _PKL_NAMES:
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                try:
                    os.remove(path)
                    removed.append(path)
                except OSError:
                    pass
    return removed


def _prune_stale_id_dirs(res_folder, ids):
    """Delete leftover ``<resFolder>/<id>`` directories with no result.

    ``uspexkit.calc`` skips every id whose directory already exists, so a
    failed reference calculation would blacklist that structure forever.
    """
    pruned = []
    for number in ids:
        directory = os.path.join(res_folder, str(int(number)))
        if not os.path.isdir(directory):
            continue
        if os.path.isfile(os.path.join(directory, "POSCAR.{}".format(int(number)))):
            continue                        # a completed run: keep its data
        try:
            shutil.rmtree(directory)
            pruned.append(directory)
        except OSError:
            pass
    return pruned


def _pick_by_fitness(entries, fitness, nboot):
    """The best *nboot* ``(index, number)`` entries, fitness ascending."""
    order = sorted(entries, key=lambda entry: fitness[entry[0]])
    return order[:max(0, int(nboot))]

def _uspexkit_func(name):
    """Return the ``uspexkit.<name>`` callable from the vendored ``gpevo.uspexkit``.

    Resolve from ``core`` first.  ``gpevo/uspexkit/gp.py`` is a submodule whose
    name collides with ``core.gp()``: importing it (the gpytorch branch, or
    unpickling a cached GPyTorchRegressor) sets ``pkg.gp`` to the *module*,
    shadowing the PEP-562 ``__getattr__`` in ``__init__.py``.  A second
    uspexkit.gp() call then fails with "'module' object is not callable".
    """
    try:
        from gpevo.uspexkit import core as _core
    except Exception as exc:
        console_print(f"  Warning: gpevo.uspexkit is not importable ({exc})")
        return None
    func = getattr(_core, name, None)
    if func is None:
        # Names __init__.py maps to other modules (denevo, smd).
        from gpevo import uspexkit as _pkg
        func = getattr(_pkg, name, None)
    if func is None:
        console_print(f"  Warning: gpevo.uspexkit.{name} is not available")
    return func


def _finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _call(name, cwd=None, **kwargs):
    """Call ``uspexkit.<name>(**kwargs)``, optionally from *cwd*.

    Returns ``(ok, result)``: *result* is whatever the uspexkit function
    returned (gp() returns its metrics dict).  uspexkit prints its own
    diagnostics with ``print``; ``console_only`` keeps them on the terminal,
    exactly as they were when it ran as a subprocess.
    """
    func = _uspexkit_func(name)
    if func is None:
        return False, None
    previous = os.getcwd()
    try:
        if cwd:
            os.chdir(cwd)
        with console_only():
            result = func(**kwargs)
    except Exception as exc:
        console_print(f"  Warning: uspexkit.{name} failed: {exc}")
        return False, None
    finally:
        try:
            os.chdir(previous)
        except OSError:
            pass
    return True, result


def _opt(ORG, name, default):
    """INPUT option value, or *default* when it was never set."""
    value = getattr(ORG, name, None)
    return default if value is None else value


def _ncpu(ORG):
    """Core count for the GP step: ``24 : ncpu`` else ``% numProcessors``."""
    value = getattr(ORG, "gpNcpu", 0)
    if value:
        return int(value)
    procs = getattr(ORG, "numProcessors", None)
    if isinstance(procs, (list, tuple)) and procs:
        try:
            return int(procs[-1])
        except (TypeError, ValueError):
            pass
    return 8


def _gp_backend(ORG):
    """GP training backend of INPUT.txt (``gpbackend``); gpytorch by default."""
    return str(_opt(ORG, "gpBackend", "gpytorch")).lower()


def _backend_ready(backend):
    """Fail fast when gpytorch is selected but not installed.

    ``_call`` swallows exceptions raised inside uspexkit, so a missing backend
    has to be caught *before* it -- otherwise a gpytorch run (now the default)
    would silently produce sklearn results under the gpytorch setting.
    """
    if backend != "gpytorch":
        return True
    import importlib.util
    if importlib.util.find_spec("gpytorch") is not None:
        return True
    console_print("  ERROR: GP backend gpytorch (explicit or default) but gpytorch is not installed;")
    console_print("         install it with `pip install gpytorch` (or `pip install gpevo[gpytorch]`).")
    console_print("         GP step skipped; NOT falling back to sklearn silently.")
    return False


# optTypes whose fitness is a GP prediction (energy / density) may choose the
# feature vector; optType 13 ranks on the column-weighted 10-D distance and
# must stay on f=1, so the INPUT `f` / `feature` selector is ignored there.
_GP_FEATURE_OPT_TYPES = (1, 11, 12)


def gp_feature(ORG):
    """Effective feature-vector type for the GP step (INPUT `f` / `feature`).

    f=1 is the 10-D descriptor, f=2 the nmol-averaged 10-D descriptor, any
    other value the 7-D descriptor.  Only optType 1/11/12 with `1 : gp`
    honour it; every other optType keeps f=1 (the historical default).
    """
    if not gp_enabled(ORG):
        return 1
    if int(getattr(ORG, "optType", 1) or 1) not in _GP_FEATURE_OPT_TYPES:
        return 1
    return int(_opt(ORG, "gpFeature", 1) or 1)


def gp_feature_code(ORG):
    """Feature engine code used by the GP step for the 10-D ReaxFF feature.

    5 = irff (default), 3 = GULP, 4 = LAMMPS.  INPUT ``gpFeatureCode`` picks
    the backend; all paths are single-point calculations on the relaxed
    geometry, with no further geometry optimisation.
    """
    token = getattr(ORG, "gpFeatureCode", 5)
    if isinstance(token, str):
        token = {"irff": 5, "gulp": 3, "lammps": 4}.get(
            token.strip().lower(), token)
    try:
        value = int(token)
    except (TypeError, ValueError):
        value = 5
    return value if value in (3, 4, 5) else 5


def run_gp(ORG, cwd=None, id_=None):
    """Run ``uspexkit.gp(...)``; returns its metrics dict (None on failure)."""
    backend = _gp_backend(ORG)
    if not _backend_ready(backend):
        return None
    kwargs = {
        "n": _ncpu(ORG),
        "code": gp_feature_code(ORG),
        "dat": str(getattr(ORG, "gpData", "data") or "data"),
        "den": float(getattr(ORG, "gpDen", 0.0) or 0.0),
        "f": gp_feature(ORG),
        "optype": int(getattr(ORG, "optType", 11) or 11),
        "backend": backend,
        "training_iter": int(_opt(ORG, "gpTrainingIter", 200)),
        "learning_rate": float(_opt(ORG, "gpLr", 0.1)),
        "log_dir": getattr(ORG, "resFolder", None) or None,
        "irffLibfile": getattr(ORG, "irffLibfile", None),
        "irffNN": getattr(ORG, "irffNN", None),
    }
    if id_ is not None:
        kwargs["id_"] = int(id_)
    ok, result = _call("gp", cwd=cwd, **kwargs)
    return result if ok and isinstance(result, dict) else None


def apply_gp_metrics(s, result):
    """Store what ``uspexkit.gp()`` returned on one structure.

    This replaces the old round-trip through CalcFold1/gp.csv: the residual,
    density and uncertainty are now taken straight from the return value.
    """
    if not isinstance(result, dict):
        return False
    # ``residual`` is the Hilbert-space distance to the training set; it is
    # stored under its own name as well as under ``distance``, which is the
    # field CalcFitness_310.m:47 looks up for optType 13.
    s.residual = _finite(result.get("residual"))
    s.distance = _finite(result.get("residual"))
    s.density_gp = _finite(result.get("density_gp"))
    s.uq = _finite(result.get("uncertainty"))
    s.sigma_gp = _to_sigma(result.get("uncertainty"))
    # Energy prediction and its uncertainty, for the OUTPUT.txt table.
    s.energy_gp = _finite(result.get("energy_pred"))
    s.uq_eng = _finite(result.get("uncertainty_eng"))
    s.sigma_eng = _to_sigma(result.get("uncertainty_eng"))
    s.gp = dict(result)
    feature = result.get("feature")
    if isinstance(feature, (list, tuple)) and len(feature) == _FEATURE_LEN:
        s.gp_feature = [float(value) for value in feature]
        _cache_feature(getattr(s, "Number", None), s.gp_feature)
    return True


# The 10-D query feature gp() computed for each structure of the current
# generation, keyed by its global id.  The GP step and gp_active_learning run
# in the same process (SubmitJobs_310 dispatches jobs sequentially), so pred()
# can reuse them instead of re-running ReaxFF.  Pruned to one generation by
# gp_active_learning.
_FEATURE_LEN = 10
_FEATURE_CACHE = {}


def _features_reusable(ORG):
    """INPUT switch ``cache : 0`` falls back to recomputing every feature."""
    return int(_opt(ORG, "gpCache", 1) or 0) != 0


def _cache_feature(number, feature):
    """Remember gp()'s feature for *number* (None or NaN entries ignored)."""
    try:
        key = int(number)
    except (TypeError, ValueError):
        return
    if key <= 0 or not all(math.isfinite(value) for value in feature):
        return
    _FEATURE_CACHE[key] = list(feature)


def _prune_feature_cache(numbers):
    """Drop everything that is not part of the current generation."""
    keep = set(numbers)
    for key in [k for k in _FEATURE_CACHE if k not in keep]:
        del _FEATURE_CACHE[key]


def _persisted_feature(s):
    """Validated ``gp_feature`` stored on a structure, or None.

    ``apply_gp_metrics`` writes the 10-D feature onto every structure during
    the GP step, and the structure is pickled into ``Current_POP.pkl``.  Unlike
    ``_FEATURE_CACHE`` this survives restarts and generation boundaries, so a
    restarted run can still hand pred() the feature instead of re-running the
    ReaxFF optimisation and four GULP energy decompositions.  A malformed or
    non-finite vector is rejected so pred() recomputes it from scratch.
    """
    feature = getattr(s, "gp_feature", None)
    if not isinstance(feature, (list, tuple)) or len(feature) != _FEATURE_LEN:
        return None
    try:
        values = [float(value) for value in feature]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    return values


def _sync_gp_dict(s, result=None, residual=None):
    """Reconcile ``s.gp`` with the structure's current GP scalars.

    OUTPUT.txt, gp_plot and Individuals.traj read ``s.gp`` first, while the
    callers update the flat fields themselves.  A kept-best structure
    inherits its parent's dict verbatim, so refreshing only the flat fields
    leaves those readers showing the parent's old (pre-DFT, high-uncertainty)
    numbers next to the refreshed residual.

    With ``result=None`` the inherited flat fields are read instead, so a
    copied dict can be reconciled even when no fresh prediction is available.
    """
    gp = getattr(s, "gp", None)
    if not isinstance(gp, dict):
        return
    if result is None:
        result = {
            "density_gp": getattr(s, "density_gp", None),
            "uncertainty": getattr(s, "uq", None),
            "energy_pred": getattr(s, "energy_gp", None),
            "uncertainty_eng": getattr(s, "uq_eng", None),
        }
    for key in ("density_gp", "uncertainty", "energy_pred", "uncertainty_eng"):
        value = _finite(result.get(key))
        if math.isfinite(value):
            gp[key] = value
    res = _finite(residual) if residual is not None else _finite(
        getattr(s, "residual", None))
    if math.isfinite(res):
        gp["residual"] = res


def refresh_kept_best_gp_metrics(s, ORG):
    """Re-predict a kept-best structure's GP scalars with the *current* model.

    A structure carried into the next generation skips its GP step (its
    ``Step`` is already past ``abinitioCode``), so its ``density_gp``/``energy_gp``
    would otherwise stay at the *old* model's prediction while the surrogate
    was retrained at the end of the last generation.  That stale fitness then
    drives ranking / tournament / the next elitist choice.  Since the 10-D
    ``gp_feature`` is geometry-only and already on the structure, refreshing is
    just a StandardScaler transform + two GP posterior evaluations -- no GULP,
    ReaxFF or DFT.

    Writes the same scalars as ``apply_pred_metrics`` so every consumer
    (CalcFitness, EI, OUTPUT.txt) stays consistent.  Returns True on success,
    False when gp is off, the feature is missing, or no cached model exists.
    Never raises -- an elitist refresh must not abort the generation.
    """
    if not gp_enabled(ORG):
        return False
    # A copied kept-best inherits both the flat fields (refreshed at the end
    # of the last generation) and its parent's s.gp dict (still the pre-DFT
    # prediction).  Reconcile them first so OUTPUT.txt / gp_plot never mix the
    # two, even when predict_from_feature has no cached model to refresh with.
    _sync_gp_dict(s)
    feature = _persisted_feature(s)
    if feature is None:
        return False
    try:
        from gpevo.uspexkit.core import predict_from_feature
        home, _, data_dir = gp_data_paths(ORG)
        params = parse_gp_params(ORG)
        result = predict_from_feature(feature, data_dir,
                                      backend=params["backend"], home=home)
        if not isinstance(result, dict):
            return False
        s.density_gp = _finite(result.get("density_gp"))
        s.energy_gp = _finite(result.get("energy_pred"))
        s.uq = _finite(result.get("uncertainty"))
        s.uq_eng = _finite(result.get("uncertainty_eng"))
        s.sigma_gp = _to_sigma(result.get("uncertainty"))
        s.sigma_eng = _to_sigma(result.get("uncertainty_eng"))
        s.gp_pred = dict(result)
        _sync_gp_dict(s, result)
        return True
    except Exception as exc:
        console_print(f"  Kept-best GP refresh skipped: {exc}")
        return False


# Columns appended after SYMMETRY in the OUTPUT.txt table when `1 : gp` is
# set: the GP-predicted enthalpy with its uncertainty (UC), then the
# GP-predicted density with its uncertainty.  The widths (12/10/12/10) match
# the value columns of WriteGenerationOutput_310._gp_columns.
GP_OUTPUT_HEADER = (f"{'Enthalpy(GP)':<12s}{'UC':>10s}"
                    f"{'Density(GP)':>12s}{'UC':>10s}"
                    f"{'Residual':>10s}")


def apply_pred_metrics(s, entry):
    """Store what ``uspexkit.pred()`` returned for one structure.

    ``pred()`` returns its predictions, so the re-prediction after a DFT
    update goes straight onto the individual -- no round-trip through
    density_predict.log.
    """
    if not isinstance(entry, dict):
        return False
    # pred() returns 'residual' just like gp() does; store it so optType 13
    # stays usable after the training set has been enlarged.
    residual = _finite(entry.get("residual"))
    if not math.isnan(residual):
        s.residual = residual
        s.distance = residual
    s.density_gp = _finite(entry.get("density_gp"))
    s.uq = _finite(entry.get("uncertainty"))
    s.sigma_gp = _to_sigma(entry.get("uncertainty"))
    s.energy_gp = _finite(entry.get("energy_pred"))
    s.uq_eng = _finite(entry.get("uncertainty_eng"))
    s.sigma_eng = _to_sigma(entry.get("uncertainty_eng"))
    s.gp_pred = dict(entry)
    _sync_gp_dict(s, entry, residual=residual)
    return True


# Row layout shared by ``_metrics_row`` and ``_read_gp_csv`` (the gp.csv
# columns written by uspexkit.gp(), with the leading id stripped):
#   0 nearest, 1 residual, 2 density_min, 3 density_gp,
#   4 sigma (posterior std), 5 energy_min, 6 energy_pred, 7 sigma_energy
# Both readers convert the 1.96*std columns of gp.csv / gp() into sigma.
_DEN_GP, _UNCERT = 3, 4
_ENG_GP, _UNCERT_ENG = 6, 7
_ROW_LEN = 8


# ─── optType 12: one convention for fitness, pred write-back and EI ───
# The GP energy is a DFT total energy (feature.csv `etot`, ~ -28081 eV for
# ct22), not the force-field enthalpy (~ -1132 eV), so the historical 0.1
# coefficient is meaningless once `1 : gp` is on.  optType 12 therefore
# works on the *relative* energy E - eref, scaled by a configurable weight
# (INPUT `w12`, default 0.6), so the energy and density terms have comparable
# weight.  All three consumers call the helpers below; do not duplicate the
# formula in CalcFitness_310 / the EI selector / the pred write-back.
_OPT12_EREF_CACHE = {}


def opt12_factor(ORG, s):
    """numMols normalisation of optType 12 (CalcFitness_310.py:371).

    Deliberately different from ``_mol_factor`` (optType 1): optType 12
    multiplies the mol ratio by ``sum(ORG.numMols)`` again.  With the
    default ``numMols=[1]`` in unit tests the two happen to coincide.
    """
    try:
        total = sum(ORG.numMols)
        return (sum(map(int, s.numMols)) / max(1, total)) * total
    except Exception:
        return 1.0


def opt12_energy_weight(ORG, params=None):
    """Weight of the relative energy term (INPUT `w12`, default 0.6)."""
    raw = params.get("w12") if params else None
    if raw is None:
        raw = getattr(ORG, "gpW12", None)
    try:
        weight = float(raw)
    except (TypeError, ValueError):
        weight = 0.6
    return weight if weight > 0 else 0.6


def opt12_energy_reference(ORG, params=None):
    """Energy baseline (INPUT `eref12`), or the median etot of feature.csv.

    ``None`` means the database is unavailable; callers then fall back to
    the original absolute-energy formula so a CLI/restarted run keeps working
    instead of producing NaNs.  Cached by file mtime because active learning
    appends labelled rows between generations.
    """
    raw = params.get("eref12") if params else None
    if raw is None:
        raw = getattr(ORG, "gpERef12", None)
    if raw is not None:
        try:
            return float(raw)
        except (TypeError, ValueError):
            pass
    _, _, data_dir = gp_data_paths(ORG)
    path = os.path.join(data_dir, "feature.csv")
    try:
        key = (os.path.abspath(path), os.stat(path).st_mtime_ns)
        if key in _OPT12_EREF_CACHE:
            return _OPT12_EREF_CACHE[key]
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            reader = csv.reader(fp)
            header = next(reader, None)
            if header is None:
                return None
            names = [t.strip() for t in header]
            col = names.index("etot")
            values = []
            for row in reader:
                cell = row[col].strip() if col < len(row) else ""
                try:
                    values.append(float(cell))
                except ValueError:
                    continue
        if not values:
            return None
        ref = float(np.median(values))
        _OPT12_EREF_CACHE[key] = ref
        return ref
    except (OSError, ValueError, KeyError):
        return None


def opt12_fitness(ORG, s, energy, density, eref=None, weight=None):
    """``weight*(energy-eref)/factor - density`` for GP-enabled optType 12.

    ``eref=None`` keeps the historical absolute-energy formula, for runs
    whose training database cannot be read.
    """
    factor = max(1e-12, opt12_factor(ORG, s))
    if weight is None:
        weight = opt12_energy_weight(ORG)
    if eref is None:
        return 0.1 * energy / factor - density
    return weight * (energy - eref) / factor - density


def opt12_ei_components(row, factor, eref=None, weight=None, opt_sign=1.0):
    """(mu, sigma) of the optType 12 acquisition, in maximisation space.

    mu is the negative of the minimised fitness, sigma propagates the two
    GP uncertainties assuming independent predictions.  A row without a
    finite energy prediction (or without a baseline) degrades to the pure
    density target, so rows without an energy column remain usable.
    """
    density = float(row[_DEN_GP])
    sigma_d = float(row[_UNCERT])
    energy = float(row[_ENG_GP])
    if eref is None or not math.isfinite(energy):
        return opt_sign * density, sigma_d
    if weight is None:
        weight = 0.6
    denom = max(1e-12, factor)
    mu = opt_sign * (density - weight * (energy - eref) / denom)
    sigma_e = float(row[_UNCERT_ENG])
    if math.isfinite(sigma_e):
        sigma = math.sqrt(sigma_d ** 2 + (weight * sigma_e / denom) ** 2)
    else:
        sigma = sigma_d
    return mu, sigma


def _to_sigma(uncertainty):
    """Convert uspexkit's 1.96*std half-width into a posterior std."""
    uq = _finite(uncertainty)
    return uq / UNCERT_SCALE if math.isfinite(uq) else float("nan")


def _metrics_row(s):
    """Row layout of ``_read_gp_csv``, columns 4/7 are posterior sigma."""
    sigma = _finite(getattr(s, "sigma_gp", None))
    if not math.isfinite(sigma):
        sigma = _to_sigma(getattr(s, "uq", None))
    sigma_eng = _finite(getattr(s, "sigma_eng", None))
    if not math.isfinite(sigma_eng):
        sigma_eng = _to_sigma(getattr(s, "uq_eng", None))
    return [float("nan"), _finite(getattr(s, "distance", None)), float("nan"),
            _finite(getattr(s, "density_gp", None)),
            sigma, float("nan"),
            _finite(getattr(s, "energy_gp", None)),
            sigma_eng]


def metrics_table(POP, valid, numbers, gp_file):
    """``{Number: row}`` from the values gp() returned; gp.csv as fallback.

    The file is only consulted when no structure carries the returned values
    (e.g. a run resumed after the switch, or carried out by the CLI).
    """
    table = {}
    for index, number in zip(valid, numbers):
        row = _metrics_row(POP.POPULATION[index])
        if (math.isfinite(row[1]) or math.isfinite(row[_DEN_GP])
                or math.isfinite(row[_ENG_GP])):
            table[number] = row
    if not table:
        table = _read_gp_csv(gp_file)
    return table


def parse_gp_params(ORG):
    """Active-learning parameters from the GP options of INPUT.txt.

    Port of CalcFitness_310.m:123-177.  Options: ``1 : gp``, ``24 : ncpu``,
    ``data : <dir>``, ``den : <density>``, ``u``, ``k``, ``mode``, ``nboot``,
    ``cache`` and ``explore``.
    """
    return {
        "ncpu": _ncpu(ORG),
        "dat": str(_opt(ORG, "gpData", "data")),
        "den": float(_opt(ORG, "gpDen", 0.0)),
        # INPUT `denk : K`: a crystal must clear the density gate on its
        # *lower* confidence bound mu - K*sigma, not on the raw GP mean.
        # K=1 rejects a wide posterior on a low-density crystal that only
        # looks good because the GP is unsure; K=0 reproduces the old
        # mean-only gate.  Applied before EI ranking, see _select_by_ei.
        "denk": float(_opt(ORG, "gpDenK", 1.0)),
        "f": gp_feature(ORG),
        # ``u`` is a floor on the REPORTED 1.96*std uncertainty (gp.csv
        # columns 5/8), not on the posterior std the EI formula uses.
        "u": float(_opt(ORG, "gpU", _EI_DEFAULTS["u"])),
        "k": int(_opt(ORG, "gpK", _EI_DEFAULTS["k"])),
        "mode": str(_opt(ORG, "gpMode", _EI_DEFAULTS["mode"])),
        # The sigma*phi(Z) term of EI.  On (the default) it explores, which is
        # what makes the acquisition an *expected improvement* at all; off it
        # ranks purely by the improvement term, so a wide posterior on a bad
        # crystal can no longer buy it a label.
        "explore": int(_opt(ORG, "gpExplore", 1) or 0) != 0,
        # Structures labelled to seed an empty database; two is the minimum:
        # uspexkit indexes the training array as data[:, 1:], which raises on
        # a single row.
        "nboot": int(_opt(ORG, "gpNboot", 2)),
        # GP training backend (INPUT.txt gpbackend / gpiter / gplr).  Passed to
        # both gp() and pred() so one generation never mixes two backends.
        "backend": _gp_backend(ORG),
        "training_iter": int(_opt(ORG, "gpTrainingIter", 200)),
        "learning_rate": float(_opt(ORG, "gpLr", 0.1)),
        # optType 1 minimises the enthalpy, so the acquisition runs on the GP
        # energy; every other optType keeps the density.
        "optType": int(getattr(ORG, "optType", 11) or 11),
        # 1 for a minimisation run, -1 for `-N : optType` (maximisation).
        "optSign": float(getattr(ORG, "opt_sign", 1) or 1),
        # optType 12: weight and baseline of the relative energy term.
        "w12": opt12_energy_weight(ORG),
        "eref12": opt12_energy_reference(ORG),
    }


def gp_enabled(ORG):
    """True when INPUT.txt enabled the GP with ``1 : gp``."""
    return int(getattr(ORG, "gp", 0) or 0) == 1


def gp_fitness_enabled(ORG, POP):
    """True when this generation ranks on GP predictions.

    INPUT ``gpstart : N`` (default 1) delays GP *ranking*: before generation N
    the search ranks on the force-field (MLP) enthalpy/density and the active
    learning loop (EI -> DFT -> retrain) stays dormant.  GP predictions are
    still computed for every structure from generation 1 on -- this gate only
    controls whether they drive fitness, not whether the GP step runs.

    INPUT ``gptrigger : adaptive`` (default ``always``) further restricts the
    enabled generations to an event-driven schedule -- see
    :func:`_adaptive_gp_gate`.  With ``always`` this is the original monotone
    ``gen >= gpstart`` behaviour.
    """
    if not gp_enabled(ORG):
        return False
    start = int(getattr(ORG, "gpStartGen", 1) or 1)
    generation = int(getattr(POP, "generation", 0) or 0)
    if generation < start:
        return False
    if str(_opt(ORG, "gpTrigger", "always")).strip().lower() != "adaptive":
        return True
    return _adaptive_gp_gate(ORG, generation)


def _adaptive_gp_gate(ORG, generation):
    """Plateau-driven alternative to using the GP every generation.

    ``gptrigger : adaptive`` turns the active-learning loop into an event:
    the GP is used on the first generation at/after ``gpstart`` (bootstrap),
    whenever the best observed objective has not improved for ``gpplateau``
    consecutive generations, and at most ``gpmaxgap`` generations apart as a
    safety net (0 disables the net).  Between those generations the search
    ranks on the force-field values and no DFT labels are spent, which lets
    the EA explore with the cheap surrogate instead of repeatedly labelling
    the same high-uncertainty corner of the density landscape.

    The decision is cached by generation (this gate is called both from
    CalcFitness and from the active-learning wrapper), and the small state
    dict lives on ORG, which gpevo saves every generation -- so a restart
    resumes the same schedule.
    """
    state = getattr(ORG, "gpTriggerState", None)
    if not isinstance(state, dict):
        state = {}
        ORG.gpTriggerState = state
    if state.get("gen") == generation:
        return bool(state.get("enabled", True))

    plateau = max(1, int(_opt(ORG, "gpPlateau", 3) or 3))
    maxgap = max(0, int(_opt(ORG, "gpMaxGap", 10) or 10))
    _, _, data_dir = gp_data_paths(ORG)
    # optType 1 minimises etot; every other optType is a density target here.
    opt_type = int(getattr(ORG, "optType", 11) or 11)
    sign = -1.0 if opt_type == 1 else 1.0
    column = "etot" if opt_type == 1 else "density"
    best_now = _best_observed(data_dir, column, sign)

    last_on = int(state.get("last_on", 0) or 0)
    best_seen = state.get("best")
    stall = int(state.get("stall", 0) or 0)
    if best_now is not None:
        if best_seen is None:
            best_seen = best_now
        else:
            # Normalised so that a larger score is always an improvement,
            # whichever way the underlying objective is optimised.
            cur, prev = sign * float(best_now), sign * float(best_seen)
            stall = 0 if cur > prev + 1e-9 else stall + 1
            best_seen = (max(float(best_seen), best_now) if sign > 0
                         else min(float(best_seen), best_now))

    gap = generation - last_on if last_on else 0
    bootstrap = last_on == 0
    plateau_hit = stall >= plateau
    gap_hit = maxgap > 0 and gap >= maxgap
    enabled = bootstrap or plateau_hit or gap_hit
    # Report the counter that decided this generation, before a trigger
    # resets it for the next one.
    stall_at_decision = stall
    if enabled:
        last_on, stall = generation, 0
    state.update(gen=generation, enabled=enabled, last_on=last_on,
                 best=best_seen, stall=stall)

    if bootstrap:
        reason = "bootstrap"
    elif plateau_hit:
        reason = f"plateau {stall_at_decision}/{plateau}"
    elif gap_hit:
        reason = f"max gap {gap}/{maxgap}"
    else:
        reason = (f"waiting (stall {stall_at_decision}/{plateau}, "
                  f"gap {gap}/{maxgap})")
    console_print(f"  GP adaptive trigger gen {generation}: "
                  f"{'ON' if enabled else 'OFF'} - {reason}; "
                  f"best observed {column} = "
                  f"{'n/a' if best_now is None else f'{best_now:.4f}'}")
    return enabled


def sync_ffield_json(ORG):
    """Keep ``<home>/Specific/ffield.json`` in sync with the GP data copy.

    Called once on a fresh GP-enabled run, before any CalcFold is created.
    The GP database (``<home>/<gpData>/ffield.json``) holds the force field the
    features were computed with; ``Specific/ffield.json`` is the one the search
    actually uses.  If they differ semantically (JSON content, ignoring key
    order and whitespace) the Specific copy is backed up to ``ffield.json.bak``
    and replaced with the data copy.  The new Specific copy is then converted
    to both ``Specific/reaxff_nn.lib`` (GULP, via ``uspexkit.lib()``) and
    ``Specific/ffield`` (LAMMPS ReaxFF potential, via ``uspexkit.ffield()``)
    so every consumer uses the same force field, including future LAMMPS runs.
    The two conversions are attempted independently: a failure is logged to
    the terminal only and never aborts the run, nor blocks the other file.
    Returns one of ``"disabled"``, ``"no-data"``, ``"no-specific"``,
    ``"equal"``, ``"synced"``, ``"synced-lib-error"``,
    ``"synced-ffield-error"``, ``"synced-lib-ffield-error"``, ``"error"``.
    """
    if not gp_enabled(ORG):
        return "disabled"
    home, _, data_dir = gp_data_paths(ORG)
    specific_dir = os.path.join(home, str(
        getattr(ORG, "specificFolder", "Specific") or "Specific"))
    src = os.path.join(data_dir, "ffield.json")
    dst = os.path.join(specific_dir, "ffield.json")

    if not os.path.isfile(src):
        console_print(f"  GP ffield sync: data copy {src} not found; skipped")
        return "no-data"
    if not os.path.isfile(dst):
        console_print(f"  GP ffield sync: Specific copy {dst} not found; skipped")
        return "no-specific"

    try:
        with open(src, "r", encoding="utf-8", errors="replace") as fh:
            src_obj = json.load(fh)
        with open(dst, "r", encoding="utf-8", errors="replace") as fh:
            dst_obj = json.load(fh)
    except (OSError, ValueError) as exc:
        console_print(f"  GP ffield sync: could not parse ffield.json ({exc}); skipped")
        return "error"

    if src_obj == dst_obj:
        return "equal"

    try:
        shutil.copy2(dst, dst + ".bak")       # backup first, overwrite is irreversible
        shutil.copy2(src, dst)
    except OSError as exc:
        console_print(f"  GP ffield sync: could not replace Specific copy ({exc})")
        return "error"
    console_print(f"  GP ffield sync: Specific/ffield.json differed from "
                  f"{os.path.basename(data_dir)}/ffield.json; backed up old copy "
                  f"to ffield.json.bak and copied the data version")

    # Keep the derived force-field files in step with the force field just
    # installed: GULP's reaxff_nn.lib and LAMMPS's ReaxFF ffield (so a future
    # LAMMPS package sees the same parameters).  Both converters are imported
    # lazily (heavy deps) and wrapped: a conversion failure must not abort
    # startup, the JSON copy is already in place.  Try each independently so
    # one broken converter cannot suppress the other file.
    failed = []
    try:
        from gpevo.uspexkit.core import lib as write_reaxff_lib
        write_reaxff_lib(jsonfile=dst,
                         libfile=os.path.join(specific_dir, "reaxff_nn.lib"))
    except Exception as exc:
        console_print(f"  GP ffield sync: could not convert ffield.json to "
                      f"reaxff_nn.lib ({exc}); start-up continues")
        failed.append("lib")
    try:
        from gpevo.uspexkit.core import ffield as write_reaxff_ffield
        write_reaxff_ffield(jsonfile=dst,
                            ffieldfile=os.path.join(specific_dir, "ffield"))
    except Exception as exc:
        console_print(f"  GP ffield sync: could not convert ffield.json to "
                      f"LAMMPS ffield ({exc}); start-up continues")
        failed.append("ffield")
    if failed:
        return "synced-" + "-".join(failed) + "-error"
    return "synced"


def gp_plot_enabled(ORG):
    """True when INPUT.txt enabled the per-generation GP status figure.

    Off by default (``0 : gpplot`` or the option absent): no ``gp_gen<N>.png``
    is written, but ``gp_status_history.csv`` and the terminal GP status
    report still are, so the run keeps its diagnostics.
    """
    return int(getattr(ORG, "gpPlot", 0) or 0) == 1


def is_gp_step(ORG, step):
    """True for the extra GP step appended after the relaxation steps."""
    return gp_enabled(ORG) and int(step) == len(getattr(ORG, "abinitioCode", []) or [])


def _read_gp_csv(path):
    """Read CalcFold1/gp.csv into ``{crystal_id: row}`` (first row wins).

    Columns:
    0 id, 1 nearest index, 2 residual, 3 density_min, 4 density_gp,
    5 uncertainty, 6 energy_min, 7 energy_pred, 8 uncertainty_eng

    The id is stripped, so the stored row starts at the nearest index (see
    ``_ROW_LEN``).  The two uncertainty columns are converted from the stored
    1.96*std to the posterior std.  Short or unreadable cells become NaN: an
    old gp.csv whose two last columns are still empty must not cost the row.
    """
    table = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            reader = csv.reader(fp)
            next(reader, None)
            for row in reader:
                if len(row) < 7:
                    continue
                try:
                    key = int(float(row[0]))
                except (TypeError, ValueError):
                    continue
                values = [_finite(value) for value in row[1:_ROW_LEN + 1]]
                values += [float("nan")] * (_ROW_LEN - len(values))
                # gp.csv stores 1.96*std in the two uncertainty columns
                # (stripped indices 4/7); convert to posterior std.
                for col in (_UNCERT, _UNCERT_ENG):
                    if math.isfinite(values[col]):
                        values[col] /= UNCERT_SCALE
                table.setdefault(key, values)
    except OSError:
        return {}
    return table


def _write_ei_log(ORG, generation, crystals):
    """Append the EI-selected crystal ids to ``<resFolder>/ei.log``.

    The log belongs to the run that produced it, so it sits in that run's
    ``results<N>`` next to ``Individuals`` and the density logs, not in the
    home directory.  A following run opens its own ``results<N+1>`` and
    therefore starts with an empty log instead of inheriting the selections
    of the previous one.
    """
    res = (getattr(ORG, "resFolder", "") or getattr(ORG, "homePath", "")
           or os.getcwd())
    path = os.path.join(res, "ei.log")
    ids = " ".join(str(int(c)) for c in crystals)
    try:
        with open(path, "a", encoding="utf-8") as fp:
            fp.write(f"gen {int(generation)}:{ids}\n")
    except OSError:
        pass


def _mol_factor(ORG, s):
    """The ``numMols`` normalisation CalcFitness_310 applies for optType 1."""
    try:
        factor = sum(map(int, s.numMols)) / max(1, sum(map(int, ORG.numMols)))
    except Exception:
        return 1.0
    return factor if factor > 0 else 1.0


def _expected_improvement(mu, sigma, f_best, explore=True):
    """EI for maximisation: (mu-f_best)*Phi(Z) + sigma*phi(Z).

    With ``explore`` off the second term is dropped.  That term is the only
    part that rewards a crystal for being *unknown*: a structure the GP has
    never seen anything like carries a wide posterior, so sigma*phi(Z) can
    outrank the improvement term even when mu is far worse than the
    incumbent -- which is how low-quality crystals get sent to an expensive
    reference calculation.  What is left is pure exploitation, the expected
    size of the improvement weighted by the probability of improving at all.
    """
    diff = mu - f_best
    if sigma < 1e-10:
        return max(0.0, diff)
    z = diff / sigma
    phi_z = 0.5 * math.erfc(-z / math.sqrt(2.0))
    if not explore:
        return diff * phi_z
    pdf_z = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return diff * phi_z + sigma * pdf_z


def _ei_target(params):
    """``(mu column, sigma column, name)`` of the quantity EI is computed on.

    optType 1 minimises the enthalpy, so the acquisition runs on the GP
    energy prediction and on *its* uncertainty (gp.csv columns 7/8).
    optType 12 optimises the combined fitness (relative energy - density),
    so its target is synthesised per row by ``opt12_ei_components``, not
    read from a single column.  All other optTypes keep the density
    (columns 4/5), as the MATLAB reference does.
    """
    opt_type = int(params.get("optType", 11) or 11)
    if opt_type == 1:
        return _ENG_GP, _UNCERT_ENG, "eng_gp"
    if opt_type == 12:
        return None, None, "opt12"
    return _DEN_GP, _UNCERT, "den_gp"


def _usable(numbers, table, mu_col, sigma_col):
    """True when at least one valid crystal carries both predictions."""
    for number in numbers:
        row = table.get(number)
        if row is None or row[1] > RESIDUAL_CUT:
            continue
        if math.isfinite(row[mu_col]) and math.isfinite(row[sigma_col]):
            return True
    return False


def _best_observed(data_dir, column, sign):
    """Best observed physical value of one ``feature.csv`` column.

    ``sign < 0`` means the objective minimises that column (energy), so the
    best is the minimum; otherwise it is the maximum (density).  Returns the
    raw physical value, not the sign-flipped EI-space one.
    """
    if not data_dir:
        return None
    path = os.path.join(data_dir, "feature.csv")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            reader = csv.reader(fp)
            header = next(reader, None)
            if header is None:
                return None
            names = [t.strip() for t in header]
            try:
                col = names.index(column)
            except ValueError:
                return None
            values = []
            for row in reader:
                cell = row[col].strip() if col < len(row) else ""
                if cell:
                    try:
                        values.append(float(cell))
                    except ValueError:
                        continue
    except OSError:
        return None
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return float(np.min(arr)) if sign < 0 else float(np.max(arr))


def _observed_opt12(data_dir, factor, eref, weight, sign=1.0):
    """Best observed optType-12 fitness from ``feature.csv``.

    The labelled rows carry both DFT ``etot`` and ``density``; combine them
    with the same relative-energy formula the fitness uses.  ``factor`` is
    the representative numMols normalisation of the generation (identical
    for every structure in a fixed-composition 310 run).  ``sign`` is
    ``opt_sign``: a negative optType maximises the raw fitness instead.
    """
    if not data_dir or eref is None:
        return None
    if weight is None:
        weight = 0.6
    path = os.path.join(data_dir, "feature.csv")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            reader = csv.reader(fp)
            header = next(reader, None)
            if header is None:
                return None
            names = [t.strip() for t in header]
            ecol, dcol = names.index("etot"), names.index("density")
            best = None
            for row in reader:
                try:
                    energy = float(row[ecol])
                    density = float(row[dcol])
                except (ValueError, IndexError):
                    continue
                value = weight * (energy - eref) / max(1e-12, factor) - density
                if best is None:
                    best = value
                else:
                    best = min(best, value) if sign > 0 else max(best, value)
        return best
    except (OSError, ValueError, KeyError):
        return None


def _observed_incumbent(data_dir, target, sign, factor=None, eref=None, weight=None):
    """Best observed (DFT) value from ``<data_dir>/feature.csv``, in EI space.

    ``feature.csv`` holds the labelled ground truth the GP was trained on:
    ``etot`` (total energy) and ``density`` are the DFT-computed labels
    (uspexkit/core.py appends ``energy`` / ``density_`` there).  The chief
    defect of the previous EI was that ``f_best`` came from the GP's own
    prediction; a wrong incumbent shifts every Z score and biases the pick
    toward exploitation.  The honest incumbent is the observed value.

    Returns the incumbent in the *EI target space* (``sign * value``; for
    optType 12, the negative of the best observed combined fitness), or
    ``None`` when the file is missing, empty or lacks the needed column, in
    which case the caller falls back to the predicted value.
    """
    if target == "opt12":
        best = _observed_opt12(data_dir, factor if factor is not None else 1.0,
                               eref, weight, sign)
        # mu = -opt_sign * raw fitness, so the EI-space incumbent flips back.
        return None if best is None else -sign * best
    column = "etot" if target == "eng_gp" else "density"
    best = _best_observed(data_dir, column, sign)
    return None if best is None else sign * best


def observed_opt12_incumbent(ORG, factor=1.0, eref=None, weight=None):
    """EI-space incumbent for optType 12's combined acquisition."""
    _, _, data_dir = gp_data_paths(ORG)
    sign = float(getattr(ORG, "opt_sign", 1) or 1)
    return _observed_incumbent(data_dir, "opt12", sign, factor, eref, weight)


def observed_density_incumbent(ORG):
    """Raw max observed DFT density for the status report's EI preview.

    ``_ei_preview`` ranks on GP-predicted density, so it must use the same
    incumbent as ``_select_by_ei``; otherwise the report shows an EI top-1 the
    real selection never considered (ct22/results2: 1.8032 vs 1.8991).
    """
    _, _, data_dir = gp_data_paths(ORG)
    return _best_observed(data_dir, "density", 1)


def _select_by_ei(numbers, table, params, data_dir=None, factors=None):
    """EI / uncertainty / random top-K selection of one generation.

    Returns ``(selected, mode_label, reason, target)``: *selected* holds
    ``(number, sigma, mu, ei)`` for every crystal that cleared all gates --
    *mu* being the GP energy for optType 1, the combined relative-energy
    minus density for optType 12, and the GP density otherwise -- and
    *reason* is a printable sentence naming the gate that stopped the
    selection (``None`` on success).
    """
    mu_col, sigma_col, target = _ei_target(params)
    opt12_eref = params.get("eref12")
    opt12_w = params.get("w12")
    # optType 1 on a run that carries no energy prediction at all (an old
    # gp.csv, or a gp() that failed) still has something to learn from.
    if target == "eng_gp" and not _usable(numbers, table, mu_col, sigma_col):
        console_print("  optType 1 but no GP energy prediction this generation: "
                      "the EI selection falls back to the density")
        mu_col, sigma_col, target = _DEN_GP, _UNCERT, "den_gp"
    if target == "opt12" and (opt12_eref is None or not any(
            row is not None and math.isfinite(row[_ENG_GP])
            for row in (table.get(n) for n in numbers))):
        console_print("  optType 12 but no GP energy prediction this generation: "
                      "the EI selection falls back to the density")
        mu_col, sigma_col, target = _DEN_GP, _UNCERT, "den_gp"

    # optType 1 minimises, so the acquisition runs on -energy_gp and f_best
    # is -min(energy_gp); the density is maximised and keeps mu as it is.
    # `-N : optType` inverts both (opt_sign = -1).  optType 12's combined mu
    # already carries the direction (mu = -opt_sign * fitness), so EI must
    # consume it as-is -- multiplying by opt_sign again would flip -12 runs.
    opt_sign = float(params.get("optSign", 1) or 1)
    sign = -opt_sign if target == "eng_gp" else opt_sign
    ei_sign = 1.0 if target == "opt12" else sign

    def _mu_sigma(number, row):
        if target != "opt12":
            return row[mu_col], row[sigma_col]
        return opt12_ei_components(row, (factors or {}).get(number, 1.0),
                                   opt12_eref, opt12_w, opt_sign)

    rep_factor = 1.0
    if target == "opt12" and factors:
        rep_factor = next(iter(factors.values()))
        if len(set(factors.values())) > 1:
            console_print("  optType 12: numMols differs across structures; "
                          "the observed incumbent uses a representative factor")
    observed = _observed_incumbent(data_dir, target, sign, rep_factor,
                                   opt12_eref, opt12_w)
    # Step 0: f_best is the incumbent EI measures improvement against.
    # The observed best in feature.csv wins when present; only a missing or
    # empty database falls back to the GP's own (noisy) prediction.
    # ``best_density`` is always read off the predictions: the `den` gate is a
    # promise about this generation's predicted density, not the past.
    f_best = -float("inf") if observed is None else observed
    best_density = -float("inf")
    best_lcb = -float("inf")            # best conservative density bound
    max_mu_ei = -float("inf")           # best candidate mean, in EI space
    filtered = 0
    kappa = float(params.get("denk", 1.0))
    for number in numbers:
        row = table.get(number)
        if row is None:
            continue
        if row[1] > RESIDUAL_CUT:                     # residual
            filtered += 1
            continue
        if math.isfinite(row[_DEN_GP]):
            best_density = max(best_density, row[_DEN_GP])
        lcb = _density_lcb(row, kappa)
        if math.isfinite(lcb):
            best_lcb = max(best_lcb, lcb)
        mu, sigma = _mu_sigma(number, row)
        if not (math.isfinite(mu) and math.isfinite(sigma)):
            continue
        max_mu_ei = max(max_mu_ei, ei_sign * mu)
        if observed is None:                 # predicted fallback only here
            f_best = max(f_best, ei_sign * mu)
    if filtered > 0:
        console_print(f"  Filtered out {filtered} crystals with residual > "
                      f"{RESIDUAL_CUT:g}")
    if observed is not None:
        # ``sign * observed`` is the physical value again (sign in {-1, 1}):
        # the lowest energy for optType 1, the highest density for optType 11.
        # optType 12 stores the EI-space incumbent directly (mu = -fitness).
        shown = -observed if target == "opt12" else sign * observed
        tee_print(
            f"  EI incumbent: observed {target} = {shown:.4f}"
            f"  (max predicted this generation = {max_mu_ei:.4f},"
            f" gap = {observed - max_mu_ei:+.4f})")
        if math.isfinite(max_mu_ei) and observed > max_mu_ei:
            # The observed incumbent lies outside the range the GP can predict
            # for these candidates, so every (mu - f_best) is negative and EI
            # collapses to its exploration term.  This is the ct22 symptom.
            tee_print("  EI note: incumbent above every candidate mean;"
                      " the improvement term vanishes, EI ~ exploration")

    # `den` is a density, so it gates on the predicted density whatever the
    # acquisition target is; -inf means no crystal carries one at all.
    # The gate is conservative: a crystal only counts towards it when its
    # LOWER confidence bound clears den.  A wide posterior on a low-density
    # crystal (mu above den but mu - kappa*sigma far below) no longer opens
    # the gate or wins an EI label -- that was how a volume-900 structure got
    # selected in the ct22 runs.  kappa=0 reproduces the old mean-only gate.
    den = float(params["den"])
    gate_active = den > 0 and math.isfinite(best_density)
    if den > 0 and not math.isfinite(best_density):
        console_print("  Warning: `den` is set but no crystal carries a density "
                      "prediction; the conservative density gate is skipped")
    if gate_active:
        gate_value = best_lcb if math.isfinite(best_lcb) else best_density
        if gate_value < den:
            return [], "", (f"conservative density gate: best mu-{kappa:g}*sigma="
                            f"{gate_value:.4f} < den={den:.4f}"), target
        tee_print(f"  Conservative density gate: best mu-{kappa:g}*sigma="
                  f"{gate_value:.4f} >= den={den:.4f}")

    explore = bool(params.get("explore", True))
    # Step 1: EI of every valid crystal that clears the conservative gate.
    # Filtering here (before ranking) rather than after top-K means a
    # high-uncertainty, low-density crystal never enters the acquisition at
    # all; previously it could win EI on sigma*phi(Z) and only then be
    # dropped, leaving the generation with too few (or junk) labels.
    ei_list, crystal_list, uncert_list, mu_list = [], [], [], []
    gated = 0
    for number in numbers:
        row = table.get(number)
        if row is None or row[1] > RESIDUAL_CUT:
            continue
        if gate_active and not _clears_density_lcb(row, den, kappa):
            gated += 1
            continue
        mu, sigma = _mu_sigma(number, row)
        if not (math.isfinite(mu) and math.isfinite(sigma)):
            continue
        ei_list.append(_expected_improvement(ei_sign * mu, sigma, f_best,
                                             explore))
        crystal_list.append(number)
        uncert_list.append(sigma)
        mu_list.append(mu)
    if gated:
        tee_print(f"  Conservative density gate excluded {gated} crystal(s) "
                  f"with mu-{kappa:g}*sigma < den={den:.4f}")
    if not ei_list:
        return [], "", f"no crystal with a usable {target} prediction", target

    # Step 2: select top-K
    n_sel = min(int(params["k"]), len(ei_list))
    mode = str(params["mode"])
    ei_label = "EI" if explore else "EI (no exploration)"
    if mode == "uncertainty":
        order = sorted(range(len(ei_list)), key=lambda i: -uncert_list[i])
        mode_label = "uncertainty"
    elif mode == "random":
        order = list(range(len(ei_list)))
        random.shuffle(order)
        mode_label = "random"
    elif mode == "ei":
        order = sorted(range(len(ei_list)), key=lambda i: -ei_list[i])
        mode_label = ei_label
    else:
        console_print(f"  Unknown select_mode \"{mode}\", falling back to EI")
        order = sorted(range(len(ei_list)), key=lambda i: -ei_list[i])
        mode_label = ei_label

    candidates = [(crystal_list[i], uncert_list[i], mu_list[i], ei_list[i])
                  for i in order[:n_sel]]
    # ``u`` is calibrated on the reported 95% half-width, so compare the
    # reconstructed 1.96*sigma against it (EI itself used sigma above).
    above_u = [s for s in candidates
               if s[1] * UNCERT_SCALE > params["u"]]
    if not above_u:
        return [], mode_label, (f"no crystal above the uncertainty threshold "
                                f"({params['u']:.4f}) among the top-{n_sel}"), target
    # `den` gates on the predicted density, taken from the row itself: the
    # candidate holds the acquisition value, which is the energy for optType 1.
    selected = [s for s in above_u if not _below_den(table[s[0]], params["den"])]
    if not selected:
        return [], mode_label, (f"every top-{n_sel} crystal is below the density "
                                f"gate den={params['den']:.4f}"), target
    return selected, mode_label, None, target


def _below_den(row, den):
    """True when the crystal's predicted density is under the ``den`` gate."""
    density = row[_DEN_GP] if row is not None else float("nan")
    return math.isfinite(density) and density < den


def _density_lcb(row, kappa):
    """Conservative lower confidence bound on this crystal's density.

    Uses the raw posterior sigma (the same scale EI consumes), not the 1.96x
    reported half-width.  ``kappa=0`` gives the GP mean, i.e. the original
    mean-only gate; NaN when no density prediction is available.
    """
    if row is None:
        return float("nan")
    mu = row[_DEN_GP]
    if not math.isfinite(mu):
        return float("nan")
    sigma = row[_UNCERT]
    if not math.isfinite(sigma):
        return float(mu)
    return float(mu) - float(kappa) * float(sigma)


def _clears_density_lcb(row, den, kappa):
    """True when a crystal conservatively clears the ``den`` density gate.

    A crystal with no density prediction cannot be certified and is excluded
    while the gate is active, unlike the old ``_below_den`` which let NaN
    through.  ``kappa=0`` reproduces the old mean-only behaviour for crystals
    that do carry a prediction.
    """
    lcb = _density_lcb(row, kappa)
    return math.isfinite(lcb) and lcb >= den


# Leave-one-out costs one O(N^3) solve; above this many labelled rows the
# learning-curve line reports the database size only.
_LOO_MAX_ROWS = 2000


def _loo_rmse(gpr):
    """Exact leave-one-out RMSE of a fitted GPR, from its own Cholesky factor.

    Rasmussen & Williams eq. 5.12: the LOO residual is ``(K^-1 y)_i / (K^-1)_ii``,
    so no refit is needed.  ``alpha_`` is in the normalised target when the
    model was fitted with ``normalize_y=True``, hence the rescale -- the
    centring stays the one of the full training set, which is the model that
    is actually being scored (refitting each fold would re-centre it and
    answer a slightly different question).

    The hyperparameters are the ones fitted on all rows, so this is in-sample
    for them: expect a mild optimism, not a held-out error.
    """
    from scipy.linalg import cho_solve

    n = np.asarray(gpr.alpha_).size
    k_inv = cho_solve((gpr.L_, True), np.eye(n))
    resid = np.ravel(gpr.alpha_) / np.diag(k_inv)
    scale = float(getattr(gpr, "_y_train_std", 1.0) or 1.0)
    return float(np.sqrt(np.mean((resid * scale) ** 2)))


def _cached_models(data_dir):
    """``(gpr_density, gpr_energy)`` uspexkit left in *data_dir*, else None."""
    try:
        from gpevo.uspexkit import core as _core
    except Exception:
        return None
    version = getattr(_core, "_KERNEL_VERSION", None)
    models = []
    for name in ("gpr_density.pkl", "gpr_energy.pkl"):
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "rb") as fp:
                blob = pickle.load(fp)
        except Exception:
            return None
        if not isinstance(blob, dict):
            return None
        if version is not None and blob.get("version") != version:
            return None                  # stale cache: not this model
        model = blob.get("model")
        # The LOO hat matrix (_loo_rmse) needs sklearn's Cholesky factor L_ /
        # alpha_.  A gpytorch cache carries a different version tag anyway;
        # this guard also covers mixed caches so LOO degrades to `n/a` instead
        # of raising inside _loo_rmse.
        if not hasattr(model, "L_"):
            return None
        models.append(model)
    return models if all(models) else None


def _loo_rmses(data_dir):
    """``(density, energy)`` LOO RMSE of the cached models, None when unknown.

    With ``gpbackend : gpytorch`` the cached models have no sklearn Cholesky
    factor, so ``_cached_models`` returns None and the learning curve reports
    ``LOO RMSE: n/a`` -- the hat-matrix identity is sklearn-only.
    """
    try:
        from gpevo.uspexkit.utils import NumpyStandardScaler

        feature = np.loadtxt(os.path.join(data_dir, "feature_mlp.csv"),
                             delimiter=",", skiprows=1)
        labels = np.loadtxt(os.path.join(data_dir, "feature.csv"),
                            delimiter=",", skiprows=1)
        feature = np.atleast_2d(feature)[:, 1:]
        labels = np.atleast_2d(labels)
        rows = min(len(feature), len(labels))
        if rows < 3 or rows > _LOO_MAX_ROWS:
            return None
        models = _cached_models(data_dir)
        if models is None:
            return None
        X = NumpyStandardScaler().fit_transform(feature[:rows])
        return tuple(_loo_rmse(model) for model, _ in
                     zip(models, (labels[:rows, -1], labels[:rows, 1])))
    except Exception:
        return None


def _log_learning_curve(ORG, POP, data_dir, rows_before):
    """One line per generation: is the training set -- and the model -- growing?

    ``rows`` is the only thing the active-learning loop can always report; the
    LOO RMSE says whether the labels bought anything, and is skipped when
    uspexkit left no (or a stale) model behind.
    """
    try:
        rows_after = _db_rows(data_dir)
        generation = int(getattr(POP, "generation", 0))
        line = (f"  GP learning curve (gen {generation}): rows "
                f"{rows_before} -> {rows_after} (+{rows_after - rows_before})")
        rmses = _loo_rmses(data_dir)
        if rmses is None:
            line += f"  LOO RMSE: n/a ({rows_after} labelled rows)"
        else:
            line += (f"  LOO RMSE density={rmses[0]:.4f} g/cm^3"
                     f"  energy={rmses[1]:.4f} eV")
        tee_print(line)
    except Exception:
        pass                            # a log line must never break a run


# Pre-DFT GP means paired with the DFT densities they bought, keyed by the
# global crystal id.  Kept in memory for the whole process (EA_310 loops here);
# a restart starts a fresh accumulator, which is fine for a diagnostic.
_CALIBRATION = {}
_CALIBRATION_DIR = None


def _record_gp_calibration(res_folder, ids, pre_mu):
    """One-line GP-vs-DFT calibration for the crystals just labelled.

    ``density.log`` (written by uspexkit.calc) holds ``id density energy`` of
    the DFT labels; ``pre_mu`` holds the GP mean EI ranked *before* the label
    existed.  Using the pre-label mean keeps this honest: the post-label
    re-prediction in density_predict.log is in-sample and would flatter the GP.
    """
    global _CALIBRATION_DIR
    if _CALIBRATION_DIR != res_folder:
        _CALIBRATION.clear()
        _CALIBRATION_DIR = res_folder
    try:
        with open(os.path.join(res_folder, "density.log"), "r",
                  encoding="utf-8", errors="replace") as fp:
            for line in fp:
                parts = line.split()
                if len(parts) < 2 or parts[0].startswith("#"):
                    continue
                try:
                    cid, density = int(float(parts[0])), float(parts[1])
                except ValueError:
                    continue
                if (cid in ids and cid in pre_mu and cid not in _CALIBRATION
                        and math.isfinite(density) and math.isfinite(pre_mu[cid])):
                    _CALIBRATION[cid] = (pre_mu[cid], density)
    except OSError:
        return
    if len(_CALIBRATION) < 3:
        return
    mu = np.asarray([p[0] for p in _CALIBRATION.values()], dtype=float)
    y = np.asarray([p[1] for p in _CALIBRATION.values()], dtype=float)
    slope, intercept = np.polyfit(mu, y, 1)
    console_print(
        f"  GP calibration (n={len(mu)} labelled): y = {slope:.3f}*mu "
        f"+ {intercept:.3f}; mean(mu-y) = {float(np.mean(mu - y)):+.4f}, "
        f"RMSE = {float(np.sqrt(np.mean((mu - y) ** 2))):.4f} g/cm^3")


def gp_active_learning(ORG, POP, fitness):
    """Label a few structures of this generation, then re-predict them.

    Port of CalcFitness_310.m:114-422 with two things the MATLAB version lacks:

    * **Bootstrap**: when the database is still empty the best structures of
      the generation are labelled straight away, so a run no longer depends on
      a ready-made ``<data>`` directory.
    * **Real retraining**: the pickled models are dropped everywhere
      ``uspexkit`` wrote them (they are keyed by a kernel version stamp and
      nothing else), so the next prediction trains on the enlarged set.

    ``fitness`` comes back unchanged whenever no training row was added; every
    gate that stops the loop says which one it was.

    The work happens in ``_gp_active_learning``; this wrapper only makes sure
    the learning-curve line is printed on every exit path, including the gates
    that return early without labelling anything.
    """
    if not gp_fitness_enabled(ORG, POP):
        return fitness
    _, _res_folder, data_dir = gp_data_paths(ORG)
    rows_before = _db_rows(data_dir)
    try:
        return _gp_active_learning(ORG, POP, fitness)
    finally:
        _log_learning_curve(ORG, POP, data_dir, rows_before)


def _gp_active_learning(ORG, POP, fitness):
    """Body of :func:`gp_active_learning` (see its docstring)."""
    fitness = np.asarray(fitness, dtype=float)
    if not gp_fitness_enabled(ORG, POP):
        return fitness
    valid = [i for i in range(len(POP.POPULATION)) if fitness[i] < 100000]
    if not valid:
        console_print("  No valid structures this generation: GP training set unchanged")
        return fitness

    params = parse_gp_params(ORG)
    home, res_folder, data_dir = gp_data_paths(ORG)
    if not res_folder or not os.path.isdir(res_folder):
        console_print("  Warning: resFolder is missing, GP training set unchanged")
        return fitness

    # Step: the trajectory already exists -- WriteIndividualOutput_310
    # appends a frame to Individuals.traj for every structure that goes into
    # gatheredPOSCARS, so no conversion step is needed here.
    traj_file = os.path.join(res_folder, "Individuals.traj")
    if not os.path.isfile(traj_file):
        console_print("  Warning: Individuals.traj is missing in "
                      f"{res_folder}; this run directory predates the "
                      "per-structure trajectory, GP training set unchanged")
        return fitness

    numbers = [int(getattr(POP.POPULATION[i], "Number", 0)) for i in valid]
    # Structure ids are global, so everything left in the cache belongs to an
    # earlier generation: keep the cache at one generation's worth of features.
    _prune_feature_cache(numbers)
    table = metrics_table(POP, valid, numbers, os.path.join(home, "CalcFold1", "gp.csv"))
    rows_before = _db_rows(data_dir)
    factors = None
    if int(params["optType"]) == 12:
        # optType 12's EI needs the same numMols normalisation as its fitness.
        factors = {number: opt12_factor(ORG, POP.POPULATION[index])
                   for index, number in zip(valid, numbers)}

    if rows_before >= _MIN_DB_ROWS and table:
        selected, mode_label, reason, target = _select_by_ei(
            numbers, table, params, data_dir, factors)
        if reason is not None:
            tee_print(f"  {reason}; GP training set unchanged")
            return fitness
        pred_ids = [n for n in numbers if n in table and table[n][1] <= 10]
    else:
        # Nothing to learn from yet: seed the database instead of waiting for a
        # generation that carries GP predictions.
        if rows_before < _MIN_DB_ROWS:
            console_print(f"  GP training set has only {rows_before} labelled "
                          f"row(s) in {data_dir}: seeding it with the best "
                          f"structures of generation "
                          f"{int(getattr(POP, 'generation', 0))}")
        else:
            console_print("  No GP metrics this generation, seeding the training "
                          "set with its best structures")
        entries = _pick_by_fitness(list(zip(valid, numbers)), fitness, params["nboot"])
        selected = [(number, float("nan"), float("nan"), float("nan"))
                    for _, number in entries]
        pred_ids = [number for _, number in entries]
        mode_label = "fitness (bootstrap)"
        target = "fitness"

    if not selected:
        console_print("  Nothing selected for the reference calculation: "
                      "GP training set unchanged")
        return fitness

    if mode_label.endswith("(bootstrap)"):
        console_print(f"  Bootstrap: the best {len(selected)} structure(s) go to "
                      "the reference calculation")
        for rank, entry in enumerate(selected, start=1):
            number = entry[0]
            index = valid[numbers.index(number)]
            console_print(f"  {rank}: crystal {number}  fitness={fitness[index]:.6f}")
    else:
        # `-N : optType` is stored as optType=N with opt_sign=-1.
        opt_label = ("-" if float(params["optSign"]) < 0 else "") + str(
            int(params["optType"]))
        console_print(f"{mode_label} top-{int(params['k'])} selection on "
                      f"{target} (optType {opt_label}): "
                      f"{len(selected)} crystals above threshold "
                      f"({params['u']:.4f})")
        for rank, (number, sigma, mu, ei) in enumerate(selected, start=1):
            console_print(f"  {rank}: crystal {number}  EI={ei:.6f}  {target}={mu:.4f}"
                          f"  sigma={sigma:.4f} (95%={sigma * UNCERT_SCALE:.4f})")
    _write_ei_log(ORG, POP.generation, [s[0] for s in selected])

    ids_list = [int(s[0]) for s in selected]
    # GP means BEFORE the DFT labels exist: the honest input to the calibration
    # diagnostic below (pred() re-predicts with the enlarged database later).
    pre_mu = {n: table[n][_DEN_GP] for n in ids_list
              if n in table and math.isfinite(table[n][_DEN_GP])}
    stale_dirs = _prune_stale_id_dirs(res_folder, ids_list)
    if stale_dirs:
        console_print("  Removed {} result folder(s) of a previous aborted "
                      "reference run: {}".format(
                          len(stale_dirs),
                          ", ".join(os.path.basename(p) for p in stale_dirs)))

    # calc() chdirs into <parent of cwd>/<dat> without creating it.
    try:
        os.makedirs(data_dir, exist_ok=True)
    except OSError as exc:
        console_print(f"  Warning: cannot create GP data directory {data_dir}: {exc}")
        return fitness

    crystal_ids = " ".join(str(i) for i in ids_list)
    console_print(f"  Running: uspexkit.calc(ids='{crystal_ids}')")
    ok, _unused = _call("calc", cwd=res_folder, t="Individuals.traj", den=params["den"],
                        ids=crystal_ids, step=500, ncpu=int(params["ncpu"]),
                        dat=params["dat"], tolerance=0.01,
                        # Append DFT labels with the same feature engine as the
                        # GP step and pred(), or the database drifts apart.
                        code={3: 'gulp', 4: 'lammps', 5: 'irff'}[
                            gp_feature_code(ORG)],
                        irffLibfile=getattr(ORG, "irffLibfile", None),
                        irffNN=getattr(ORG, "irffNN", None))
    if not ok:
        console_print("  Warning: uspexkit.calc failed: the reference calculation "
                      "needs `siesta` on PATH and <homePath>/Specific/*.psf")
        return fitness

    rows_after = _db_rows(data_dir)
    if rows_after <= rows_before:
        console_print(f"  Warning: uspexkit.calc ran {len(ids_list)} structure(s) but "
                      f"the training set is still {rows_after} row(s) in {data_dir};")
        console_print("           they were either already in the database, or the "
                      "reference calculation produced no row")
        return fitness

    # Step: retrain on the enlarged database -- the pickles have to go from
    # every directory uspexkit may have cached them in.
    _record_gp_calibration(res_folder, set(ids_list), pre_mu)
    dropped = _invalidate_pkl(home, res_folder, data_dir)
    console_print(f"  GP training set: {rows_before} -> {rows_after} rows; "
                  f"dropped {len(dropped)} cached model(s)")

    if not pred_ids:
        console_print(f"  No valid crystals with residual <= {RESIDUAL_CUT:g}, "
                      f"skipping pred")
        return fitness

    # uspexkit.pred appends to results1/density_predict.log and does not
    # rewrite it: that log is the only place that keeps the σ a crystal was
    # predicted with, and `gpevo ei-report` needs the σ of the crystals EI
    # labelled in *earlier* generations.  Crystal ids are unique across
    # generations, so rows never collide (and a repeat would just overwrite).
    # Reuse the features the GP step of this generation already computed: the
    # geometry pred() would re-optimise is the same relaxed one, so this skips
    # one ReaxFF optimisation and four GULP runs per crystal.
    features = {}
    if _features_reusable(ORG):
        # Prefer this generation's in-process GP-step cache, then fall back to
        # the feature persisted on each structure (Current_POP.pkl survives a
        # restart, unlike the module-level cache).  Keyed by the global Number
        # pred() uses.  Either way the ReaxFF re-optimisation is skipped.
        by_number = {number: POP.POPULATION[index]
                     for index, number in zip(valid, numbers)}
        for i in pred_ids:
            if i in _FEATURE_CACHE:
                features[i] = list(_FEATURE_CACHE[i])
            else:
                persisted = _persisted_feature(by_number.get(i))
                if persisted is not None:
                    features[i] = persisted
        if features:
            console_print(f"  pred: reusing cached/persisted feature for "
                          f"{len(features)}/{len(pred_ids)} crystal(s), "
                          f"skipping their ReaxFF re-optimisation")
    if not _backend_ready(params["backend"]):
        return fitness
    console_print(f"  Running: uspexkit.pred(ids='{' '.join(str(i) for i in pred_ids)}')")
    ok, results = _call("pred", cwd=res_folder, t="Individuals.traj", step=100,
                        ncpu=int(params["ncpu"]), den=0.0, f=int(params["f"]),
                        ids=" ".join(str(i) for i in pred_ids), dat=params["dat"],
                        features=features or None,
                        backend=params["backend"],
                        training_iter=int(params["training_iter"]),
                        learning_rate=float(params["learning_rate"]),
                        log_dir=res_folder,
                        # Use the same feature engine as the GP step for the
                        # post-DFT re-prediction.
                        irffLibfile=getattr(ORG, "irffLibfile", None),
                        irffNN=getattr(ORG, "irffNN", None),
                        code={3: 'gulp', 4: 'lammps', 5: 'irff'}[
                            gp_feature_code(ORG)])
    if not ok or not isinstance(results, dict) or not results:
        console_print("  Warning: uspexkit.pred returned no predictions, "
                      "fitness left unchanged")
        return fitness

    # Store the re-predictions on the structures; the fitness below then reads
    # them back from memory.
    for index, number in zip(valid, numbers):
        entry = results.get(number)
        if entry is not None:
            apply_pred_metrics(POP.POPULATION[index], entry)

    opt_type = int(getattr(ORG, "optType", 1) or 1)
    # CalcFitness has already applied opt_sign; the replacement below has to
    # carry it too (it is 1 for a minimisation run, -1 for `-N : optType`).
    opt_sign = float(getattr(ORG, "opt_sign", 1) or 1)

    # optType 12 shares the baseline/weight with CalcFitness and the EI
    # selector; `params` already carries the resolved values.
    opt12_eref = opt12_energy_reference(ORG, params) if opt_type == 12 else None
    opt12_w = opt12_energy_weight(ORG, params) if opt_type == 12 else None

    updated = 0
    skipped = 0
    unchanged = 0
    for index, number in zip(valid, numbers):
        row = table.get(number)
        if row is not None and row[1] > RESIDUAL_CUT:
            skipped += 1
            continue
        if opt_type == 1:
            # Enthalpy target: use the GP-predicted energy, normalised the
            # same way CalcFitness_310 does (enthalpy / factor).  Previously
            # this wrote -density for every optType, which silently turned a
            # minimisation of the enthalpy into a maximisation of the density.
            value = getattr(POP.POPULATION[index], "energy_gp", None)
            if value is None or not math.isfinite(float(value)):
                continue
            factor = _mol_factor(ORG, POP.POPULATION[index])
            fitness[index] = opt_sign * (float(value) / max(1e-12, factor))
        elif opt_type == 11:
            value = getattr(POP.POPULATION[index], "density_gp", None)
            if value is None or not math.isfinite(float(value)):
                continue
            fitness[index] = opt_sign * (-1.0 * float(value))
        elif opt_type == 12:
            # Re-predicted energy/density are both available: recompute the
            # same relative-energy fitness CalcFitness uses.  Keep the old
            # value (never write NaN) when either prediction is missing.
            s = POP.POPULATION[index]
            energy = getattr(s, "energy_gp", None)
            density = getattr(s, "density_gp", None)
            try:
                energy, density = float(energy), float(density)
            except (TypeError, ValueError):
                energy = density = float("nan")
            if not (math.isfinite(energy) and math.isfinite(density)):
                unchanged += 1
                continue
            fitness[index] = opt_sign * opt12_fitness(
                ORG, s, energy, density, opt12_eref, opt12_w)
        else:
            # optType 13 is the GP residual: no single ML value can replace
            # the fitness, so keep what CalcFitness computed.
            continue
        updated += 1
    console_print(f"  Updated fitness for {updated}/{len(valid)} valid crystals "
                  f"(skipped {skipped} with residual > {RESIDUAL_CUT:g}"
                  f", unchanged {unchanged})")
    return fitness
