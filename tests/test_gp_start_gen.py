"""INPUT `gpstart : N` delays GP ranking and the active-learning loop.

Before generation N the search ranks on the force-field (MLP) enthalpy and
density, and no GP prediction / EI labelling / retraining happens.  From N on
the behaviour is the historical `1 : gp` path.  Default N=1 keeps old runs.
"""
from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from gpevo.runtime import G, struct
from gpevo.FunctionFolder.USPEX.src.gp_ml import (
    gp_active_learning, gp_fitness_enabled,
)
from gpevo.FunctionFolder.USPEX.src.createORGDefault import createORGDefault
from gpevo.FunctionFolder.USPEX.src.createORG_AbinitCode import (
    createORG_AbinitCode)

_cf = import_module("gpevo.FunctionFolder.USPEX.310.CalcFitness_310")


def _org_from_input(tmp_path, text):
    (tmp_path / "INPUT.txt").write_text(text)
    G["ORG_STRUC"] = createORGDefault()
    createORG_AbinitCode(str(tmp_path / "INPUT.txt"))
    return G["ORG_STRUC"]


# ── INPUT.txt → ORG ─────────────────────────────────────────────────────

def test_gpstart_defaults_to_1(tmp_path):
    org = _org_from_input(tmp_path, "1 : gp\n")
    assert org.gpStartGen == 1


def test_gpstart_parsed_from_input(tmp_path):
    org = _org_from_input(tmp_path, "1 : gp\n3 : gpstart\n")
    assert org.gpStartGen == 3


def test_gpstart_invalid_falls_back_to_1(tmp_path):
    org = _org_from_input(tmp_path, "1 : gp\nbogus : gpstart\n")
    assert org.gpStartGen == 1


def test_gpstart_below_1_is_clamped(tmp_path):
    org = _org_from_input(tmp_path, "1 : gp\n0 : gpstart\n")
    assert org.gpStartGen == 1


# ── the shared gate ─────────────────────────────────────────────────────

def test_gate_respects_gp_switch_and_generation():
    org = struct(gp=1, gpStartGen=3)
    assert not gp_fitness_enabled(org, struct(generation=1))
    assert not gp_fitness_enabled(org, struct(generation=2))
    assert gp_fitness_enabled(org, struct(generation=3))
    assert gp_fitness_enabled(org, struct(generation=4))
    assert not gp_fitness_enabled(struct(gp=0, gpStartGen=3),
                                  struct(generation=5))
    # Missing attributes behave like the default (gen 1, gpstart 1).
    assert gp_fitness_enabled(struct(gp=1), struct(generation=1))


# ── fitness ranking before N uses MLP values ────────────────────────────

def _org(gp=1, opt_type=1, start=3):
    return struct(optType=opt_type, gp=gp, gpStartGen=start, opt_sign=1,
                  bestFrac=0.7, varcomp=0, weight=1.0, numMols=[1],
                  atomType=[1], antiSeedsMax=0.0, antiSeedsSigma=0.001,
                  antiSeedsActivation=5000, homePath=".", resFolder=".")


def _run(monkeypatch, org, individuals, generation=1):
    monkeypatch.setattr(_cf, "gp_active_learning", lambda ORG, POP, f: f)
    monkeypatch.setitem(G, "ORG_STRUC", org)
    monkeypatch.setitem(G, "POP_STRUC", struct(
        generation=generation, POPULATION=individuals))
    return _cf.CalcFitness_310()


def _individual(enthalpy=-100.0, energy_gp=None, density_gp=None):
    s = struct(Enthalpies=[enthalpy], numIons=[2], numMols=[1],
               LATTICE=np.eye(3).tolist())
    if energy_gp is not None:
        s.energy_gp = energy_gp
    if density_gp is not None:
        s.density_gp = density_gp
    return s


def _geometric_density(*args, **kwargs):
    return 2.0


def test_opt1_keeps_mlp_enthalpy_before_start(monkeypatch):
    s = _individual(enthalpy=-100.0, energy_gp=-280.0)
    assert _run(monkeypatch, _org(opt_type=1), [s], generation=2)[0] == -100.0
    assert _run(monkeypatch, _org(opt_type=1), [s], generation=3)[0] == -280.0


def test_opt11_keeps_mlp_density_before_start(monkeypatch):
    monkeypatch.setattr(_cf, "calc_density", _geometric_density)
    s = _individual(energy_gp=-280.0, density_gp=1.9)
    assert _run(monkeypatch, _org(opt_type=11), [s], generation=2)[0] == -2.0
    assert _run(monkeypatch, _org(opt_type=11), [s], generation=3)[0] == -1.9


def test_opt12_keeps_mlp_values_before_start(monkeypatch):
    monkeypatch.setattr(_cf, "calc_density", _geometric_density)
    s = _individual(enthalpy=-100.0, energy_gp=-280.0, density_gp=1.9)
    before = _run(monkeypatch, _org(opt_type=12), [s], generation=2)[0]
    after = _run(monkeypatch, _org(opt_type=12), [s], generation=3)[0]
    assert before == pytest.approx(0.1 * (-100.0) - 2.0)
    assert after == pytest.approx(0.1 * (-280.0) - 1.9)


# ── active-learning loop dormant before N ───────────────────────────────

def test_active_learning_not_called_before_start(monkeypatch):
    import gpevo.FunctionFolder.USPEX.src.gp_ml as gp_ml

    calls = []
    monkeypatch.setattr(gp_ml, "_gp_active_learning",
                        lambda ORG, POP, f: (calls.append(1), f)[1])
    org = struct(gp=1, gpStartGen=3)
    fitness = np.array([1.0, 2.0])

    out = gp_active_learning(org, struct(generation=2), fitness)
    assert not calls
    assert out is fitness

    gp_active_learning(org, struct(generation=3), fitness)
    assert len(calls) == 1


# ── GP predictions still computed before N (just not used for ranking) ───

def test_code_exec_line_emits_gp_before_start(monkeypatch):
    from gpevo.FunctionFolder.Submission import submitJob
    import gpevo.FunctionFolder.USPEX.src.gp_ml as gp_ml

    monkeypatch.setattr(gp_ml, "is_gp_step", lambda ORG, step: True)
    full_org = createORGDefault()
    full_org.gp = 1
    full_org.gpStartGen = 3
    # gen 2 < gpstart, yet the prediction command must still be emitted.
    monkeypatch.setitem(G, "POP_STRUC", struct(generation=2))
    assert "uspexkit.cli gp" in submitJob._code_exec_line(full_org, 3, 3)

    monkeypatch.setitem(G, "POP_STRUC", struct(generation=3))
    assert "uspexkit.cli gp" in submitJob._code_exec_line(full_org, 3, 3)


def test_submit_nonparallel_still_predicts_before_start(monkeypatch):
    from gpevo.FunctionFolder.Submission import submitJob
    import gpevo.FunctionFolder.USPEX.src.gp_ml as gp_ml

    monkeypatch.setattr(gp_ml, "is_gp_step", lambda ORG, step: True)
    monkeypatch.setattr(gp_ml, "gp_db_ready", lambda ORG: True)
    calls = []
    monkeypatch.setattr(gp_ml, "run_gp",
                        lambda ORG, cwd=None, id_=None: (
                            calls.append(("gp", id_)) or {"density_gp": 1.8}))
    monkeypatch.setattr(gp_ml, "apply_gp_metrics",
                        lambda s, result: calls.append(("apply", result)))
    org = _org()
    org.commandExecutable = [""]
    monkeypatch.setitem(G, "ORG_STRUC", org)
    monkeypatch.setitem(G, "POP_STRUC", struct(
        generation=2, bodyCount=1, POPULATION=[struct(Folder=1, Step=1)]))
    external = []
    monkeypatch.setattr(submitJob.subprocess, "run",
                        lambda *a, **k: external.append(1))

    assert submitJob._submit_nonparallel(0, 1, 3, "Random") == 100
    assert ("gp", 2) in calls
    assert any(c[0] == "apply" for c in calls)
    assert not external
