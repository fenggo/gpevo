"""PyXtal random generator: dispatch, failure semantics, conversion and smoke.

Stubbed tests cover the branch in ``Random_Init_310`` and the conversion
helpers; one real smoke test needs PyXtal installed (optional dependency).
"""
from __future__ import annotations

import importlib
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from gpevo.runtime import G, AttrDict, struct


CH4_COORDS = np.array([
    [0.0, 0.0, 0.0],
    [0.63, 0.63, 0.63],
    [-0.63, -0.63, 0.63],
    [-0.63, 0.63, -0.63],
    [0.63, -0.63, -0.63],
]) * 1.1
CH4_FORMAT = np.array([
    [0, 0, 0],
    [1, 1, 1],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
])


def _stdmol():
    return struct(molecule=CH4_COORDS.copy(), types=[1, 2, 2, 2, 2],
                  format=CH4_FORMAT.copy(), radi=1.2)


def _pyx():
    # `310` starts with a digit, so a normal `import ...310...` is a syntax error.
    return importlib.import_module("gpevo.FunctionFolder.USPEX.310.pyxtal_random")


def _ri():
    return importlib.import_module("gpevo.FunctionFolder.USPEX.310.Random_Init_310")


@pytest.fixture
def org_pyxtal(monkeypatch):
    """ORG with only P1 (sg 1) and sg 2 active, PyXtal generator selected."""
    ORG = struct(
        randomGenerator="pyxtal",
        nsym=[0, 1, 1] + [0] * 228,   # P1 (sg 1) and sg 2 active
        atomType=[6, 1],
        numMols=[2],
        STDMOL=[_stdmol()],
        latVolume=500.0,
        constLattice=0,
        lattice=np.eye(3) * 8.0,
        splitInto=[],
        CenterminDistMatrice=np.array([[4.0]]),
        minDistMatrice=np.array([[1.5, 1.5], [1.5, 1.5]]),
        fixRndSeed=0,
    )
    monkeypatch.setitem(G, "ORG_STRUC", ORG)
    return ORG


def _fake_pop():
    return AttrDict(MOLECULES=[AttrDict(MOLCOORS=np.eye(3))], numMols=[2],
                    MtypeLIST=[1, 1], typesAList=[6, 1], numIons=[1, 1],
                    LATTICE=np.eye(3), howCome="  Random  ")


def test_generator_default_is_uspex():
    from gpevo.FunctionFolder.USPEX.src.createORGDefault import createORGDefault
    assert createORGDefault().randomGenerator == "uspex"


def test_generator_parsed_from_input(tmp_path):
    from gpevo.FunctionFolder.USPEX.src.createORG_AbinitCode import (
        createORG_AbinitCode)
    from gpevo.FunctionFolder.USPEX.src.createORGDefault import createORGDefault
    from gpevo.FunctionFolder.USPEX.src.createORG_Symmetry import (
        createORG_Symmetry)

    (tmp_path / "INPUT.txt").write_text("generator : pyxtal\n")
    G["ORG_STRUC"] = createORGDefault()
    createORG_Symmetry(str(tmp_path / "INPUT.txt"))
    assert G["ORG_STRUC"].randomGenerator == "pyxtal"

    (tmp_path / "INPUT.txt").write_text("uspex : generator\n")
    G["ORG_STRUC"] = createORGDefault()
    createORG_Symmetry(str(tmp_path / "INPUT.txt"))
    assert G["ORG_STRUC"].randomGenerator == "uspex"

    (tmp_path / "INPUT.txt").write_text("generator : bogus\n")
    G["ORG_STRUC"] = createORGDefault()
    createORG_Symmetry(str(tmp_path / "INPUT.txt"))
    assert G["ORG_STRUC"].randomGenerator == "uspex"


def test_generator_absent_defaults_to_uspex_on_restart(tmp_path):
    """Removing `generator : pyxtal` must switch back to uspex on restart.

    A checkpoint saved by a PyXtal run carries randomGenerator="pyxtal";
    with no `generator` line in INPUT.txt the old code kept that stale value,
    so random kept using PyXtal and failed.  Absent now means the default.
    """
    from gpevo.FunctionFolder.USPEX.src.createORGDefault import createORGDefault
    from gpevo.FunctionFolder.USPEX.src.createORG_Symmetry import (
        createORG_Symmetry)

    (tmp_path / "INPUT.txt").write_text("populationSize : 200\n")
    ORG = createORGDefault()
    ORG.randomGenerator = "pyxtal"        # stale value from the checkpoint
    G["ORG_STRUC"] = ORG
    createORG_Symmetry(str(tmp_path / "INPUT.txt"))
    assert G["ORG_STRUC"].randomGenerator == "uspex"


def test_pyxtal_failure_removes_group_but_keeps_p1(org_pyxtal, monkeypatch):
    pyx = _pyx()
    Random_Init_310 = _ri().Random_Init_310

    pop = _fake_pop()
    # Two calls: first a generator failure, then success.
    results = iter([(1, None), (0, pop)])
    monkeypatch.setattr(pyx, "generate_pyxtal_310", lambda *a, **k: next(results))
    monkeypatch.setattr(np.random, "choice", lambda a: a[-1])

    good, out_pop, nsym = Random_Init_310(0, [2], 0)

    assert org_pyxtal.nsym[2] == 0        # sg 2 dropped
    assert org_pyxtal.nsym[1] == 1        # P1 kept
    assert out_pop is pop
    assert nsym == 1                      # only P1 remains, re-picked
    assert good == 1


def test_geometry_failure_keeps_group(org_pyxtal, monkeypatch):
    pyx = _pyx()
    Random_Init_310 = _ri().Random_Init_310

    pop = _fake_pop()
    results = iter([(0, None), (0, None), (0, pop)])
    monkeypatch.setattr(pyx, "generate_pyxtal_310", lambda *a, **k: next(results))
    monkeypatch.setattr(np.random, "choice", lambda a: 2)

    good, out_pop, nsym = Random_Init_310(0, [2], 0)

    assert org_pyxtal.nsym[2] == 1        # geometry failures never drop the group
    assert org_pyxtal.nsym[1] == 1
    assert out_pop is pop
    assert nsym == 2
    assert good == 1


def test_success_skips_symope(org_pyxtal, monkeypatch):
    ri = _ri()
    pyx = _pyx()

    pop = _fake_pop()
    monkeypatch.setattr(pyx, "generate_pyxtal_310", lambda *a, **k: (0, pop))
    called = []

    def fail(*a, **k):
        called.append(1)
        raise AssertionError("symope_310 must not be called in PyXtal mode")

    monkeypatch.setattr(ri, "symope_310", fail)

    good, out_pop, nsym = ri.Random_Init_310(0, [2], 0)
    assert not called
    assert good == 1 and out_pop is pop
    assert out_pop.howCome == "  Random  "


def _stub_site(type_idx, coords):
    return SimpleNamespace(
        type=type_idx,
        wp=SimpleNamespace(multiplicity=len(coords)),
        _coords=coords,
        get_mol_object=lambda i, _c=coords: SimpleNamespace(cart_coords=_c[i]),
    )


def test_conversion_orders_by_mtype_and_builds_fields(org_pyxtal):
    _to_gpevo_molecules = _pyx()._to_gpevo_molecules

    c1 = CH4_COORDS.copy()
    c2 = CH4_COORDS.copy() + 3.0
    # mol_sites arrive in reverse type order: site.type 1 (= gtype 2) first.
    crystal = SimpleNamespace(mol_sites=[_stub_site(1, [c2]),
                                         _stub_site(0, [c1])])
    ORG = G["ORG_STRUC"]
    ORG.STDMOL = [_stdmol(), _stdmol()]
    mols = _to_gpevo_molecules(crystal, [0, 1], [1, 2])

    assert len(mols) == 2
    # canonical order: gtype 1 first, even though mol_sites were reversed
    assert np.allclose(mols[0].MOLCOORS, c1)
    assert np.allclose(mols[1].MOLCOORS, c2)
    assert np.allclose(mols[0].MOLCENTER, c1.mean(axis=0))
    assert mols[0].ZMATRIX.shape == (5, 3)
    assert mols[0].ID == 1 and mols[1].ID == 2
    assert mols[0].order == 0
    assert mols[0].P == [1, 2, 3] and mols[0].PB == [1, 2, 3]


@pytest.mark.skipif(importlib.util.find_spec("pyxtal") is None,
                    reason="pyxtal not installed")
def test_pyxtal_smoke_ch4_sg2(org_pyxtal):
    generate_pyxtal_310 = _pyx().generate_pyxtal_310

    # PyXtal stores `seed` but does not actually reset the global RNG, so the
    # generated geometry differs between isolated and full-suite runs.  This
    # test checks the real PyXtal -> gpevo conversion, not the geometry gates
    # (those are covered by the stub tests), so relax the distance thresholds.
    org = G["ORG_STRUC"]
    org.CenterminDistMatrice = np.array([[0.01]])
    org.minDistMatrice = np.array([[0.01, 0.01], [0.01, 0.01]])

    err, pop = generate_pyxtal_310(2, [2], [500.0],
                                   np.array([[0.01]]), seed=7)

    assert err == 0
    assert pop is not None
    assert pop.LATTICE.shape == (3, 3)
    assert np.linalg.det(pop.LATTICE) > 0
    assert len(pop.MOLECULES) == 2
    assert pop.MtypeLIST == [1, 1]
    for mol in pop.MOLECULES:
        assert mol.MOLCOORS.shape == (5, 3)
        assert mol.ZMATRIX.shape == (5, 3)
        assert np.allclose(mol.MOLCENTER, mol.MOLCOORS.mean(axis=0))
        # atom order must match the template, else newMolCheck would use the
        # wrong elements for the distance thresholds
        assert mol.MOLCOORS.shape[0] == len(G["ORG_STRUC"].STDMOL[0].types)
