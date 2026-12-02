"""Rejected structures (damaged molecules / fake low-energy) go to a traj.

A single ``resFolder/rejected.traj`` collects structures the EA throws away,
for later force-field training.  Frames carry geometry and provenance only --
the 100000 enthalpy sentinel is a failure marker, not a training label, so no
single-point energy is attached.  Both rejection paths (readMOL molecule check
and the GP fake-residual screen) funnel through the same helper, which writes
at most one frame per structure (first reason wins).
"""
from __future__ import annotations

import numpy as np
import pytest

from gpevo.runtime import G, AttrDict, struct
from gpevo.FunctionFolder.USPEX.src.WriteIndividualsTraj import (
    append_individuals_traj, append_rejected_traj, snapshot_pre_gulp,
    _REJECTED_FLAG, _PRE_GULP_MOLCOOR, _PRE_GULP_LATTICE,
)
from gpevo.FunctionFolder.USPEX.src.residual_check import mark_fake_residual
from gpevo.FunctionFolder.AbinitCode.readMOL import _check_molecules
from gpevo.FunctionFolder.sys.mol_bond_table import build_reference_bond_tables


def _setup(tmp_path, atom_type=(6, 1)):
    """Point G at a tmp resFolder with a CH2-like single-molecule setup."""
    ORG = AttrDict()
    ORG.atomType = list(atom_type)
    ORG.homePath = str(tmp_path)
    ORG.resFolder = "results1"
    ORG.checkMolecules = 1
    ORG.minDistMatrice = np.full((len(atom_type), len(atom_type)), 0.1)
    std = AttrDict()
    std.molecule = np.array([[0.0, 0.0, 0.0],
                             [1.09, 0.0, 0.0],
                             [-1.09, 0.0, 0.0]], dtype=float)
    std.types = [1, 2, 2]
    std.ZMATRIX = np.zeros((3, 1))
    ORG.STDMOL = [std]
    POP = AttrDict()
    POP.resFolder = "results1"
    POP.generation = 7
    G["ORG_STRUC"] = ORG
    G["POP_STRUC"] = POP
    build_reference_bond_tables()
    return ORG, POP


def _structure(residual=12657.0):
    """A rejectable individual with a valid 3-atom geometry."""
    s = struct(
        Enthalpies=[-100.0], Step=[4], Error=0, residual=residual,
        distance=residual, Number=42,
        numIons=[1, 2], typesAList=[6, 1, 1],
        LATTICE=(20.0 * np.eye(3)).tolist(),
        COORDINATES=([[0.0, 0.0, 0.0],
                      [1.09, 0.0, 0.0],
                      [-1.09, 0.0, 0.0]]),
    )
    return s


def _snapshot(s, molcoors=None):
    """Attach the pre-GULP geometry (molecule-sequential CH2) to *s*."""
    if molcoors is None:
        molcoors = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0],
                             [-1.1, 0.0, 0.0]], dtype=float)
    mol = AttrDict()
    mol.MOLCOORS = molcoors
    s.MOLECULES = [mol]
    snapshot_pre_gulp(s)
    return np.array(molcoors, copy=True)


def _frames(path):
    from ase.io import read

    return list(read(str(path), index=":"))


def _csv_rows(path):
    import csv

    with open(str(path), newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------
# helper
# --------------------------------------------------------------------------

def test_helper_writes_geometry_and_provenance_only(tmp_path):
    _setup(tmp_path)
    s = _structure()
    s.moleculeCheck = "FAKE low-energy (excessive GP residual)"
    assert append_rejected_traj(s, "fake_residual", generation=3) is True

    path = tmp_path / "results1" / "rejected.traj"
    assert path.is_file()
    frames = _frames(path)
    assert len(frames) == 1
    atoms = frames[0]
    assert atoms.get_chemical_symbols() == ["C", "H", "H"]
    assert atoms.info["reason"] == "fake_residual"
    assert atoms.info["generation"] == 3
    assert atoms.info["Number"] == 42
    assert atoms.info["residual"] == pytest.approx(12657.0)
    assert "FAKE low-energy" in atoms.info["moleculeCheck"]
    assert atoms.info["geometry"] == "post_gulp"       # no snapshot: fallback
    # No physical energy: the 100000 sentinel must not become a label.
    assert atoms.calc is None
    assert getattr(s, _REJECTED_FLAG) is True


def test_helper_is_idempotent_first_reason_wins(tmp_path):
    _setup(tmp_path)
    s = _structure()
    assert append_rejected_traj(s, "molecule_damaged") is True
    assert append_rejected_traj(s, "fake_residual") is False
    frames = _frames(tmp_path / "results1" / "rejected.traj")
    assert len(frames) == 1
    assert frames[0].info["reason"] == "molecule_damaged"


def test_helper_appends_distinct_structures(tmp_path):
    _setup(tmp_path)
    s1, s2 = _structure(), _structure()
    s2.Number = 43
    assert append_rejected_traj(s1, "fake_residual") is True
    assert append_rejected_traj(s2, "molecule_damaged") is True
    assert len(_frames(tmp_path / "results1" / "rejected.traj")) == 2


def test_helper_no_org_is_noop(tmp_path):
    G.pop("ORG_STRUC", None)
    s = _structure()
    assert append_rejected_traj(s, "fake_residual") is False


# --------------------------------------------------------------------------
# integration: fake residual path
# --------------------------------------------------------------------------

def test_fake_residual_rejection_writes_frame(tmp_path):
    _setup(tmp_path)
    s = _structure(residual=12657.0)
    assert mark_fake_residual(s, label="id=42") is True
    frames = _frames(tmp_path / "results1" / "rejected.traj")
    assert len(frames) == 1
    assert frames[0].info["reason"] == "fake_residual"
    # Re-marking is a no-op: no second frame.
    assert mark_fake_residual(s) is False
    assert len(_frames(tmp_path / "results1" / "rejected.traj")) == 1


def test_normal_structure_writes_nothing(tmp_path):
    _setup(tmp_path)
    s = _structure(residual=0.5)
    assert mark_fake_residual(s) is False
    assert not (tmp_path / "results1" / "rejected.traj").exists()


# --------------------------------------------------------------------------
# integration: molecule damage path
# --------------------------------------------------------------------------

def test_damaged_molecule_writes_frame(tmp_path):
    ORG, _ = _setup(tmp_path)
    s = _structure()
    # Rebuild MOLECULES from a damaged geometry (two H pulled together so an
    # intramolecular H-H bond appears that the template does not have).
    damaged = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.6, 0.0, 0.0]])
    s.MtypeLIST = [1]
    mol = AttrDict()
    mol.MOLCOORS = damaged
    mol.ZMATRIX = np.zeros((3, 1))
    s.MOLECULES = [mol]
    _check_molecules(s, label="42")
    assert "bond increase" in s.moleculeCheck
    frames = _frames(tmp_path / "results1" / "rejected.traj")
    assert len(frames) == 1
    assert frames[0].info["reason"] == "molecule_damaged"
    assert frames[0].info["geometry"] == "post_gulp"


# --------------------------------------------------------------------------
# pre-GULP snapshot
# --------------------------------------------------------------------------

def test_snapshot_captures_molecule_geometry_and_lattice(tmp_path):
    _setup(tmp_path)
    s = _structure()
    molcoors = _snapshot(s)
    assert np.allclose(getattr(s, _PRE_GULP_MOLCOOR), molcoors)
    assert np.allclose(getattr(s, _PRE_GULP_LATTICE), s.LATTICE)
    # MOLCOORS are independent copies: later damage must not corrupt the
    # snapshot.
    s.MOLECULES[0].MOLCOORS[1] = [0.5, 0.0, 0.0]
    assert np.allclose(getattr(s, _PRE_GULP_MOLCOOR), molcoors)


def test_snapshot_is_noop_without_molecules(tmp_path):
    _setup(tmp_path)
    s = _structure()
    snapshot_pre_gulp(s)
    assert not hasattr(s, _PRE_GULP_MOLCOOR)


def test_helper_prefers_pre_gulp_geometry(tmp_path):
    _setup(tmp_path)
    s = _structure()
    molcoors = _snapshot(s)
    # Simulate Reading.py: GULP results overwrite the individual with the
    # damaged geometry/matrix, then rejection fires.
    s.COORDINATES = ([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                      [0.6, 0.0, 0.0]])
    s.LATTICE = (10.0 * np.eye(3)).tolist()
    assert append_rejected_traj(s, "molecule_damaged", generation=7) is True

    atoms = _frames(tmp_path / "results1" / "rejected.traj")[0]
    assert atoms.info["geometry"] == "pre_gulp"
    assert atoms.get_chemical_symbols() == ["C", "H", "H"]
    assert np.allclose(atoms.get_positions(), molcoors)
    assert np.allclose(atoms.cell.array, 20.0 * np.eye(3))


def test_damaged_molecule_writes_pre_gulp_geometry(tmp_path):
    _setup(tmp_path)
    s = _structure()
    good = _snapshot(s)
    damaged = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                        [0.6, 0.0, 0.0]])
    mol = AttrDict()
    mol.MOLCOORS = damaged
    mol.ZMATRIX = np.zeros((3, 1))
    s.MOLECULES = [mol]
    s.MtypeLIST = [1]
    s.COORDINATES = (damaged / 20.0).tolist()
    _check_molecules(s, label="42")

    atoms = _frames(tmp_path / "results1" / "rejected.traj")[0]
    assert atoms.info["reason"] == "molecule_damaged"
    assert atoms.info["geometry"] == "pre_gulp"
    assert np.allclose(atoms.get_positions(), good)


def test_reading_snapshots_before_relaxation_overwrite(tmp_path, monkeypatch):
    from gpevo.FunctionFolder.USPEX.src import Reading as reading_mod

    _setup(tmp_path)
    ORG, POP = G["ORG_STRUC"], G["POP_STRUC"]
    ORG.homePath = str(tmp_path)
    ORG.abinitioCode = [3]
    ORG.molecule = 1
    (tmp_path / "CalcFold1").mkdir()

    s = _structure()
    s.Step = 1                        # Reading() expects a scalar step
    good = _snapshot(s)
    POP.POPULATION = [s]

    damaged_coor = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                             [0.6, 0.0, 0.0]]) / 20.0
    damaged_lat = 10.0 * np.eye(3)
    monkeypatch.setattr(reading_mod, "Read_AbinitCode",
                        lambda code, flag: 1 if flag == 0 else -100.0)
    monkeypatch.setattr(reading_mod, "Read_GULP_Structure",
                        lambda: (damaged_coor, damaged_lat))
    monkeypatch.setattr(reading_mod, "readMOL",
                        lambda idx, code: append_rejected_traj(
                            s, "molecule_damaged"))

    assert reading_mod.Reading(3, 0, 1) == 0
    atoms = _frames(tmp_path / "results1" / "rejected.traj")[0]
    assert atoms.info["geometry"] == "pre_gulp"
    assert np.allclose(atoms.get_positions(), good)
    # Reading() still applies the relaxed geometry to the individual.
    assert np.allclose(np.asarray(s.COORDINATES), damaged_coor)
    assert np.allclose(np.asarray(s.LATTICE), damaged_lat)


# --------------------------------------------------------------------------
# atom order must match Individuals.traj (bt22: two conventions clashed)
# --------------------------------------------------------------------------

def test_pre_gulp_frame_uses_atom_type_grouped_order(tmp_path):
    _setup(tmp_path)                  # ORG.atomType = (6, 1) -> C, H
    s = _structure()
    s.typesAList = [1, 6, 1]          # molecule-sequential: H, C, H
    molcoors = np.array([[2.0, 0.0, 0.0],
                         [0.0, 0.0, 0.0],
                         [3.0, 0.0, 0.0]], dtype=float)
    _snapshot(s, molcoors)
    s.COORDINATES = ([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                      [0.6, 0.0, 0.0]])
    assert append_rejected_traj(s, "molecule_damaged") is True

    atoms = _frames(tmp_path / "results1" / "rejected.traj")[0]
    assert atoms.info["geometry"] == "pre_gulp"
    assert atoms.get_chemical_symbols() == ["C", "H", "H"]
    # coordinates follow the same permutation as the symbols
    assert np.allclose(atoms.get_positions(),
                       [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])


def test_pre_gulp_order_matches_individuals_traj(tmp_path):
    _setup(tmp_path)
    s = _structure()
    s.typesAList = [1, 6, 1]
    _snapshot(s, np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                           [3.0, 0.0, 0.0]]))
    folder = str(tmp_path / "results1")
    assert append_individuals_traj(folder, s, [6, 1], generation=1) is True

    s.COORDINATES = ([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                      [0.6, 0.0, 0.0]])
    assert append_rejected_traj(s, "molecule_damaged") is True

    ind = _frames(tmp_path / "results1" / "Individuals.traj")[0]
    rej = _frames(tmp_path / "results1" / "rejected.traj")[0]
    assert ind.get_chemical_symbols() == rej.get_chemical_symbols()
    assert rej.info["geometry"] == "pre_gulp"


# --------------------------------------------------------------------------
# rejected.csv — one row per frame, for selecting training data
# --------------------------------------------------------------------------

def test_csv_written_alongside_frame(tmp_path):
    _setup(tmp_path)
    s = _structure()
    assert append_rejected_traj(s, "fake_residual", generation=3) is True

    path = tmp_path / "results1" / "rejected.csv"
    assert path.is_file()
    rows = _csv_rows(path)
    assert len(rows) == 1
    row = rows[0]
    assert row["generation"] == "3"
    assert row["Number"] == "42"
    assert row["reason"] == "fake_residual"
    assert row["geometry"] == "post_gulp"
    assert row["gulp_enthalpy"] == "-100.0"
    assert row["energy_gp"] == ""
    assert row["residual"] == "12657.0"
    assert row["moleculeCheck"] == ""
    # the fake-residual path never ran the molecule checks
    assert row["decompose"] == ""
    assert row["intermolecular_distance"] == ""
    assert row["bond_increase"] == ""


def test_csv_records_energy_residual_and_flags(tmp_path):
    _setup(tmp_path)
    s = _structure(residual=3.5)
    s.Enthalpies = [-202.3, -201.9, 100000.0]   # failure sentinel last
    s.energy_gp = -203.1
    s.moleculeCheck = "MOLECULE FORM is not kept (intramolecular bond increase)"
    assert append_rejected_traj(
        s, "molecule_damaged", generation=5,
        flags={"decompose": False, "intermolecular_distance": False,
               "bond_increase": True}) is True

    row = _csv_rows(tmp_path / "results1" / "rejected.csv")[0]
    assert float(row["gulp_enthalpy"]) == pytest.approx(-201.9)
    assert float(row["energy_gp"]) == pytest.approx(-203.1)
    assert float(row["residual"]) == pytest.approx(3.5)
    assert row["decompose"] == "0"
    assert row["intermolecular_distance"] == "0"
    assert row["bond_increase"] == "1"
    assert "intramolecular bond increase" in row["moleculeCheck"]


def test_csv_quotes_moleculecheck_and_all_flags(tmp_path):
    _setup(tmp_path)
    s = _structure()
    s.moleculeCheck = "MOLECULE FORM is not kept, (bond increase)"
    append_rejected_traj(
        s, "molecule_damaged",
        flags={"decompose": True, "intermolecular_distance": True,
               "bond_increase": True})
    row = _csv_rows(tmp_path / "results1" / "rejected.csv")[0]
    assert row["decompose"] == "1"
    assert row["intermolecular_distance"] == "1"
    assert row["bond_increase"] == "1"
    assert row["moleculeCheck"] == "MOLECULE FORM is not kept, (bond increase)"


def test_csv_no_real_enthalpy_is_blank(tmp_path):
    _setup(tmp_path)
    s = _structure()
    s.Enthalpies = [100000.0, 100000.0]
    append_rejected_traj(s, "fake_residual")
    row = _csv_rows(tmp_path / "results1" / "rejected.csv")[0]
    assert row["gulp_enthalpy"] == ""


def test_csv_rows_match_frames(tmp_path):
    _setup(tmp_path)
    s1, s2 = _structure(), _structure()
    s2.Number = 43
    assert append_rejected_traj(s1, "fake_residual") is True
    assert append_rejected_traj(
        s2, "molecule_damaged", flags={"bond_increase": True}) is True

    rows = _csv_rows(tmp_path / "results1" / "rejected.csv")
    frames = _frames(tmp_path / "results1" / "rejected.traj")
    assert len(rows) == len(frames) == 2
    assert [r["reason"] for r in rows] == ["fake_residual", "molecule_damaged"]
    assert [f.info["Number"] for f in frames] == [42, 43]
    assert [int(r["Number"]) for r in rows] == [42, 43]


def test_check_molecules_writes_damage_flags(tmp_path):
    _setup(tmp_path)
    s = _structure()
    damaged = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                        [0.6, 0.0, 0.0]])
    mol = AttrDict()
    mol.MOLCOORS = damaged
    mol.ZMATRIX = np.zeros((3, 1))
    s.MOLECULES = [mol]
    s.MtypeLIST = [1]
    s.COORDINATES = (damaged / 20.0).tolist()
    _check_molecules(s, label="42")

    row = _csv_rows(tmp_path / "results1" / "rejected.csv")[0]
    assert row["reason"] == "molecule_damaged"
    assert row["bond_increase"] == "1"
    assert "intramolecular bond increase" in row["moleculeCheck"]


def test_check_molecules_records_decompose_flag(tmp_path):
    _setup(tmp_path)
    s = _structure()
    mol = AttrDict()
    mol.MOLCOORS = np.array([[0.0, 0.0, 0.0], [1.09, 0.0, 0.0],
                             [-1.09, 0.0, 0.0]])
    mol.ZMATRIX = np.array([[0.0], [1.0], [0.0]])   # deviates from std zeros
    s.MOLECULES = [mol]
    s.MtypeLIST = [1]
    _check_molecules(s, label="42")

    row = _csv_rows(tmp_path / "results1" / "rejected.csv")[0]
    assert row["decompose"] == "1"
