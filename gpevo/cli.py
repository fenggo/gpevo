"""Console entry point for the packaged ``gpevo`` application.

``gpevo`` with no arguments (or ``gpevo run``) starts a search, exactly as it
always did; the other subcommands are housekeeping around a run directory.

Adding a subcommand: write ``gpevo/tools/<name>.py`` with a ``<name>(...)``
function and add one ``add_parser`` block below.
"""
from __future__ import annotations

import argparse


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="gpevo",
        description="GPEvo: Python code of the GP-guided molecular-crystal "
                    "evolutionary search.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(title="subcommands", dest="command")

    subparsers.add_parser("run", help="run the evolutionary search (default)")

    parser_clean = subparsers.add_parser(
        "clean", help="clean a run directory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_clean.add_argument("-p", "--path", default=".",
                              help="run directory to clean")
    parser_clean.add_argument("-a", "--all", action="store_true",
                              help="also delete results*/")
    parser_clean.add_argument("-f", "--force", action="store_true",
                              help="clean even if the directory has no INPUT.txt "
                                   "or CalcFold")
    parser_clean.add_argument("-n", "--dry-run", action="store_true",
                              help="list what would be removed instead of "
                                   "removing it")
    parser_ei = subparsers.add_parser(
        "ei-report",
        help="per-generation density evolution and EI convergence of a run",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_ei.add_argument("-p", "--path", default=".", help="run directory")
    parser_ei.add_argument("--out", default=None,
                           help="output prefix (default <run>/results<N>/ei_report)")
    parser_ei.add_argument("--results", default=None,
                           help="results folder to read, e.g. 2 or results2 "
                                "(default: the newest results<N>)")
    parser_ei.add_argument("--trials", type=int, default=200,
                           help="random-selection draws of the convergence baseline")
    parser_ei.add_argument("-n", "--dry-run", action="store_true",
                           help="print the per-generation report without plotting")

    parser_zmat = subparsers.add_parser(
        "zmat",
        help="convert a structure to USPEX Z-matrix format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_zmat.add_argument("--geo", default="POSCAR",
                             help="input geometry file")
    parser_zmat.add_argument("--i", type=int, default=-1,
                             help="frame index")

    parser_pred = subparsers.add_parser(
        "pred",
        help="predict density/energy with Gaussian Process",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_pred.add_argument("--t", default="Individuals.traj",
                             help="trajectory file")
    parser_pred.add_argument("--g", type=str, default=None,
                             help="geometry structure file")
    parser_pred.add_argument("--gen", type=int, default=None,
                             help="generation number")
    parser_pred.add_argument("--f", type=int, default=1,
                             help="feature flag (1=8D)")
    parser_pred.add_argument("--x", type=int, default=-1, help="index")
    parser_pred.add_argument("--den", type=float, default=1.88,
                             help="density threshold")
    parser_pred.add_argument("--ids", default=None,
                             help="crystal indices (space-separated)")
    parser_pred.add_argument("--step", type=int, default=300,
                             help="optimization steps")
    parser_pred.add_argument("--ncpu", type=int, default=8,
                             help="number of CPUs")
    parser_pred.add_argument("--data", "--dat", dest="data",
                             default="data", help="data directory name")
    parser_pred.add_argument("--tolerance", type=float, default=0.001,
                             help="structure matching tolerance")
    parser_pred.add_argument("--c", type=str, default="nn",
                             help="calculator to use: nn, mtp")
    parser_pred.add_argument("--code", type=str, default="gulp",
                             choices=("gulp", "lammps"),
                             help="feature engine: gulp (default) or lammps")

    parser_gpt = subparsers.add_parser(
        "gpt",
        help="hold out crystals and compare GP vs DFT density/energy "
             "(GP test; backend from INPUT.txt's gpbackend)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_gpt.add_argument("-p", "--path", default=".",
                            help="run directory containing INPUT.txt")
    parser_gpt.add_argument("--n", type=int, default=5,
                            help="number of crystals to sample from structures.traj")

    parser_rft = subparsers.add_parser(
        "rft",
        help="hold out crystals and compare RandomForest vs DFT density/energy "
             "(RF test)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_rft.add_argument("-p", "--path", default=".",
                            help="run directory containing INPUT.txt")
    parser_rft.add_argument("--n", type=int, default=5,
                            help="number of crystals to sample from structures.traj")
    parser_rft.add_argument("--n-estimators", type=int, default=300,
                            help="number of trees in each forest")
    parser_rft.add_argument("--n-jobs", type=int, default=-1,
                            help="parallel jobs for the forest fit (-1 = all cores)")

    parser_calc = subparsers.add_parser(
        "calc",
        help="run reference calculations for selected crystals",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_calc.add_argument("--t", default="Individuals.traj",
                             help="trajectory file")
    parser_calc.add_argument("--den", type=float, default=1.88,
                             help="density threshold")
    parser_calc.add_argument("--ids", default=None,
                             help="crystal indices (space-separated)")
    parser_calc.add_argument("--step", type=int, default=300,
                             help="MD steps")
    parser_calc.add_argument("--ncpu", type=int, default=8,
                             help="number of CPUs")
    parser_calc.add_argument("--data", "--dat", dest="data",
                             default="data", help="data directory name")
    parser_calc.add_argument("--tolerance", type=float, default=0.01,
                             help="structure matching tolerance")
    parser_calc.add_argument("--gen", type=int, default=None,
                             help="generation number")
    parser_calc.add_argument("--code", type=str, default="irff",
                             choices=("irff", "gulp", "lammps"),
                             help="feature engine: must match gp()/pred()")
    parser_calc.add_argument("--irff-libfile", default=None,
                             help="ReaxFF potential for the irff feature engine")
    parser_calc.add_argument("--irff-nn", type=int, choices=(0, 1), default=None,
                             help="1=ReaxFF-nn (default), 0=plain ReaxFF")

    parser_cdata = subparsers.add_parser(
        "calcdata",
        help="generate training data with MLP relaxation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_cdata.add_argument("--t", default="structures.traj",
                              help="trajectory file")
    parser_cdata.add_argument("--n", type=int, default=1,
                              help="number of CPUs")
    parser_cdata.add_argument("--step", type=int, default=1000,
                              help="maximum optimization steps for all relaxation paths")
    parser_cdata.add_argument("--c", type=str, default="nn",
                              help="relaxation calculator: nn, mtp, mace, irff")
    parser_cdata.add_argument("--f", type=int, default=1,
                              help="feature mode (1=raw; 2=energy averaged per molecule)")
    parser_cdata.add_argument("--code", type=str, default="irff",
                              choices=("irff", "gulp", "lammps"),
                              help="feature engine: irff (default), gulp or lammps; "
                                   "features are always single-point")
    parser_cdata.add_argument("--mace-model", default=None,
                              help="MACE potential (default: Specific/mace_pot.model)")
    parser_cdata.add_argument("--mace-device", default=None,
                              help="MACE device (default: cuda if available, else cpu)")
    parser_cdata.add_argument("--mace-optimizer", default=None,
                              choices=("bfgs", "lbfgs", "fire"),
                              help="ASE optimizer for MACE relaxation "
                                   "(default: INPUT.txt code-5 value)")
    parser_cdata.add_argument("--mace-eps", type=float, default=None,
                              help="MACE force convergence threshold (eV/A); "
                                   "default: INPUT.txt code-5 value")
    parser_cdata.add_argument("--mace-max-move", type=float, default=None,
                              help="maximum MACE atom step (not used by FIRE); "
                                   "default: INPUT.txt code-5 value")
    parser_cdata.add_argument("--irff-libfile", default=None,
                              help="ReaxFF potential (default: Specific/ffield.json)")
    parser_cdata.add_argument("--irff-nn", type=int, choices=(0, 1), default=None,
                              help="1=ReaxFF-nn (default), 0=plain ReaxFF")
    parser_cdata.add_argument("--irff-optimizer", default="bfgs",
                              choices=("bfgs", "lbfgs", "fire", "cg"),
                              help="optimizer for ReaxFF-nn relaxation")
    parser_cdata.add_argument("--irff-eps", type=float, default=0.05,
                              help="ReaxFF-nn force convergence threshold (eV/A)")
    parser_cdata.add_argument("--irff-max-move", type=float, default=0.06,
                              help="maximum ReaxFF-nn atom step (not used by FIRE)")
    parser_cdata.add_argument("--irff-backend", default="ase",
                              choices=("ase", "gulp"),
                              help="relaxation backend: ASE cell filter or GULP-style CG/BFGS/LBFGS")

    parser_add = subparsers.add_parser(
        "add",
        help="add a structure to the training data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_add.add_argument("--traj", default="structures.traj",
                            help="trajectory file to read the structure from")
    parser_add.add_argument("--i", type=int, default=-1,
                            help="frame index in the trajectory")
    parser_add.add_argument("--step", type=int, default=1000,
                            help="MLP optimization steps")
    parser_add.add_argument("--tolerance", type=float, default=0.005,
                            help="structure matching tolerance")
    parser_add.add_argument("--ncpu", type=int, default=1,
                            help="number of CPUs")
    parser_add.add_argument("--f", type=int, default=1,
                            help="feature mode (1=raw; 2=energy averaged per molecule)")
    parser_aall = subparsers.add_parser(
        "addall",
        help="add every structure in a trajectory to the training data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_aall.add_argument("--traj", default="structures.traj",
                             help="trajectory file")
    parser_aall.add_argument("--step", type=int, default=1000,
                             help="MLP optimization steps")
    parser_aall.add_argument("--tolerance", type=float, default=0.005,
                             help="structure matching tolerance")
    parser_aall.add_argument("--ncpu", type=int, default=1,
                             help="number of CPUs")
    parser_aall.add_argument("--f", type=int, default=1,
                             help="feature mode (1=raw; 2=energy averaged per molecule)")
    parser_sc = subparsers.add_parser(
        "supercell",
        help="build a supercell from a structure",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_sc.add_argument("--gen", default=None, help="geometry file")
    parser_sc.add_argument("--traj", default=None, help="trajectory file")
    parser_sc.add_argument("--x", type=int, default=1, help="repeat along x")
    parser_sc.add_argument("--y", type=int, default=1, help="repeat along y")
    parser_sc.add_argument("--z", type=int, default=1, help="repeat along z")
    parser_sc.add_argument("--i", type=int, default=None, help="frame index")
    parser_up = subparsers.add_parser(
        "update",
        help="add a new trajectory into the existing training data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_up.add_argument("--traj", default="structures.traj",
                           help="trajectory file to merge in")
    parser_up.add_argument("--inde", type=int, default=None,
                           help="index of the structure to add")
    parser_up.add_argument("--step", type=int, default=1000,
                           help="MLP optimization steps")
    parser_up.add_argument("--tolerance", type=float, default=0.005,
                           help="structure matching tolerance")
    parser_up.add_argument("--ncpu", type=int, default=1,
                           help="number of CPUs")

    parser_info = subparsers.add_parser(
        "info",
        help="print energy, lattice and symmetry of a structure",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_info.add_argument("--gen", default=None, help="geometry file")
    parser_info.add_argument("--traj", default=None, help="trajectory file")
    parser_info.add_argument("--i", type=int, default=-1, help="frame index")
    parser_info.add_argument("--no-symmetry", dest="symmetry",
                             action="store_false",
                             help="skip symmetry analysis")
    parser_info.add_argument("--symprec", type=float, default=0.1,
                             help="symmetry precision")
    parser_mol = subparsers.add_parser(
        "molinfo",
        help="print molecule atom indices for each molecule",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_mol.add_argument("--gen", default="data.traj",
                            help="trajectory/file of the structure")
    parser_mol.add_argument("--i", type=int, default=-1, help="frame index")
    parser_mol.add_argument("--jsonfile", default=None,
                            help="optional JSON output file")
    parser_mol.add_argument("--no-verbose", dest="verbose",
                            action="store_false",
                            help="reduce output verbosity")
    parser_lib = subparsers.add_parser(
        "lib",
        help="convert ffield.json to reaxff_nn.lib",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_lib.add_argument("--json", "--jsonfile", dest="jsonfile",
                            default="ffield.json",
                            help="input ffield.json")
    parser_lib.add_argument("--lib", "--libfile", dest="libfile",
                            default="reaxff_nn.lib",
                            help="output ReaxFF lib file")
    parser_ffield = subparsers.add_parser(
        "ffield",
        help="convert ffield.json to ReaxFF ffield",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_ffield.add_argument("--json", "--jsonfile", dest="jsonfile",
                               default="ffield.json",
                               help="input ffield.json")
    parser_ffield.add_argument("--ffield", "--ffieldfile", dest="ffieldfile",
                               default="ffield",
                               help="output ffield file")
    parser_pack = subparsers.add_parser(
        "pack",
        help="pack structures into a gatheredPOSCARS file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_pack.add_argument("--output", default="POSCARS",
                            help="output file name")
    parser_pack.add_argument("--traj", default=None, help="trajectory file")
    parser_pack.add_argument("--range", dest="range_", metavar="RANGE",
                             default=None, help="index range, e.g. 1-10")
    parser_pack.add_argument("--min-density", type=float, default=None,
                             metavar="G_CM3",
                             help="only pack crystals with density >= this "
                                  "value in g/cm^3")
    parser_sample = subparsers.add_parser(
        "sample",
        help="sample structures by index into samples.traj",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_sample.add_argument("--ind", default="",
                               help="space-separated indices: 0-based frame "
                                    "numbers with --t, crystal ids without it")
    parser_sample.add_argument("--t", default=None,
                               help="trajectory file; default: read "
                                    "<index>/POSCAR.<index>_opt")
    parser_tp = subparsers.add_parser(
        "target-primitive",
        help="check whether an optType-14 target reduces to the run's cell",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_tp.add_argument("-p", "--path", required=True,
                           help="target POSCAR/CIF/.traj")
    parser_tp.add_argument("--symprec", type=float, default=0.05,
                           help="spglib symmetry tolerance")
    parser_tp.add_argument("--nmol-target", type=int, default=None,
                           help="molecules in the target cell")
    parser_tp.add_argument("--nmol-run", type=int, default=None,
                           help="molecules in the run cell (numMols)")
    parser_tp.add_argument("--out", default=None,
                           help="write the primitive structure(s) here")
    parser_fc = subparsers.add_parser(
        "fitness-convergence",
        help="plot per-generation min/median fitness from an Individuals table",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_fc.add_argument("-p", "--path", default="Individuals",
                           help="path to the Individuals table")
    parser_fc.add_argument("-o", "--out", default=None,
                           help="output PNG (default: <dir>/fitness_convergence.png)")
    parser_fc.add_argument("--tolerance", type=float, default=0.03,
                           help="targetTolerance hit threshold")
    parser_fc.add_argument("--csv", default=None,
                           help="also write per-generation stats as CSV")
    parser_fc.add_argument("--show", action="store_true",
                           help="show the figure interactively")
    parser_dedup = subparsers.add_parser(
        "dedup",
        help="remove duplicate structures from an ASE trajectory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_dedup.add_argument("traj", help="input trajectory (ASE .traj / POSCAR / CIF)")
    parser_dedup.add_argument("-o", "--output", default=None,
                              help="output trajectory; default: <traj>_dedup.traj")
    parser_dedup.add_argument("-r", "--report", default=None,
                              help="write the duplicate list to this CSV file")
    parser_dedup.add_argument("--de-tol", type=float, default=0.002,
                              help="energy degeneracy tolerance in eV")
    parser_dedup.add_argument("--ltol", type=float, default=0.1,
                              help="StructureMatcher fractional lattice tolerance")
    parser_dedup.add_argument("--stol", type=float, default=0.3,
                              help="StructureMatcher site tolerance")
    parser_dedup.add_argument("--angle-tol", type=float, default=3.0,
                              help="StructureMatcher interaxial angle tolerance (deg)")
    parser_dedup.add_argument("--keep-id", type=int, nargs="*", default=None,
                              help="indices (0-based) to prefer as cluster representatives")
    parser_dedup.add_argument("--packing-traj", default=None,
                              help="companion trajectory (e.g. MLP-relaxed) for the packing test; "
                                   "frames must align 1:1 with the input trajectory")
    parser_dedup.add_argument("--dry-run", action="store_true",
                              help="report duplicates but write no output trajectory")
    parser_dedup.add_argument("--quiet", action="store_true",
                              help="suppress the human-readable report")
    parser_pc = subparsers.add_parser(
        "packing",
        help="compute molecular packing coefficients from an ASE trajectory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_pc.add_argument("traj", help="input trajectory (ASE .traj / POSCAR / CIF)")
    parser_pc.add_argument("-o", "--output", default=None,
                           help="write per-frame packing coefficients to this CSV")
    parser_pc.add_argument("--grid", type=int, default=60,
                           help="grid resolution per cell axis for the vdW union")
    parser_pc.add_argument("--radii", choices=("ase", "rdkit"), default="ase",
                           help="vdW radius table: 'ase' (default) or 'rdkit' "
                                "(hard-coded, matches RDKit ComputeMolVolume)")
    parser_pc.add_argument("--first", type=int, default=0,
                           help="first frame index (0-based)")
    parser_pc.add_argument("--last", type=int, default=None,
                           help="last frame index (exclusive); default: all")
    parser_pc.add_argument("--quiet", action="store_true",
                           help="suppress the human-readable table")

    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.command in (None, "run"):
        from gpevo.FunctionFolder.USPEX.Start import Start
        Start()
        return
    if args.command == "clean":
        from gpevo.tools.clean import clean
        clean(path=args.path, all_=args.all, force=args.force,
              dry_run=args.dry_run)
        return
    if args.command == "ei-report":
        from gpevo.tools.ei_report import ei_report
        if args.dry_run:
            print(ei_report(path=args.path, trials=args.trials, quiet=True,
                            results=args.results))
        else:
            ei_report(path=args.path, out=args.out, trials=args.trials,
                      results=args.results)
        return
    if args.command == "zmat":
        from gpevo.uspexkit.core import zmat
        zmat(geo=args.geo, i=args.i)
        return
    if args.command == "pred":
        from gpevo.uspexkit.core import pred
        pred(t=args.t, g=args.g, gen=args.gen, f=args.f, den=args.den,
             ids=args.ids, x=args.x, c=args.c, step=args.step,
             ncpu=args.ncpu, dat=args.data, tolerance=args.tolerance,
             code=args.code)
        return
    if args.command == "gpt":
        from gpevo.tools.gpt import gpt
        gpt(path=args.path, n=args.n)
        return
    if args.command == "rft":
        from gpevo.tools.rft import rft
        rft(path=args.path, n=args.n,
            n_estimators=args.n_estimators, n_jobs=args.n_jobs)
        return
    if args.command == "calc":
        from gpevo.uspexkit.core import calc
        calc(t=args.t, den=args.den, ids=args.ids, step=args.step,
             ncpu=args.ncpu, dat=args.data, tolerance=args.tolerance,
             gen=args.gen, code=args.code, irffLibfile=args.irff_libfile,
             irffNN=args.irff_nn)
        return
    if args.command == "calcdata":
        from gpevo.uspexkit.core import calcdata
        calcdata(traj=args.t, step=args.step, n=args.n, c=args.c, f=args.f,
                 code=args.code, maceModel=args.mace_model,
                 maceDevice=args.mace_device,
                 maceOptimizer=args.mace_optimizer, maceEps=args.mace_eps,
                 maceMaxMove=args.mace_max_move,
                 irffLibfile=args.irff_libfile, irffNN=args.irff_nn,
                 irffOptimizer=args.irff_optimizer, irffEps=args.irff_eps,
                 irffMaxMove=args.irff_max_move,
                 irffBackend=args.irff_backend)
        return
    if args.command == "add":
        from gpevo.uspexkit.core import add
        add(traj=args.traj, i=args.i, step=args.step,
            tolerance=args.tolerance, ncpu=args.ncpu, f=args.f)
        return
    if args.command == "addall":
        from gpevo.uspexkit.core import addall
        addall(traj=args.traj, step=args.step, tolerance=args.tolerance,
               ncpu=args.ncpu, f=args.f)
        return
    if args.command == "supercell":
        from gpevo.uspexkit.core import supercell
        supercell(gen=args.gen, traj=args.traj, x=args.x, y=args.y,
                  z=args.z, i=args.i)
        return
    if args.command == "update":
        from gpevo.uspexkit.core import update
        update(traj=args.traj, inde=args.inde, step=args.step,
               tolerance=args.tolerance, ncpu=args.ncpu)
        return

    if args.command == "info":
        from gpevo.uspexkit.core import info
        info(gen=args.gen, traj=args.traj, i=args.i,
             symmetry=args.symmetry, symprec=args.symprec)
        return
    if args.command == "molinfo":
        from gpevo.uspexkit.core import molinfo
        molinfo(gen=args.gen, i=args.i, jsonfile=args.jsonfile,
                verbose=args.verbose)
        return
    if args.command == "lib":
        from gpevo.uspexkit.core import lib
        lib(jsonfile=args.jsonfile, libfile=args.libfile)
        return
    if args.command == "ffield":
        from gpevo.uspexkit.core import ffield
        ffield(jsonfile=args.jsonfile, ffieldfile=args.ffieldfile)
        return
    if args.command == "pack":
        from gpevo.uspexkit.core import pack
        pack(output=args.output, traj=args.traj, range_=args.range_,
             min_density=args.min_density)
        return
    if args.command == "sample":
        from gpevo.uspexkit.core import sample
        sample(ind=args.ind, t=args.t)
        return
    if args.command == "target-primitive":
        from gpevo.tools.target_primitive import target_primitive
        target_primitive(path=args.path, symprec=args.symprec,
                         nmol_target=args.nmol_target,
                         nmol_run=args.nmol_run, out=args.out)
        return
    if args.command == "fitness-convergence":
        from gpevo.tools.fitness_convergence import fitness_convergence
        fitness_convergence(path=args.path, out=args.out,
                            tolerance=args.tolerance, show=args.show,
                            csv=args.csv)
        return
    if args.command == "dedup":
        from gpevo.tools.dedup import dedup
        dedup(traj=args.traj, output=args.output, report=args.report,
              de_tol=args.de_tol, ltol=args.ltol, stol=args.stol,
              angle_tol=args.angle_tol, keep_id=args.keep_id,
              dry_run=args.dry_run, quiet=args.quiet,
              packing_traj=args.packing_traj)
        return
    if args.command == "packing":
        from gpevo.tools.packing_coefficient import packing
        packing(traj=args.traj, output=args.output, grid=args.grid,
                first=args.first, last=args.last, quiet=args.quiet,
                radii=args.radii)
        return

    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
