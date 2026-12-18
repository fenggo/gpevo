#!/usr/bin/env bash
# Build the GPEvo offline bundle (Python env + GULP/SIESTA tools add-on).
#
# Reproduces the layout documented in ~/paper/OFFLINE_PACKAGE_README.md.
# The build machine needs network (Tsinghua PyPI mirror), conda/mamba and
# conda-pack; the RESULT is fully offline on the target machine.
#
# Usage:
#   bash build_offline_package.sh              # full rebuild + pack
#   REUSE_ENV=1 bash build_offline_package.sh  # skip env build, just re-pack
#   OUT_DIR=/somewhere bash build_offline_package.sh
#
# All paths are overridable through the environment variables below.
set -euo pipefail

# ── configuration (override via environment) ─────────────────────────────
BASE_ANACONDA="${BASE_ANACONDA:-/home/feng/.local/anaconda}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
OUT_DIR="${OUT_DIR:-$HOME/paper}"
ENV_DIR="${ENV_DIR:-$HOME/gpevo-offline}"
OPENMPI_DIR="${OPENMPI_DIR:-/home/feng/mathlib/openmpi}"
TOOL_BIN_DIR="${TOOL_BIN_DIR:-$HOME/.local/bin}"
PIP_MIRROR="${PIP_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PY_VER="${PY_VER:-3.12}"
REUSE_ENV="${REUSE_ENV:-0}"

MAIN_TAR="$OUT_DIR/gpevo-offline-py312.tar.gz"
TOOLS_TAR="$OUT_DIR/gpevo-tools-linux.tar.gz"
ALL_TAR="$OUT_DIR/gpevo-offline-all-py312.tar.gz"

export PATH="$BASE_ANACONDA/bin:$PATH"

log() { printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

for t in mamba conda conda-pack; do
    command -v "$t" >/dev/null 2>&1 || die "$t not found (check BASE_ANACONDA=$BASE_ANACONDA)"
done

log "Configuration"
echo "  repo      : $REPO_DIR"
echo "  env       : $ENV_DIR"
echo "  output    : $OUT_DIR"
echo "  openmpi   : $OPENMPI_DIR"
echo "  tool bins : $TOOL_BIN_DIR"
mkdir -p "$OUT_DIR"

# ── 1. lean conda env (no torch / gpytorch) ──────────────────────────────
if [ "$REUSE_ENV" != "1" ]; then
    log "Creating lean conda env at $ENV_DIR"
    if [ -d "$ENV_DIR" ]; then
        echo "  env already exists; removing (set REUSE_ENV=1 to keep it)"
        rm -rf "$ENV_DIR"
    fi
    SOLVER=mamba
    command -v mamba >/dev/null 2>&1 || SOLVER=conda
    "$SOLVER" create -y -p "$ENV_DIR" "python=$PY_VER" pip setuptools cython \
        || die "conda env creation failed"

    EP="$ENV_DIR/bin/python"
    log "Installing pinned scientific stack (mirror: $PIP_MIRROR)"
    "$EP" -m pip install -i "$PIP_MIRROR" --no-cache-dir \
        "numpy==1.26.4" "scipy==1.13.1" "scikit-learn==1.5.1" \
        "networkx==3.3" "ase==3.24.0" "threadpoolctl==3.5.0" \
        "spglib==2.5.0" "pymatgen==2025.1.24"

    # irff 1.8.0 is NOT on public PyPI, and the cached wheel is an OLD build
    # missing repulse()/reassemble() -- always copy the complete base copy.
    log "Installing irff from the base env (complete 1.8.0)"
    BASE_IRFF="$BASE_ANACONDA/lib/python$PY_VER/site-packages/irff"
    [ -d "$BASE_IRFF" ] || die "base irff not found: $BASE_IRFF"
    grep -q '^def repulse' "$BASE_IRFF/molecule.py" \
        || die "base irff is incomplete (no repulse in molecule.py)"
    DEST_SITE="$ENV_DIR/lib/python$PY_VER/site-packages"
    rm -rf "$DEST_SITE/irff"
    cp -a "$BASE_IRFF" "$DEST_SITE/irff"

    log "Installing GPEvo from repo (non-editable, builds Cython extensions)"
    (cd "$REPO_DIR" && "$EP" -m pip install --no-deps --no-build-isolation \
        --force-reinstall .)
else
    log "Reusing existing env (REUSE_ENV=1)"
    [ -x "$ENV_DIR/bin/python" ] || die "env missing: $ENV_DIR"
fi

EP="$ENV_DIR/bin/python"
log "Verifying env"
(cd /tmp && "$EP" -c "
import gpevo, importlib.util
from gpevo.tools.packing_coefficient import packing_coefficient
assert importlib.util.find_spec('torch') is None, 'torch must not be in the offline env'
print('  gpevo:', gpevo.__file__)
print('  no torch/gpytorch: OK; packing tool: OK')
") || die "env verification failed"

# ── 2. conda-pack the main env ───────────────────────────────────────────
log "Packing main env -> $MAIN_TAR"
conda-pack -p "$ENV_DIR" -o "$MAIN_TAR" --format tar.gz --n-threads 4 --force \
    || die "conda-pack failed"
chmod 644 "$MAIN_TAR"

# ── 3. tools add-on: GULP + SIESTA + MPI libs ────────────────────────────
log "Building tools add-on"
STAGE="$(mktemp -d)"
MERGE="$(mktemp -d)"   # staging for the combined single-directory bundle
trap 'rm -rf "$STAGE" "$MERGE"' EXIT
# All bundled libs live under a private prefix, NOT at <root>/lib: conda's
# bin/python has RPATH=$ORIGIN/../lib, so a libc.so.6 placed there would be
# loaded by Python itself through the target's OLD loader -> "GLIBC_2.35 not
# found" even before env.sh is sourced.  The wrappers use --library-path to
# this private dir; OPAL_PREFIX points MPI at the same private prefix.
MPI_PREFIX="$STAGE/gpevo-mpi"
LIBDIR="$MPI_PREFIX/lib"
mkdir -p "$STAGE/bin" "$LIBDIR" "$MPI_PREFIX/share"

# The real ELFs are stored as <name>.bin; <name> is a wrapper that launches
# them through the bundled glibc-2.38 loader (see below).  This is what makes
# binaries built on glibc 2.38 run on an older target (e.g. 2.28-2.32): the
# system loader cannot satisfy DT_VERNEED entries like GLIBC_2.34/2.38, so we
# supply a matching loader + libc instead of trying to patch symbol versions.
for b in gulp siesta; do
    [ -x "$TOOL_BIN_DIR/$b" ] || die "missing tool binary: $TOOL_BIN_DIR/$b"
    cp -a "$TOOL_BIN_DIR/$b" "$STAGE/bin/$b.bin"
done
for b in orterun orted; do
    [ -x "$OPENMPI_DIR/bin/$b" ] || die "missing OpenMPI binary: $OPENMPI_DIR/bin/$b"
    cp -a "$OPENMPI_DIR/bin/$b" "$STAGE/bin/$b.bin"
done
ln -sf orterun "$STAGE/bin/mpirun"
ln -sf orterun "$STAGE/bin/mpiexec"
ln -sf orterun.bin "$STAGE/bin/mpirun.bin"
ln -sf orterun.bin "$STAGE/bin/mpiexec.bin"

# OPAL_PREFIX points at gpevo-mpi/; singleton MPI_Init looks for its daemon at
# <prefix>/bin/orted, so expose the wrappers there too.  Wrappers resolve the
# symlink before computing paths, so they still find ../gpevo-mpi/lib.
mkdir -p "$MPI_PREFIX/bin"
for b in gulp siesta orterun orted mpirun mpiexec; do
    ln -sf "../../bin/$b" "$MPI_PREFIX/bin/$b"
done

# Copy the four MPI shared libs (soname symlinks + real versioned targets).
# Copy the whole set (soname links + versioned targets + libmca_common_*
# used by the MCA plugins) — only ~5 MB, and avoids chasing individual libs.
ls "$OPENMPI_DIR"/lib/*.so* >/dev/null 2>&1 || die "missing MPI libs in $OPENMPI_DIR/lib"
cp -a "$OPENMPI_DIR"/lib/*.so* "$LIBDIR/"

# Bundled glibc 2.38 dynamic loader + core libs.  The wrapper scripts below
# invoke ld-linux directly with --library-path, so the old system libc is
# never used to resolve GLIBC_2.34/2.38 symbols.  libpthread/libdl are the
# (empty) 2.34+ compatibility stubs, copied in case a binary has DT_NEEDED.
GLIBC_SYSLIB="${GLIBC_SYSLIB:-/lib/x86_64-linux-gnu}"
for n in ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libpthread.so.0 libdl.so.2; do
    [ -e "$GLIBC_SYSLIB/$n" ] || die "missing glibc file: $GLIBC_SYSLIB/$n"
    cp -a "$GLIBC_SYSLIB/$n" "$LIBDIR/$n"
done

# Fortran/math runtime from the build machine.  The target's older copies of
# these lack GLIBC_2.35 version nodes, so siesta.bin fails with
# "libmvec.so.1: version GLIBC_2.35 not found" even though libc is bundled.
# Copy soname links together with their versioned real targets.
for n in libmvec.so.1 libgfortran.so.5 libgcc_s.so.1; do
    src="$GLIBC_SYSLIB/$n"
    [ -e "$src" ] || die "missing math lib: $src"
    cp -a "$src" "$LIBDIR/$n"
    target="$(readlink "$src" || true)"
    [ -n "$target" ] && cp -a "$GLIBC_SYSLIB/$target" "$LIBDIR/$target"
done

# OpenMPI's runtime data (help files, MCA param sets).  Without it MPI errors
# out with "couldn't open help file .../help-opal-runtime.txt".  OPAL_PREFIX
# (set in env.sh and the wrappers) points MPI at this directory.
mkdir -p "$MPI_PREFIX/share"
for d in openmpi pmix; do
    [ -d "$OPENMPI_DIR/share/$d" ] || die "missing OpenMPI share dir: $OPENMPI_DIR/share/$d"
    cp -a "$OPENMPI_DIR/share/$d" "$MPI_PREFIX/share/$d"
done

# MCA plugins (component .so files).  Once OPAL_PREFIX points MPI at this
# add-on, it looks for components under <prefix>/lib/openmpi and
# <prefix>/lib/pmix; without them MPI_Init fails with e.g.
# "opal_shmem_base_select failed" or "no-plugins".
for d in openmpi pmix; do
    mkdir -p "$LIBDIR/$d"
    cp -a "$OPENMPI_DIR"/lib/$d/*.so "$LIBDIR/$d/" \
        || die "missing OpenMPI plugins: $OPENMPI_DIR/lib/$d/*.so"
done

# Compatibility links at the add-on root.  A stale OPAL_PREFIX=<root> left by
# an older env.sh would otherwise make MPI look for help files and plugins at
# <root>/share|lib/openmpi; these links make that work too.  They are ONLY
# subdirectories (no libc.so.6), so conda Python's RPATH=$ORIGIN/../lib stays
# safe — it only sees an empty lib dir plus these plugin symlinks.
mkdir -p "$STAGE/share" "$STAGE/lib"
for d in openmpi pmix; do
    ln -sfn "gpevo-mpi/share/$d" "$STAGE/share/$d"
    ln -sfn "gpevo-mpi/lib/$d" "$STAGE/lib/$d"
done

# <name> -> wrapper around <name>.bin.  Derive the .bin name from argv[0] so
# the mpirun/mpiexec symlinks keep working (they resolve to orterun.bin).
for b in gulp siesta orterun orted; do
    cat > "$STAGE/bin/$b" <<EOF
#!/bin/sh
# Run the bundled ELF through its own glibc loader: the target's system libc
# may be too old (GLIBC_2.34/2.38 not found).  --library-path replaces the
# loader search path, so all bundled libs live in ../gpevo-mpi/lib (glibc,
# MPI and the Fortran/math runtime); none come from the target's older system
# lib and none sit in <root>/lib where conda's Python RPATH would find them.
# Use /bin/sh (dash): unlike bash it does not link libtinfo, so an unversioned
# libtinfo.so.6 sitting on LD_LIBRARY_PATH cannot produce a warning here.
HERE="\$(cd "\$(dirname "\$(readlink -f "\$0" 2>/dev/null || echo "\$0")")" && pwd)"
# Let OpenMPI find its bundled share/openmpi even if env.sh was not sourced.
export OPAL_PREFIX="\$HERE/../gpevo-mpi"
exec "\$HERE/../gpevo-mpi/lib/ld-linux-x86-64.so.2" \
    --library-path "\$HERE/../gpevo-mpi/lib" \
    "\$HERE/\${0##*/}.bin" "\$@"
EOF
    chmod 755 "$STAGE/bin/$b"
done

cat > "$STAGE/env.sh" <<'EOF'
#!/bin/bash
# Source this file to put the bundled GULP + SIESTA + OpenMPI on PATH.
# Usage:  source <tools-addon>/env.sh
#   or:   source <tools-addon>/env.sh /path/to/main-gpevo-env   (also add gpevo)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Do NOT add the bundled lib dir to LD_LIBRARY_PATH: it holds glibc-2.38
# libc.so.6, and every later program would be loaded through the OLD system
# ld-linux -> "GLIBC_2.35 not found" even for /usr/bin/env.  All bundled libs
# live under $HERE/gpevo-mpi/lib (not <root>/lib), so conda's Python RPATH
# $ORIGIN/../lib never sees them either.  Wrappers pass --library-path and
# MPI uses OPAL_PREFIX; neither needs LD_LIBRARY_PATH.  A shell that sourced
# an OLD env.sh may still carry stale paths, so scrub those here.
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    _gpevo_clean=""
    _gpevo_ifs="$IFS"; IFS=:
    for _gpevo_p in $LD_LIBRARY_PATH; do
        case "$_gpevo_p" in
            "$HERE/lib"|"$HERE/lib/"|"$HERE/bin/../lib"|"$HERE/bin/../lib/"|\
            "$HERE/gpevo-mpi/lib"|"$HERE/gpevo-mpi/lib/"|\
            "$HERE/bin/../gpevo-mpi/lib"|"$HERE/bin/../gpevo-mpi/lib/") ;;
            *) [ -z "$_gpevo_clean" ] && _gpevo_clean="$_gpevo_p" \
               || _gpevo_clean="$_gpevo_clean:$_gpevo_p" ;;
        esac
    done
    IFS="$_gpevo_ifs"
    if [ -n "$_gpevo_clean" ]; then
        export LD_LIBRARY_PATH="$_gpevo_clean"
    else
        unset LD_LIBRARY_PATH
    fi
    unset _gpevo_clean _gpevo_p _gpevo_ifs
fi
export OPAL_PREFIX="$HERE/gpevo-mpi"
export PATH="$HERE/bin${PATH:+:$PATH}"
if [ -n "$1" ] && [ -x "$1/bin/python" ]; then
    export PATH="$1/bin:$PATH"
fi
EOF
chmod 644 "$STAGE/env.sh"

cat > "$STAGE/README.md" <<'EOF'
# GULP 6.0 + SIESTA 4.1-b4 offline add-on (Linux x86-64)

The binaries were built against glibc 2.38 and need GLIBC_2.34/2.38 symbols
that an older target (e.g. 2.28-2.32) cannot supply.  This add-on ships the
matching glibc loader + libc/libm, and `bin/gulp` etc. are wrappers that start
the real ELF (`<name>.bin`) through that loader.  No patchelf, no recompile,
no system OpenMPI install on the target.  The bundled loader is invoked with
`--library-path <addon>/gpevo-mpi/lib`, so it never falls back to the old
system libc.  All bundled libs live under `gpevo-mpi/lib`, NOT `<addon>/lib`:
conda's `bin/python` has RPATH `$ORIGIN/../lib` and would otherwise load the
bundled 2.38 libc through the old system loader, breaking Python itself.

## Contents

- bin/gulp, bin/siesta — wrappers; real ELFs are bin/gulp.bin, bin/siesta.bin
- bin/mpirun, bin/mpiexec, bin/orted, bin/orterun — wrappers + matching *.bin
- gpevo-mpi/lib/ld-linux-x86-64.so.2, libc.so.6, libm.so.6 (+ libpthread/libdl)
- gpevo-mpi/lib/libmvec.so.1, libgfortran.so.5, libgcc_s.so.1 — build-machine
  copies; the target's older ones lack GLIBC_2.35 symbols
- gpevo-mpi/lib/libmpi*.so, libopen-*.so — all OpenMPI shared libs
- gpevo-mpi/share/openmpi/, share/pmix/ — help/param files; via OPAL_PREFIX
- gpevo-mpi/lib/openmpi/*.so, lib/pmix/*.so — MCA plugins (without these,
  MPI_Init fails with "opal_shmem_base_select failed" or "no-plugins")
- env.sh — sets PATH and OPAL_PREFIX; scrubs stale bundle paths from
  LD_LIBRARY_PATH but never adds the bundled lib dir to it

## Deploy (with the main gpevo env)

    mkdir -p ~/apps/gpevo ~/apps/gpevo-tools
    tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo
    cd ~/apps/gpevo && ./bin/python bin/conda-unpack   # required once
    tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools
    source ~/apps/gpevo-tools/env.sh ~/apps/gpevo

The two packages may be unpacked into ONE directory (no file name collisions);
the single `gpevo-offline-all-py312.tar.gz` does exactly that.  Bundled libs
are under `gpevo-mpi/lib`, so neither unrelated programs (via LD_LIBRARY_PATH)
nor conda's Python (via its RPATH) can pick up the bundled 2.38 libc.
If a shell sourced an old env.sh and still has our lib dir on LD_LIBRARY_PATH,
the new env.sh removes it; otherwise `unset LD_LIBRARY_PATH` manually.
SIESTA's .psf pseudopotentials are NOT bundled: copy the ones your calculation
uses into each run directory's Specific/ folder.

Target machine: x86_64 Linux, kernel >= 3.2 (ELF requirement of the build
machine).  glibc/Fortran/math libs and MPI runtime data are all bundled, so
an older system libc is fine.  Do NOT LD_PRELOAD or otherwise force the
system libc on these wrappers.
EOF

tar czf "$TOOLS_TAR" -C "$STAGE" .
chmod 644 "$TOOLS_TAR"

# ── 3b. combined single-directory bundle ────────────────────────────────
# The two tars have zero overlapping paths (verified), so they can be merged
# into one directory.  Reuse their packed contents (not the live env) so the
# conda-pack rewriting is preserved, then re-tar once.
log "Building combined bundle -> $ALL_TAR"
tar xzf "$MAIN_TAR" -C "$MERGE" || die "combined: could not unpack $MAIN_TAR"
tar xzf "$TOOLS_TAR" -C "$MERGE" || die "combined: could not unpack $TOOLS_TAR"
tar czf "$ALL_TAR" -C "$MERGE" . || die "combined: tar failed"
chmod 644 "$ALL_TAR"

# ── 4. summary ───────────────────────────────────────────────────────────
log "Done"
ls -lh "$MAIN_TAR" "$TOOLS_TAR" "$ALL_TAR"
echo
echo "Deploy on the target machine (no root needed) - pick ONE of these:"
echo "  [A] two packages (separate dirs):"
echo "    mkdir -p ~/apps/gpevo ~/apps/gpevo-tools"
echo "    tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo"
echo "    cd ~/apps/gpevo && ./bin/python bin/conda-unpack"
echo "    tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools"
echo "    source ~/apps/gpevo-tools/env.sh ~/apps/gpevo"
echo "  [B] single combined package (one dir; env.sh second arg optional):"
echo "    mkdir -p ~/apps/gpevo && tar xzf gpevo-offline-all-py312.tar.gz -C ~/apps/gpevo"
echo "    cd ~/apps/gpevo && ./bin/python bin/conda-unpack"
echo "    source ~/apps/gpevo/env.sh"
echo
echo "Remember: add 'gpbackend : sklearn' to every INPUT.txt (no torch in this bundle)."
