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
# Layout is deliberately the one that was verified working on the target:
#   <addon>/bin  <addon>/lib  <addon>/share  <addon>/env.sh
# with OPAL_PREFIX = <addon>.  Keeping bundled libc out of the *main env's*
# lib/ is achieved by NOT merging the two packages into one directory; the
# combined tar below carries them as two sibling subdirectories instead.
log "Building tools add-on"
STAGE="$(mktemp -d)"
MERGE="$(mktemp -d)"   # staging for the combined two-subdir bundle
trap 'rm -rf "$STAGE" "$MERGE"' EXIT
# glibc/math libs go in a SEPARATE dir, not <addon>/lib: OpenMPI derives its
# libdir from OPAL_PREFIX and injects "<addon>/lib" into every child process's
# LD_LIBRARY_PATH.  A glibc-2.38 libc.so.6 sitting there would then be loaded
# by the target's OLD /bin/sh -> "GLIBC_2.35 not found" for every subprocess.
GLIBCLIB="$STAGE/glibc-lib"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/share" "$GLIBCLIB"

# The real ELFs are stored as <name>.bin; <name> is a wrapper that launches
# them through the bundled glibc-2.38 loader.  This makes binaries built on
# glibc 2.38 run on an older target (e.g. 2.28-2.32), where the system loader
# cannot satisfy DT_VERNEED entries like GLIBC_2.34/2.38.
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

# All OpenMPI shared libs (soname links + versioned targets + libmca_common_*
# used by the MCA plugins) — only ~5 MB.
ls "$OPENMPI_DIR"/lib/*.so* >/dev/null 2>&1 || die "missing MPI libs in $OPENMPI_DIR/lib"
cp -a "$OPENMPI_DIR"/lib/*.so* "$STAGE/lib/"

# Bundled glibc 2.38 dynamic loader + core libs, and the Fortran/math runtime
# the target's older copies lack (GLIBC_2.35 nodes).  All in glibc-lib/ so
# MPI's child LD_LIBRARY_PATH injection never sees a libc.
GLIBC_SYSLIB="${GLIBC_SYSLIB:-/lib/x86_64-linux-gnu}"
for n in ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libpthread.so.0 libdl.so.2 \
         libmvec.so.1 libgfortran.so.5 libgcc_s.so.1; do
    src="$GLIBC_SYSLIB/$n"
    [ -e "$src" ] || die "missing glibc/math file: $src"
    cp -a "$src" "$GLIBCLIB/$n"
    target="$(readlink "$src" || true)"
    [ -n "$target" ] && cp -a "$GLIBC_SYSLIB/$target" "$GLIBCLIB/$target"
done

# OpenMPI runtime data (help files, MCA param sets) and MCA plugins.  Without
# these, MPI_Init fails with "help-opal-runtime.txt: No such file",
# "opal_shmem_base_select failed" or "no-plugins".
for d in openmpi pmix; do
    [ -d "$OPENMPI_DIR/share/$d" ] || die "missing OpenMPI share dir: $OPENMPI_DIR/share/$d"
    cp -a "$OPENMPI_DIR/share/$d" "$STAGE/share/$d"
    mkdir -p "$STAGE/lib/$d"
    cp -a "$OPENMPI_DIR"/lib/$d/*.so "$STAGE/lib/$d/" \
        || die "missing OpenMPI plugins: $OPENMPI_DIR/lib/$d/*.so"
done

# <name> -> wrapper around <name>.bin.  Derive the .bin name from argv[0] so
# the mpirun/mpiexec symlinks keep working (they resolve to orterun.bin).
for b in gulp siesta orterun orted; do
    cat > "$STAGE/bin/$b" <<EOF
#!/bin/sh
# Run the bundled ELF through its own glibc loader.  --library-path lists
# glibc-lib first (glibc + Fortran/math) then lib (OpenMPI).  MPI injects only
# ../lib into child LD_LIBRARY_PATH, so children never see the bundled libc.
# /bin/sh is dash, which does not link libtinfo (unlike bash).
HERE="\$(cd "\$(dirname "\$(readlink -f "\$0" 2>/dev/null || echo "\$0")")" && pwd)"
export OPAL_PREFIX="\$HERE/.."
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
exec "\$HERE/../glibc-lib/ld-linux-x86-64.so.2" \
    --library-path "\$HERE/../glibc-lib:\$HERE/../lib" \
    "\$HERE/\${0##*/}.bin" "\$@"
EOF
    chmod 755 "$STAGE/bin/$b"
done

cat > "$STAGE/env.sh" <<'EOF'
#!/bin/bash
# Source this file to put the bundled GULP + SIESTA + OpenMPI on PATH.
# Usage:  source <tools-addon>/env.sh /path/to/main-gpevo-env
# The second argument is required to put gpevo's bin/ on PATH.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Never add our lib dirs to LD_LIBRARY_PATH: glibc-lib holds glibc-2.38
# libc.so.6 and would be loaded through the target's OLD system loader by
# every program (MPI also injects $HERE/lib into child LD_LIBRARY_PATH, which
# is why libc must NOT live there).  Wrappers pass --library-path themselves;
# conda's Python uses RPATH.  Scrub stale entries as a safety net.
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    _gpevo_clean=""
    _gpevo_ifs="$IFS"; IFS=:
    for _gpevo_p in $LD_LIBRARY_PATH; do
        case "$_gpevo_p" in
            "$HERE/lib"|"$HERE/lib/"|"$HERE/bin/../lib"|"$HERE/bin/../lib/"|\
            "$HERE/glibc-lib"|"$HERE/glibc-lib/"|\
            "$HERE/bin/../glibc-lib"|"$HERE/bin/../glibc-lib/") ;;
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
# MPI expects its prefix to be the add-on root (bin/, lib/, share/ all there).
export OPAL_PREFIX="$HERE"
# Containers commonly run as root; OpenMPI otherwise aborts MPI_Init.
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export PATH="$HERE/bin${PATH:+:$PATH}"
if [ -n "$1" ] && [ -x "$1/bin/python" ]; then
    export PATH="$1/bin:$PATH"
fi
EOF
chmod 644 "$STAGE/env.sh"

cat > "$STAGE/README.md" <<'EOF'
# GULP 6.0 + SIESTA 4.1-b4 offline add-on (Linux x86-64)

The binaries were built against glibc 2.38 and need GLIBC_2.34/2.38 symbols
an older target (e.g. 2.28-2.32) cannot supply.  `bin/gulp` etc. are wrappers
that start the real ELF (`<name>.bin`) through the bundled glibc-2.38 loader
using `--library-path <addon>/glibc-lib:<addon>/lib`.  No patchelf, no recompile,
no system OpenMPI install on the target.  glibc/math libs are in a SEPARATE
`glibc-lib/` because OpenMPI injects `<addon>/lib` into every child process's
LD_LIBRARY_PATH; putting libc there would break /bin/sh on an old-glibc host.

## Contents

- bin/gulp, bin/siesta — wrappers; real ELFs are bin/gulp.bin, bin/siesta.bin
- bin/mpirun, bin/mpiexec, bin/orted, bin/orterun — wrappers + matching *.bin
- glibc-lib/ld-linux-x86-64.so.2, libc.so.6, libm.so.6 (+ libpthread/libdl)
- glibc-lib/libmvec.so.1, libgfortran.so.5, libgcc_s.so.1 — build-machine
  copies; the target's older ones lack GLIBC_2.35 symbols
- lib/libmpi*.so, libopen-*.so — all OpenMPI shared libs (no libc here!)
- lib/openmpi/*.so, lib/pmix/*.so — MCA plugins (without these, MPI_Init fails
  with "opal_shmem_base_select failed" or "no-plugins")
- share/openmpi/, share/pmix/ — help/param files; OPAL_PREFIX = <addon>
- env.sh — sets PATH, OPAL_PREFIX and the root-container MPI allowances;
  scrubs stale bundle paths from LD_LIBRARY_PATH but never sets it

## Deploy (separate from the main gpevo env)

    mkdir -p ~/apps/gpevo ~/apps/gpevo-tools
    tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo
    cd ~/apps/gpevo && ./bin/python bin/conda-unpack   # required once
    tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools
    source ~/apps/gpevo-tools/env.sh ~/apps/gpevo

Keep the two packages in SEPARATE directories: the main env's lib/ must not
contain the bundled libc, or conda's `bin/python` (RPATH=$ORIGIN/../lib)
loads it through the old system loader and breaks conda-unpack.  The combined
`gpevo-offline-all-py312.tar.gz` ships them as two sibling directories.
SIESTA's .psf pseudopotentials are NOT bundled: copy the ones your calculation
uses into each run directory's Specific/ folder.

Target machine: x86_64 Linux, kernel >= 3.2.  glibc/Fortran/math libs and MPI
runtime data are all bundled, so an older system libc is fine.  Do NOT
LD_PRELOAD or otherwise force the system libc on these wrappers.
EOF

tar czf "$TOOLS_TAR" -C "$STAGE" .
chmod 644 "$TOOLS_TAR"

# ── 3b. combined bundle: ONE tar, TWO sibling directories ───────────────
# Do NOT merge into one directory: that would put the bundled libc into the
# main env's lib/ and break conda Python's RPATH.  Instead ship gpevo/ and
# gpevo-tools/ side by side and let the deployer source env.sh with the second
# argument pointing at gpevo/.
log "Building combined bundle -> $ALL_TAR"
mkdir -p "$MERGE/gpevo" "$MERGE/gpevo-tools"
tar xzf "$MAIN_TAR" -C "$MERGE/gpevo" || die "combined: could not unpack $MAIN_TAR"
tar xzf "$TOOLS_TAR" -C "$MERGE/gpevo-tools" || die "combined: could not unpack $TOOLS_TAR"
cat > "$MERGE/README.md" <<'EOF'
# GPEvo offline bundle (Python env + GULP/SIESTA tools)

This archive contains two directories; extract it into one install root:

    mkdir -p ~/apps/gpevo-offline
    tar xzf gpevo-offline-all-py312.tar.gz -C ~/apps/gpevo-offline
    cd ~/apps/gpevo-offline/gpevo && ./bin/python bin/conda-unpack
    source ~/apps/gpevo-offline/gpevo-tools/env.sh ~/apps/gpevo-offline/gpevo

- gpevo/        Python 3.12 env (no torch)
- gpevo-tools/  GULP 6.0 + SIESTA 4.1-b4 + OpenMPI, with bundled glibc 2.38
  loader for old-glibc systems

Add `gpbackend : sklearn` to every INPUT.txt.  SIESTA .psf pseudopotentials
are not bundled — put the ones your calculation uses in each run's Specific/.
EOF
tar czf "$ALL_TAR" -C "$MERGE" . || die "combined: tar failed"
chmod 644 "$ALL_TAR"

# ── 4. summary ───────────────────────────────────────────────────────────
log "Done"
ls -lh "$MAIN_TAR" "$TOOLS_TAR" "$ALL_TAR"
echo
echo "Deploy on the target machine (no root needed) - pick ONE of these:"
echo "  [A] two packages:"
echo "    mkdir -p ~/apps/gpevo ~/apps/gpevo-tools"
echo "    tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo"
echo "    cd ~/apps/gpevo && ./bin/python bin/conda-unpack"
echo "    tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools"
echo "    source ~/apps/gpevo-tools/env.sh ~/apps/gpevo"
echo "  [B] single tar with two subdirectories gpevo/ and gpevo-tools/:"
echo "    mkdir -p ~/apps/gpevo-offline"
echo "    tar xzf gpevo-offline-all-py312.tar.gz -C ~/apps/gpevo-offline"
echo "    cd ~/apps/gpevo-offline/gpevo && ./bin/python bin/conda-unpack"
echo "    source ~/apps/gpevo-offline/gpevo-tools/env.sh ~/apps/gpevo-offline/gpevo"
echo
echo "Remember: add 'gpbackend : sklearn' to every INPUT.txt (no torch in this bundle)."
