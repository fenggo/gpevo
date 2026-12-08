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
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/bin" "$STAGE/lib"

for b in gulp siesta; do
    [ -x "$TOOL_BIN_DIR/$b" ] || die "missing tool binary: $TOOL_BIN_DIR/$b"
    cp -a "$TOOL_BIN_DIR/$b" "$STAGE/bin/$b"
done
for b in orterun orted; do
    [ -x "$OPENMPI_DIR/bin/$b" ] || die "missing OpenMPI binary: $OPENMPI_DIR/bin/$b"
    cp -a "$OPENMPI_DIR/bin/$b" "$STAGE/bin/$b"
done
ln -sf orterun "$STAGE/bin/mpirun"
ln -sf orterun "$STAGE/bin/mpiexec"

# Copy the four MPI shared libs (soname symlinks + real versioned targets).
for n in libmpi.so.40 libmpi_mpifh.so.40 libopen-pal.so.40 libopen-rte.so.40; do
    src="$OPENMPI_DIR/lib/$n"
    [ -e "$src" ] || die "missing MPI lib: $src"
    cp -a "$src" "$STAGE/lib/$n"
    target="$(readlink "$src" || true)"
    [ -n "$target" ] && cp -a "$OPENMPI_DIR/lib/$target" "$STAGE/lib/$target"
done

cat > "$STAGE/env.sh" <<'EOF'
#!/bin/bash
# Source this file to put the bundled GULP + SIESTA + OpenMPI on PATH.
# Usage:  source <tools-addon>/env.sh
#   or:   source <tools-addon>/env.sh /path/to/main-gpevo-env   (also add gpevo)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$HERE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$HERE/bin${PATH:+:$PATH}"
if [ -n "$1" ] && [ -x "$1/bin/python" ]; then
    export PATH="$1/bin:$PATH"
fi
EOF
chmod 644 "$STAGE/env.sh"

cat > "$STAGE/README.md" <<'EOF'
# GULP 6.0 + SIESTA 4.1-b4 offline add-on (Linux x86-64)

Both binaries carry a hard-coded RUNPATH to the build machine's OpenMPI.
This add-on ships the 4 MPI shared libraries so LD_LIBRARY_PATH overrides it —
no patchelf, no recompile, no system OpenMPI install on the target machine.

## Contents

- bin/gulp, bin/siesta
- bin/mpirun, bin/mpiexec, bin/orted, bin/orterun (only for parallel runs)
- lib/libmpi.so.40, libmpi_mpifh.so.40, libopen-rte.so.40, libopen-pal.so.40
- env.sh — sets PATH and LD_LIBRARY_PATH

## Deploy (with the main gpevo env)

    mkdir -p ~/apps/gpevo ~/apps/gpevo-tools
    tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo
    cd ~/apps/gpevo && ./bin/python bin/conda-unpack   # required once
    tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools
    source ~/apps/gpevo-tools/env.sh ~/apps/gpevo

The two packages MUST be unpacked into different directories (both have bin/).
SIESTA's .psf pseudopotentials are NOT bundled: copy the ones your calculation
uses into each run directory's Specific/ folder.

Target machine: x86_64 Linux, glibc >= 2.17, with libgfortran.so.5,
libmvec.so.1 and libgcc_s.so.1 available.
EOF

tar czf "$TOOLS_TAR" -C "$STAGE" .
chmod 644 "$TOOLS_TAR"

# ── 4. summary ───────────────────────────────────────────────────────────
log "Done"
ls -lh "$MAIN_TAR" "$TOOLS_TAR"
echo
echo "Deploy on the target machine (no root needed):"
echo "  mkdir -p ~/apps/gpevo ~/apps/gpevo-tools"
echo "  tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo"
echo "  cd ~/apps/gpevo && ./bin/python bin/conda-unpack"
echo "  tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools"
echo "  source ~/apps/gpevo-tools/env.sh ~/apps/gpevo"
echo
echo "Remember: add 'gpbackend : sklearn' to every INPUT.txt (no torch in this bundle)."
