#!/usr/bin/env bash
# install.sh — one-shot bootstrap for the DeepSeek-V4.1-Flash-1214 hot_iq lane.
#
# Debian (11/12) assumed. Run as a user with sudo, on a host with 8x V100:
#
#   curl -fsSL https://raw.githubusercontent.com/icek00b/1cat-deepseek4.1flash-1214-hotiq-uncensored/master/install.sh | bash
#
# or, to keep a copy of the script:
#
#   curl -fsSLO https://raw.githubusercontent.com/icek00b/1cat-deepseek4.1flash-1214-hotiq-uncensored/master/install.sh
#   bash install.sh [TARGET_DIR]
#
# What it does: installs Debian prerequisites (git, curl, Python 3.12, CUDA 12.8
# toolkit, gcc-14), clones this repository and the 1Cat-vLLM engine source, applies
# the lane's patch series, creates the build/run folders, makes a Python 3.12 venv,
# installs the pinned requirements, builds the vLLM wheel (1-3 h), installs it,
# overlays the lane's `vllm/` tree and builds the extension kernels.
# The model package (weights) is NOT downloaded.
set -euo pipefail

REPO_URL="https://github.com/icek00b/1cat-deepseek4.1flash-1214-hotiq-uncensored.git"
ENGINE_URL="https://github.com/1CatAI/1Cat-vLLM"
ENGINE_COMMIT="899e9ed33"
TARGET="${1:-$PWD/1cat-deepseek4.1flash-1214-hotiq-uncensored}"
VENV="$TARGET/engine/venv"
PY="$VENV/bin/python"
MAX_JOBS="${MAX_JOBS:-$(nproc)}"
export MAX_JOBS

log() { printf '\n\033[1;35m==> %s\033[0m\n' "$*"; }

# --- 1. Debian prerequisites -------------------------------------------------
log "Installing Debian prerequisites (sudo)"
sudo apt-get update
sudo apt-get install -y git curl wget ca-certificates build-essential \
  python3.12 python3.12-venv python3.12-dev \
  gcc-14 g++-14 ninja-build pkg-config rsync

# CUDA 12.8 toolkit (skip if already present)
if [ ! -d "${CUDA_HOME:-/usr/local/cuda-12.8}" ]; then
  log "Installing CUDA 12.8 toolkit (NVIDIA Debian repo)"
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb && rm -f cuda-keyring_1.1-1_all.deb
  sudo apt-get update
  sudo apt-get install -y cuda-toolkit-12-8
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export CC=gcc-14 CXX=g++-14
export TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70
export VLLM_TARGET_DEVICE=cuda NVCC_THREADS=1
export VLLM_VERSION_OVERRIDE=1.5.2.dev1277+ds41v100.pp2tp4

# --- 2. Clone this repository --------------------------------------------------
log "Cloning the lane repository into $TARGET"
[ -d "$TARGET" ] || git clone "$REPO_URL" "$TARGET"
cd "$TARGET"

# --- 3. Required folders ---------------------------------------------------------
log "Creating build and run folders"
mkdir -p engine/venv engine/build wheel \
         run/cache/triton run/logs

# --- 4. Engine source: 1Cat-vLLM + the lane's patch series ------------------------
log "Cloning 1Cat-vLLM engine source"
[ -d engine/src/vllm/.git ] || {
  git clone "$ENGINE_URL" engine/src/vllm
  git -C engine/src/vllm checkout "$ENGINE_COMMIT"
}

log "Applying the lane's patch series (patches/README.md order)"
SRC=engine/src/vllm
apply() { patch -p1 -d "$SRC" < "patches/$1"; }
apply deepseek_v41_engram_io.patch
apply gguf_moe.patch
apply gguf_loader.patch
apply 1214_gguf_adapters_deepseek_v41.patch
apply 1214_models_deepseek_v41_model.patch
apply 1214_deepseek_v41_engram_io.patch
apply 1214_gguf_loader.patch
apply car_custom_all_reduce.patch
apply pr_50843.diff
apply pr_64897.diff
apply pr_55954.diff
apply pr_52645.diff

# --- 5. venv + pinned requirements -------------------------------------------------
log "Creating Python 3.12 venv and installing requirements"
python3.12 -m venv "$VENV"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements/requirements-venv.txt
"$PY" -m pip install 'setuptools>=77.0.3,<81' 'setuptools-scm>=8' \
  'setuptools-rust>=1.9' 'patchelf>=0.19.1' 'cmake>=3.26.1' \
  ninja packaging wheel build jinja2 regex

# --- 6. Build and install the wheel --------------------------------------------------
log "Building the vLLM wheel (MAX_JOBS=$MAX_JOBS; this takes 1-3 h)"
"$PY" -m build --wheel --no-isolation --outdir "$TARGET/wheel" "$SRC"
WHEEL=$(ls "$TARGET"/wheel/*.whl | head -n 1)

log "Installing the wheel"
"$PY" -m pip install --no-deps --force-reinstall "$WHEEL"
"$PY" -m pip install "$WHEEL"

# --- 7. Overlay the lane's vllm/ tree --------------------------------------------------
log "Overlaying the lane's vllm/ tree over the installed package"
SP=$("$PY" -c 'import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
rsync -a --exclude='*.orig' "$TARGET/vllm/" "$SP/vllm/"

# --- 8. Extension kernels ----------------------------------------------------------------
log "Building extension kernels"
for k in v41k v41idx v41pidx; do
  (cd "engine/src/benchmarks/deepseek_v41/$k" && TORCH_CUDA_ARCH_LIST=7.0 "$PY" build.py)
done
(cd engine/kernels/prefill-rb4 && \
  CUDA_HOME="$CUDA_HOME" CUDA_VISIBLE_DEVICES= TORCH_CUDA_ARCH_LIST=7.0 \
  "$PY" -I build_qpn_rb4.py && \
  cp build/nvfp4_8r_qpn_rb.so "$SP/vllm/model_executor/layers/fused_moe/experts/v41qpnrb4.so")

log "Done. Next steps:"
echo "  1. Assemble the model package PKG (README §2) — weights are not downloaded."
echo "  2. LANE=$TARGET; source run/env.sh"
echo "  3. Launch with run/run_serve.sh — see README §4."
