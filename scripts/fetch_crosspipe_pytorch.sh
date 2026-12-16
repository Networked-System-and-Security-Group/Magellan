#!/usr/bin/env bash
# Fetch SPCL CrossPipe and its optional latency/bandwidth-injection PyTorch fork.
# Refer to https://github.com/spcl/crosspipe for NGC container build details.
set -euo pipefail

TARGET_DIR="${1:-./third_party}"
mkdir -p "${TARGET_DIR}"

if [ ! -d "${TARGET_DIR}/crosspipe" ]; then
  echo "[MAGELLAN] Cloning SPCL CrossPipe reference repo into ${TARGET_DIR}/crosspipe ..."
  git clone --depth 1 https://github.com/spcl/crosspipe.git "${TARGET_DIR}/crosspipe"
else
  echo "[MAGELLAN] ${TARGET_DIR}/crosspipe already exists; skipping clone."
fi

if [ ! -d "${TARGET_DIR}/crosspipe-pytorch" ]; then
  echo "[MAGELLAN] Cloning CrossPipe modified PyTorch (branch lat_bw_inject_2410) into ${TARGET_DIR}/crosspipe-pytorch ..."
  git clone --depth 1 --branch lat_bw_inject_2410 https://github.com/C-TC/pytorch.git "${TARGET_DIR}/crosspipe-pytorch"
else
  echo "[MAGELLAN] ${TARGET_DIR}/crosspipe-pytorch already exists; skipping clone."
fi

echo "[MAGELLAN] Done."
echo "Note: Standard PyTorch works out of the box for real multi-DC runs, zero-delay validation, and CPU simulation."
echo "Custom PyTorch is only needed on GPU clusters when injecting synthetic WAN delays (--cdc_latency_bandwidth_delay_as_F_stage > 0)."
