#!/bin/bash
# Builds the HIP backend: flashsfm/libflashsfm_hip.so (select with FLASHSFM_BACKEND=hip or FLASHSFM_LIB).
set -euo pipefail
cd "$(dirname "$0")"
HIPCC=${HIPCC:-hipcc}
HIP_ARCH=${HIP_ARCH:-gfx1103}
BUILD=${BUILD_DIR:-build/hip}
mkdir -p "$BUILD"
pids=()
for f in csrc/*.cu; do
  o="$BUILD/$(basename "$f" .cu).o"
  $HIPCC -O3 -std=c++17 -ffast-math --offload-arch="$HIP_ARCH" -DUSE_HIP \
    -fPIC -Wno-unused-command-line-argument -c "$f" -o "$o" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
g++ -O3 -march=native -ffast-math -fopenmp-simd -std=c++17 -fPIC -c csrc/ra.cpp -o "$BUILD/ra.o"
$HIPCC -shared "$BUILD"/*.o --offload-arch="$HIP_ARCH" -o flashsfm/libflashsfm_hip.so
