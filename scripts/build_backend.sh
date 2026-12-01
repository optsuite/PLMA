#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../src/backend"

compiler=${CUDA_NVCC:-nvcc}
read -r -a architectures <<< "${CUDA_ARCHS:-75 80 86 90}"
flags=()
for arch in "${architectures[@]}"; do
    flags+=(-gencode "arch=compute_${arch},code=sm_${arch}")
done
# Include PTX for driver compilation on newer GPUs.
arch=${architectures[${#architectures[@]}-1]}
flags+=(-gencode "arch=compute_${arch},code=compute_${arch}")

for backend in batch single; do
    "$compiler" -O3 -std=c++17 -Xcompiler -fPIC -shared \
        "${flags[@]}" "$backend/solver.cu" -o "$backend/solver.so"
done
