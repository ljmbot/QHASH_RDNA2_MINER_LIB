#!/usr/bin/env bash
# Build libqtc_idle.so (QTC idle-miner library, pm_api.h surface).
# Requires: ROCm HIP toolchain (hipcc), OpenCL headers, zlib.
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

# The kernel source is read at runtime from this file (relative to the
# process CWD). The kernel ships in this repo, so build.sh no longer
# fetches it. QTC_KERNEL_SOURCE bakes an absolute path in instead.
if [[ -n "${QTC_KERNEL_SOURCE:-}" ]]; then
    EXTRA=(-DQTC_KERNEL_SOURCE="\"$QTC_KERNEL_SOURCE\"")
else
    EXTRA=()
fi
# Same for the Poseidon2 (Unmineable) kernel: bake an absolute default
# so the worker finds it regardless of the engine's cwd.
if [[ -n "${QTC_POSEIDON_KERNEL:-}" ]]; then
    EXTRA+=(-DQTC_POSEIDON_KERNEL="\"$QTC_POSEIDON_KERNEL\"")
fi

hipcc -O2 -shared -fPIC -I. -I/opt/rocm/include \
      -D__HIP_PLATFORM_AMD__ \
      -o build/libqtc_idle.so qtc_idle.c \
      "${EXTRA[@]}" \
      -lamdhip64 -lOpenCL -lpthread -lz -lrt -lm

# Test helpers (plain C, no GPU).
gcc -O2 -Wall -Wextra -o build/test_cpu_verify test_cpu_verify.c qhash_cpu_verify.c -lm
gcc -O2 -Wall -Wextra -o build/find_winner find_winner.c qhash_cpu_verify.c -lm
gcc -O2 -Wall -Wextra -o build/check_nonce check_nonce.c qhash_cpu_verify.c -lm
gcc -O2 -Wall -Wextra -o build/test_diag test_diag.c -lm

echo "Built: $(pwd)/build/libqtc_idle.so"
nm -D build/libqtc_idle.so | grep -E ' T (pm_start|pm_pause|pm_start_ex|pm_gpu_enter|pm_gpu_leave|pm_wait_resume|pm_exit|pm_want_pause|pm_alloc|pm_gpu_reenter)'
