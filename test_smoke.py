#!/usr/bin/env python3
"""Smoke test for libqtc_idle.so (pm_api.h surface).

Loads the library with dlopen, checks start/pause/args behaviour and the
§3 pm_alloc table. No pool: with no server listening, the worker must
retry and pm_pause must still drain cleanly (mirrors no_pool in
test_pm_lib.py). Run from ~/qhash-idle with build/libqtc_idle.so present.
"""
import ctypes, mmap, os, sys, time

BIG, SMALL = 512 << 20, 256 << 20
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "build", "libqtc_idle.so"))
lib.pm_start_ex.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
lib.pm_start_ex.restype = ctypes.c_int
lib.pm_start.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_uint64]
lib.pm_start.restype = ctypes.c_int
lib.pm_pause.argtypes = [ctypes.c_int]
lib.pm_pause.restype = ctypes.c_int
lib.pm_alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
lib.pm_alloc.restype = ctypes.c_int  # hipError_t

mem = mmap.mmap(-1, 4 * BIG + SMALL, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
base = ctypes.addressof(ctypes.c_char.from_buffer(mem))
big = (ctypes.c_uint64 * 4)(*[base + i * BIG for i in range(4)])
small = base + 4 * BIG

def check(cond, what):
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        sys.exit(1)

# 1. Bad args start nothing.
check(lib.pm_start_ex(big, small, SMALL, b"log_level=bogus") == -1, "bad log_level refused")

# 2. Valid start spawns the worker and returns 0 (no pool listening here).
check(lib.pm_start_ex(big, small, SMALL, b"host=127.0.0.1 port=1 log_level=status worker=smoke") == 0,
      "valid start returns 0")
time.sleep(1.0)

# 3. Pause drains.
t0 = time.perf_counter()
check(lib.pm_pause(10000) == 0, "pause drains")
print(f"     pause took {(time.perf_counter() - t0) * 1e3:.0f} ms")

# 4. Restart with the same args succeeds; changed args are refused.
check(lib.pm_start_ex(big, small, SMALL, b"host=127.0.0.1 port=1 log_level=status worker=smoke") == 0,
      "restart with same args succeeds")
check(lib.pm_pause(10000) == 0, "pause after restart")
check(lib.pm_start_ex(big, small, SMALL, b"host=127.0.0.1 port=2 log_level=status worker=smoke") == -1,
      "changed args refused")
check(lib.pm_start_ex(big, small, SMALL, b"host=127.0.0.1 port=1 log_level=status worker=smoke") == 0,
      "original args accepted again")
check(lib.pm_pause(10000) == 0, "final pause")

# 5. pm_alloc §3 table: exactly-512-MiB requests take big slots in order.
#    (g_nbig/g_small_used are process-global, so this runs last.)
out = ctypes.c_void_p()
check(lib.pm_alloc(ctypes.byref(out), BIG) == 0 and out.value == base, "big slot 0")
check(lib.pm_alloc(ctypes.byref(out), BIG) == 0 and out.value == base + BIG, "big slot 1")
# Small-pool bumping, 256-byte aligned. Requests <64 KiB go to hipMalloc
# (native), so use 100 KiB here. The worker already carved its angle-table
# buffers from `small`, so the bump pointer may have moved: only alignment
# and monotonicity are checkable.
check(lib.pm_alloc(ctypes.byref(out), 100 * 1024) == 0 and out.value % 256 == 0 and small <= out.value < small + SMALL,
      "small bump 256-aligned inside pool")
first_small = out.value
check(lib.pm_alloc(ctypes.byref(out), 100 * 1024) == 0 and out.value == first_small + 102400,
      "small bump 256-aligned (100 KiB)")
print("ALL SMOKE CHECKS PASSED")
