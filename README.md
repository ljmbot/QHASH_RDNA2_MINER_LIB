# libqtc_idle.so — QTC idle-miner library

A shared library for mining Qubitcoin (QTC) with the QHash algorithm
on the GPU, only while the host engine is idle. It drains cleanly
when the next request arrives. Built for AMD RDNA2 cards (gfx1030 /
gfx1031, RX 6600 / 6700 / 6800 series).

## What's inside

- `qtc_idle.c` — the library. One detached worker thread,
  `pm_start_ex` / `pm_start` / `pm_pause` with the spec's pinning
  rules, the `pm_gpu_enter` / `pm_gpu_leave` / `pm_wait_resume` /
  `pm_exit` / `pm_want_pause` / `pm_gpu_reenter` discipline, and a
  `pm_alloc` that carves from the engine-supplied `big`/`small`
  ranges per spec §3. The worker drives a plain-TCP stratum
  client (`mining.subscribe` → `mining.authorize` →
  `mining.notify` / `mining.set_difficulty` → `mining.submit`),
  with bounded reconnect backoff, network work outside the GPU
  loan.
- `qhash_rdna2_v2.cl` — the QHash search kernel (4-variable
  recurrence, SHA-256 header midstate, 256-work-item groups). Read
  from disk at startup; `QTC_KERNEL_SOURCE` can bake an absolute
  path in at build time.
- `qhash_cpu_verify.c` — the FP64 CPU re-verification the kernel
  contract requires. Candidates from the FP32 GPU filter are
  checked here (full target, zero-byte rule) before any submit.
  Included into `qtc_idle.c` at build time.
- `pm_api.h` — the engine-facing ABI.

## Quick start (Ubuntu)

You need an AMD RX 6600, 6700 or 6800 series card (RDNA2) and ROCm
installed. The build uses `hipcc`, so install the HIP packages from
the ROCm apt repository (see <https://rocm.docs.amd.com>), then:

```
sudo apt update
sudo apt install -y build-essential hipcc ocl-icd-opencl-dev zlib1g-dev python3 python3-numpy
```

`ocl-icd-opencl-dev` provides the OpenCL headers and runtime the
build links against; `hipcc` brings in the HIP toolchain. Clone
this repo and build:

```
git clone https://github.com/ljmbot/QHASH_RDNA2_MINER_LIB.git
cd QHASH_RDNA2_MINER_LIB
./build.sh
```

That produces `build/libqtc_idle.so` plus the `test_cpu_verify`,
`find_winner` and `check_nonce` helpers. Then run the tests:

```
python3 test_smoke.py          # start/pause/args/pm_alloc §3 table
python3 test_strict_pool.py    # fake pool, independent NumPy checker
python3 test_fee.py            # fee window loopback (fake pool)
./build/test_cpu_verify        # 12/12 mainnet vectors
```

## Build

```
./build.sh
```

Produces `build/libqtc_idle.so` plus the `test_cpu_verify`,
`find_winner` and `check_nonce` helpers. Requires the ROCm HIP
toolchain (`hipcc`), OpenCL headers (`/usr/include/CL/cl.h`), and
zlib.

## Test

```
./build.sh
python3 test_smoke.py          # start/pause/args/pm_alloc §3 table
python3 test_strict_pool.py    # fake pool, independent NumPy checker
python3 test_fee.py            # fee window loopback (fake pool)
./build/test_cpu_verify        # 12/12 mainnet vectors
```

Verified on an RX 6800 XT (gfx1030).

## Configuration

`pm_start_ex` takes a whitespace-separated `key=value` string.
Recognised keys: `host`, `port`, `worker`, `wallet`, `outdir`,
`fee`, `seedbase`, `log_level`, `quiet`, `status`, `status_secs`,
`kernel`, `batch`. Values fall back to the `PM_*` / `QTC_*`
environment variables, then to the defaults in `qtc_idle.c`.

## Performance

Measured on an RX 6800 XT (gfx1030, ROCm 7.2) with the current
kernel, 2026-12-29. Power throttled to the card's minimum and no
clock or voltage tweaks.

| Measurement | Result |
| --- | --- |
| Kernel only (`kernel_bench.py`, batch 2^23) | 2.50 GH/s |
| Live pool, difficulty 32, 300 s (`perf_hero.py`) | 2.24 GH/s scanned, 2.40 GH/s kernel, 93.8% GPU busy |
| Live pool, qverse (`status` line) | 2.38 GH/s scanned, 2.55 GH/s kernel, 93.4% GPU busy, 231 W, 71 °C |

The card's hardware power floor is 231 W, so mining runs at about
231 W under load; the earlier 104.5 W mean / 119.0 W peak figures
were from a pre-pipeline build and are not representative. The
kernel ceiling for this card is about 2.3–2.6 GH/s. The status
line reports three figures: `rate` (scanned nonces per active
second), `kernel` (nonces per kernel-executing second) and
`gpu_busy` (share of mining time a kernel was executing). A low
`gpu_busy` points to the host, a low `kernel` figure to the kernel
or GPU clocks.

## Known limitations

- **No TLS.** `stratum+ssl` endpoints are unreachable.
- **Pool dialect is best-effort.** This client follows the Yiimp
  shape (`mining.notify` with named or positional params). Live
  pool acceptance is a separate gate per pool.
- **Single GPU.** The library drives one device (device 0) and
  requires the engine's memory loan.

## License

MIT — see `LICENSE`.
