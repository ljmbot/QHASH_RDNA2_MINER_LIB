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
- `qhash_poseidon_v7s.cl` — production Poseidon2 (Goldilocks)
  search kernel for the Unmineable/Quantus login protocol.
  `qhash_poseidon_v4.cl` and `qhash_poseidon_v6s.cl` are the
  earlier assembly variants kept for A/B comparison. Baked in
  with `QTC_POSEIDON_KERNEL` at build time.
- `qtc_poseidon.c` — CPU Poseidon2 reference used to verify
  GPU candidates on the Unmineable path. Included into
  `qtc_idle.c` at build time.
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
python3 test_fee_unmineable.py # cross-protocol fee loopback (fake pools, incl. window expiry)
python3 test_diag_pool.py      # diagnostic-mode records (fake pool, forced rejects)
./build/test_cpu_verify        # 12/12 mainnet vectors
./build/test_diag              # diag record format / error extraction
```

## Build

```
./build.sh
```

Produces `build/libqtc_idle.so` plus the `test_cpu_verify`,
`find_winner` and `check_nonce` helpers. Requires the ROCm HIP
toolchain (`hipcc`), OpenCL headers (`/usr/include/CL/cl.h`), and
zlib. Bake absolute kernel paths for engines whose cwd is not
this repo:

```
QTC_KERNEL_SOURCE="$PWD/qhash_rdna2_v2.cl" \
QTC_POSEIDON_KERNEL="$PWD/qhash_poseidon_v7s.cl" ./build.sh
```

## Test

```
./build.sh
python3 test_smoke.py          # start/pause/args/pm_alloc §3 table
python3 test_strict_pool.py    # fake pool, independent NumPy checker
python3 test_strict_pool.py build/libqtc_idle.so --raise-mid-job 4  # mid-job difficulty raise
python3 test_fee.py            # fee window loopback (fake pool)
python3 test_fee_unmineable.py # cross-protocol fee loopback (fake pools, incl. window expiry)
python3 test_diag_pool.py      # diagnostic-mode records (fake pool, forced rejects)
./build/test_cpu_verify        # 12/12 mainnet vectors
./build/test_diag              # diag record format / error extraction
```

Verified on an RX 6800 XT (gfx1030).

## Diagnostic mode

`diag=1` (or `PM_DIAG`/`QTC_DIAG`) records every share outcome as one
JSONL line: job, extranonce1/2, ntime, nonce, the 80-byte header with
the nonce patched in, the target, the FP64-verified final hash,
`meets_target`, the pool's raw reply and the extracted error string,
plus the job/difficulty current when the reply arrived. Default
file: `<outdir>/rejects.jsonl`, or `./rejects.jsonl`; override with
`diag_file=`. Rejected shares also print a one-line
`SHARE REJECTED detail:` to stderr at any log level. Diagnostic
output never gates mining; a failed open/write disables it with a
single `LOG_FATAL`.

Forensic offline analysis:

```sh
python3 analyze_rejects.py rejects.jsonl --want-rejects
python3 analyze_rejects.py rejects.jsonl --verbose --csv rejects.csv
```

The analyzer re-checks each record with an independent NumPy QHash
implementation (no shared code with the library), reports
hash/target verdicts and the pool's error-reason histogram, and exits
non-zero if any rejected record fails the re-check. The miner itself
is covered by `python3 test_diag_pool.py build/libqtc_idle.so`
(fake pool that forces rejections) and `./build/test_diag`.

## Configuration

`pm_start_ex` takes a whitespace-separated `key=value` string.
Recognised keys: `host`, `port`, `worker`, `wallet`, `outdir`, `fee`,
`seedbase`, `log_level`, `quiet`, `status`, `status_secs`, `kernel`,
`batch`, `diag`, `diag_file`, `protocol`, `algo`. Values fall back to the `PM_*` / `QTC_*`
environment variables, then to the defaults in `qtc_idle.c`.

## Performance

QHash (Yiimp/QTC) kernel, measured on an RX 6800 XT (gfx1030,
ROCm 7.2), 2026-12-29. Power throttled to the card's minimum and no
clock or voltage tweaks.

| Measurement | Result |
| --- | --- |
| Kernel only (`kernel_bench.py`, batch 2^23) | 2.50 GH/s |
| Live pool, difficulty 32, 300 s (`perf_hero.py`) | 2.24 GH/s scanned, 2.40 GH/s kernel, 93.8% GPU busy |
| Live pool, qverse (`status` line) | 2.38 GH/s scanned, 2.55 GH/s kernel, 93.4% GPU busy, 231 W, 71 °C |

The card's hardware power floor is 231 W, so mining runs at about
231 W under load; the earlier 104.5 W mean / 119.0 W peak figures
were from a pre-pipeline build and are not representative. The
kernel ceiling for this card is about 2.3–2.6 GH/s.

Poseidon2 (Quantus/Unmineable) kernel, measured on the same RX
6800 XT at a 2000 MHz sclk OD lock (-50 mV), local 64, batch 8M,
20 s x 2 rounds, all correctness gates passing. v7s is production:

| Kernel | MH/s (round 1 / round 2) | Power |
| --- | --- | --- |
| `qhash_poseidon_v4.cl` | 196.2 / 196.3 | ~108 W |
| `qhash_poseidon_v6s.cl` | 211.1 / 211.1 | ~116 W |
| `qhash_poseidon_v7s.cl` | 234.2 / 234.2 | ~108 W |

Live on the idle miner at the same lock: ~227 MH/s at ~122 W with
memory clock at its lowest (96 MHz) DPM level — memory bandwidth
is not on the hot path.

The status line reports three figures: `rate` (scanned nonces per active
second), `kernel` (nonces per kernel-executing second) and
`gpu_busy` (share of mining time a kernel was executing). A low
`gpu_busy` points to the host, a low `kernel` figure to the kernel
or GPU clocks.

## Known limitations

- **Difficulty raises apply immediately; lowers wait for the next
  job.** A harder `mining.set_difficulty` tightens the target at
  once and queued verified candidates that no longer meet it are
  dropped (counted as `dropped=` in the status line). An easier
  one only takes effect on the next job. This matches the observed
  qverse behaviour (see the `pool difficulty` log line).
- **No TLS.** `stratum+ssl` endpoints are unreachable.
- **Pool dialect is best-effort.** This client follows the Yiimp
  shape (`mining.notify` with named or positional params). Live
  pool acceptance is a separate gate per pool.
- **Single GPU.** The library drives one device (device 0) and
  requires the engine's memory loan.

## License

MIT — see `LICENSE`.
