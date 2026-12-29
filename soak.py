#!/usr/bin/env python3
"""Phase 5 soak: 6 cycles of GEN -> IDLE_START (mine ~10 min) ->
IDLE_PAUSE -> GEN, verifying token parity every cycle and that
the process exits cleanly. Runs ~60 minutes. Designed to be
launched in the background; logs to stdout."""
import os
import subprocess
import sys
import time

EXE = "/home/lmeek/strata-glimmer-rdna2-test/build-glimmer-rdna2-opt/strata-glimmer"
ARGS = [
    "--model", "/home/lmeek/Strata-data/models/glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf",
    "--ctx", "262144", "--parallel", "1", "--kv", "q8_0",
    "--mmproj", "/home/lmeek/Strata-data/models/glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "--vision-mode", "cpu",
    "--draft", "/home/lmeek/Strata-data/models/glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
    "--draft-k", "4", "--prefill-chunk", "2048", "--serve",
]
ENV = dict(os.environ)
ENV["GLIMMER_WEIGHT_SLABS"] = "0"
ENV["GLIMMER_ROCBLAS_TUNING"] = "/home/lmeek/strata-glimmer-rdna2-test/terminal/tools/hip/gfx1030-rocblas-5.2.0.dabb6df2b9.txt"
ENV["GLIMMER_IDLE_MINER_LIB"] = "/home/lmeek/qhash-idle/build/libqtc_idle.so"
ENV["GLIMMER_IDLE_MINER_ARGS"] = (
    "host=qtc-sg.lproute.com port=8610 "
    "wallet=bc1qs7n4tmcqgp0gkjf6g7g804jnxa5247l4x2yu35 worker=idle "
    "log_level=status status_secs=30"
)
CYCLES = int(os.environ.get("SOAK_CYCLES", "6"))
MINE_SECS = int(os.environ.get("SOAK_MINE_SECS", "600"))

proc = subprocess.Popen([EXE, *ARGS], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, text=True, env=ENV, bufsize=1)

def read_until(pred, timeout=180):
    deadline = time.time() + timeout
    lines = []
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited early; got {lines}")
        line = line.rstrip("\n")
        lines.append(line)
        if pred(line):
            return lines
    raise RuntimeError(f"timeout waiting; got {lines}")

def send(cmd):
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()

read_until(lambda l: l.startswith("READY"))
print("SOAK ready", flush=True)

def gen(n=8):
    send(f"GEN {n} 1,2,3,4,5")
    lines = read_until(lambda l: l.startswith("DONE"))
    return [l[2:] for l in lines if l.startswith("T ")]

baseline = gen()
print("SOAK baseline:", baseline, flush=True)
failures = 0
for cycle in range(1, CYCLES + 1):
    t0 = time.time()
    send("IDLE_START")
    lines = read_until(lambda l: l.startswith(("IDLE_OK", "ERR")))
    print(f"SOAK cycle {cycle}: {lines[-1]} in {time.time()-t0:.1f}s", flush=True)
    if not lines[-1].startswith("IDLE_OK"):
        print(f"SOAK cycle {cycle}: START FAILED", flush=True)
        failures += 1
        break
    time.sleep(MINE_SECS)
    t0 = time.time()
    send("IDLE_PAUSE 10000")
    lines = read_until(lambda l: l.startswith(("IDLE_PAUSED", "IDLE_FAILED", "ERR")))
    print(f"SOAK cycle {cycle}: pause -> {lines[-1]} in {time.time()-t0:.1f}s", flush=True)
    if lines[-1] != "IDLE_PAUSED":
        failures += 1
        print(f"SOAK cycle {cycle}: PAUSE FAILED", flush=True)
        break
    toks = gen()
    ok = toks == baseline
    print(f"SOAK cycle {cycle}: parity {'MATCH' if ok else 'MISMATCH'}", flush=True)
    if not ok:
        failures += 1
        print(f"SOAK cycle {cycle}: baseline={baseline} got={toks}", flush=True)
        break

send("QUIT")
try:
    rc = proc.wait(timeout=30)
except subprocess.TimeoutExpired:
    proc.kill()
    rc = "timeout"
print(f"SOAK exit: {rc}", flush=True)
err = proc.stderr.read()
accepted = err.count("accepted=")
print(f"SOAK accepted-status-lines: {accepted}", flush=True)
for line in err.splitlines():
    if "accepted=" in line or "rocBLAS error" in line or "Xid" in line:
        print("SOAK STDERR:", line, flush=True)
print(f"SOAK RESULT: {'PASS' if failures == 0 and rc == 0 else 'FAIL'}", flush=True)
sys.exit(0 if failures == 0 and rc == 0 else 1)
