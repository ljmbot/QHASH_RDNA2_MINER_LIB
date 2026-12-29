#!/usr/bin/env python3
"""Power measurement: drive the engine, start mining on the real pool,
sample rocm-smi power + edge temp every 2 s for 60 s, pause, sample again.

Reports idle / mining / post-pause averages and peaks vs the 180 W cap,
plus how long the card stays above the cap while mining (the coordinator
guard is start-only, so any above-cap time is unguarded).
"""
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
    "wallet=bc1qs7n4tmcqgp0gkjf6g7g804jnxa5247l4x2yu35 worker=powertest "
    "log_level=status status_secs=30"
)

def sample():
    out = subprocess.run(["rocm-smi", "--json", "--showpower", "--showtemp"],
                         capture_output=True, text=True, timeout=15)
    import json
    data = json.loads(out.stdout)
    for card in data.values():
        if not isinstance(card, dict):
            continue
        pw = temp = None
        for k, v in card.items():
            if isinstance(v, str) and v.replace(".", "", 1).isdigit():
                v = float(v)
            if isinstance(v, (int, float)) and "Power" in k:
                pw = v
            if isinstance(v, (int, float)) and "Temperature" in k and "edge" in k.lower():
                temp = v
        return pw, temp
    return None, None

proc = subprocess.Popen([EXE, *ARGS], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, text=True, env=ENV, bufsize=1)

def read_until(pred, timeout=240, what=""):
    deadline = time.time() + timeout
    lines = []
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited early waiting for {what}; got {lines}")
        lines.append(line.rstrip("\n"))
        if pred(lines[-1]):
            return lines
    raise RuntimeError(f"timeout waiting for {what}; got {lines}")

def send(cmd):
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()

def collect(label, secs, interval=2.0):
    samples = []
    t0 = time.time()
    while time.time() - t0 < secs:
        pw, temp = sample()
        if pw is not None:
            samples.append((pw, temp))
            print(f"POWER {label} t={time.time()-t0:5.1f}s {pw:7.1f} W  edge={temp}", flush=True)
        time.sleep(interval)
    if samples:
        pw = [s[0] for s in samples]
        print(f"POWER {label}: n={len(pw)} mean={sum(pw)/len(pw):.1f} W peak={max(pw):.1f} W "
              f"min={min(pw):.1f} W samples>=180W: {sum(1 for x in pw if x >= 180)}", flush=True)
    return samples

try:
    read_until(lambda l: l.startswith("READY"), what="READY")
    print("POWER engine ready", flush=True)
    collect("idle", 10)
    send("IDLE_START")
    lines = read_until(lambda l: l.startswith(("IDLE_OK", "ERR")), what="IDLE_START")
    print(f"POWER IDLE_START -> {lines[-1]}", flush=True)
    collect("mining", 60)
    send("IDLE_PAUSE 10000")
    lines = read_until(lambda l: l.startswith(("IDLE_PAUSED", "IDLE_FAILED", "ERR")),
                       what="IDLE_PAUSE")
    print(f"POWER IDLE_PAUSE -> {lines[-1]}", flush=True)
    collect("post-pause", 10)
finally:
    try:
        send("QUIT")
    except Exception:
        pass
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = "timeout"
    print(f"POWER exit: {rc}", flush=True)
