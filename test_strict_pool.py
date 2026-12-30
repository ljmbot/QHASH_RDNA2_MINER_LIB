#!/usr/bin/env python3
"""Strict fake pool: validates each share the way the official miner builds work.

Standalone checker (NumPy, full 65,536-amplitude simulation); it shares no
hashing code with the library. Uses a very low difficulty so that shares are
frequent even on a slow device. Needs NumPy. Run from the directory that holds
qhash_rdna2_v2.cl.

  CPU / slow device:  python3 test_strict_pool.py path/to/libqtc_idle.so
  Real GPU:           python3 test_strict_pool.py build/libqtc_idle.so --diff 0.5 --batch 8388608
"""
import argparse, ctypes, hashlib, json, math, mmap, socket, struct, threading, time
import numpy as np

DIFF = 2.0 ** -20                      # default; share target = 2^224 / DIFF
EN1 = bytes.fromhex("dd3c5396")
CB1 = "01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff0c03a8df01"
CB2 = "ffffffff02141f062a0100000016001477004b233be28eb890d663a85daede4ca7c1df750000000000000000266a24aa21a9ede75c8f426d72c176ec0c3c69b23f1a45a6627b96387b0f6a9644b255283b4b6000000000"
BRANCH = "d8f42aa6295b0fa74393561ad609eedf055e623e71ebc134d605cb0c4365a3ac"
# stratum wire format, as live pools send it
VERSION, NBITS, NTIME = "20000004", "1a0f1149", "6b3340dd"
PREV = "3f4a4ed8e4564f6a210cf6689587c550a91f1d36e9bb7ad400000c3400000000"

def sha256d(b): return hashlib.sha256(hashlib.sha256(b).digest()).digest()

def qhash(header):
    h = hashlib.sha256(header).digest()
    nib = [x for byte in h for x in (byte >> 4, byte & 15)]
    ntime = struct.unpack_from("<I", header, 68)[0]
    d = 1 if ntime >= 1758762000 else 0
    ang = [(2 * n + d) * math.pi / 16 for n in nib]
    psi = np.zeros(1 << 16, complex); psi[0] = 1
    idx = np.arange(1 << 16)
    for layer in range(2):
        for q in range(16):
            a, b = ang[(32 * layer + q) % 64], ang[(32 * layer + 16 + q) % 64]
            c, s = math.cos(a / 2), math.sin(a / 2)
            v = psi.reshape(-1, 2, 1 << q)
            x, y = v[:, 0].copy(), v[:, 1].copy()
            v[:, 0] = (c * x - s * y) * complex(math.cos(b / 2), -math.sin(b / 2))
            v[:, 1] = (s * x + c * y) * complex(math.cos(b / 2), math.sin(b / 2))
        for q in range(15):
            i = idx[((idx >> q) & 1 == 1) & ((idx >> (q + 1)) & 1 == 0)]
            j = i | (1 << (q + 1))
            psi[i], psi[j] = psi[j].copy(), psi[i].copy()
    p = np.abs(psi) ** 2
    out = bytearray()
    for q in range(16):
        z = float(np.sum(p * (1 - 2 * ((idx >> q) & 1))))
        out += struct.pack("<h", int(z * 32768 + (0.5 if z >= 0 else -0.5)))
    if out.count(0) >= 8: return b"\xff" * 32
    return hashlib.sha256(h + out).digest()

def build_header(en2, ntime_hex, nonce_hex):
    root = sha256d(bytes.fromhex(CB1) + EN1 + en2 + bytes.fromhex(CB2))
    root = sha256d(root + bytes.fromhex(BRANCH))
    prev = bytes.fromhex(PREV)
    prev = b"".join(prev[i:i + 4][::-1] for i in range(0, 32, 4))
    rev = lambda h: bytes.fromhex(h)[::-1]
    return rev(VERSION) + prev + root + rev(ntime_hex) + rev(NBITS) + rev(nonce_hex)

results, seen = [], set()
RAISE = 0.0                            # --raise-mid-job factor
raised_at = None
SWITCH_AFTER = 5                       # then send a new job and a new difficulty
jobs = {"job1": (NTIME, DIFF)}
def serve(conn):
    global raised_at
    send = lambda o: conn.sendall((json.dumps(o) + "\n").encode())
    try:
        for line in conn.makefile("r"):
            m = json.loads(line)
            if m["method"] == "mining.subscribe":
                send({"id": m["id"], "result": [None, EN1.hex(), 4], "error": None})
            elif m["method"] == "mining.authorize":
                send({"id": None, "method": "mining.set_difficulty", "params": [DIFF]})
                send({"id": m["id"], "result": True, "error": None})
                send({"id": None, "method": "mining.notify",
                      "params": ["job1", PREV, CB1, CB2, [BRANCH], VERSION, NBITS, NTIME, True]})
            elif m["method"] == "mining.submit":
                _, job, en2, ntime, nonce = m["params"]
                why = None
                job_ntime, job_diff = jobs.get(job, (None, None))
                if ntime != job_ntime: why = "bad job or ntime"
                elif (en2, ntime, nonce) in seen: why = "duplicate"
                else:
                    h = qhash(build_header(bytes.fromhex(en2), ntime, nonce))
                    if raised_at and time.time() - raised_at > 2:   # 2 s grace for shares in transit
                        job_diff = DIFF * RAISE
                    if int.from_bytes(h, "little") > int(2.0 ** 224 / job_diff): why = "low difficulty share"
                seen.add((en2, ntime, nonce))
                results.append((why, en2, job))
                send({"id": m["id"], "result": why is None, "error": why})
                if RAISE:
                    if len(results) >= SWITCH_AFTER and not raised_at:   # no new job follows
                        raised_at = time.time()
                        send({"id": None, "method": "mining.set_difficulty", "params": [DIFF * RAISE]})
                elif len(results) == SWITCH_AFTER and "job2" not in jobs:
                    ntime2 = "%08x" % (int(NTIME, 16) + 30)
                    jobs["job2"] = (ntime2, DIFF * 2)
                    send({"id": None, "method": "mining.set_difficulty", "params": [DIFF * 2]})
                    send({"id": None, "method": "mining.notify",
                          "params": ["job2", PREV, CB1, CB2, [BRANCH], VERSION, NBITS, ntime2, True]})
    except OSError:
        pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lib"); ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--batch", type=int, default=4096); ap.add_argument("--want", type=int, default=20)
    ap.add_argument("--diff", type=float, default=DIFF)
    ap.add_argument("--raise-mid-job", type=float, default=0.0,
                    help="raise difficulty by this factor without sending a new job")
    a = ap.parse_args()
    DIFF = a.diff
    RAISE = a.raise_mid_job
    jobs["job1"] = (NTIME, DIFF)
    s = socket.create_server(("127.0.0.1", 0))
    def accept():
        while True:
            c, _ = s.accept()
            threading.Thread(target=serve, args=(c,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    lib = ctypes.CDLL(a.lib)
    lib.pm_start_ex.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
    BIG, SMALL = 512 << 20, 256 << 20
    mem = mmap.mmap(-1, 4 * BIG + SMALL, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mem))
    big = (ctypes.c_uint64 * 4)(*[base + i * BIG for i in range(4)])
    args = f"host=127.0.0.1 port={s.getsockname()[1]} wallet=test worker=t batch={a.batch} fee=0 log_level=status"
    assert lib.pm_start_ex(big, base + 4 * BIG, SMALL, args.encode()) == 0
    t = time.time()
    while time.time() - t < a.seconds and len(results) < a.want:
        time.sleep(0.2)
    res = list(results)
    print("pause returned", lib.pm_pause(20000), "(0 = clean)", flush=True)
    bad = [w for w, _, _ in res if w]
    print(f"shares {len(res)}, accepted {len(res) - len(bad)}, rejected {len(bad)}",
          sorted(set(bad)), "extranonce2 values:", sorted({e for _, e, _ in res})[:6],
          "per job:", {j: sum(1 for r in res if r[2] == j) for j in jobs}, flush=True)
    import os; os._exit(0 if res and not bad else 1)
