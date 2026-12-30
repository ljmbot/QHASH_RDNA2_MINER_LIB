#!/usr/bin/env python3
"""Diagnostic-mode test: fake pool that rejects the first 3 shares with
an error string, accepts the rest, and asserts the miner writes a
JSONL record per share with the pool reply and reason attached.

The pool reuses test_strict_pool.py's header/QHash construction (import
by path) so the shares are genuine. The library is loaded via ctypes
with pm_start_ex, exactly like test_smoke.py / test_strict_pool.py.

  python3 test_diag_pool.py build/libqtc_idle.so [--want 8] [--seconds 240]
"""
import argparse, ctypes, json, mmap, os, socket, struct, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_strict_pool as tsp

REJECT_FIRST = 3

def serve(conn):
    send = lambda o: conn.sendall((json.dumps(o) + "\n").encode())
    seen = set()
    count = 0
    try:
        for line in conn.makefile("r"):
            m = json.loads(line)
            if m["method"] == "mining.subscribe":
                send({"id": m["id"], "result": [None, tsp.EN1.hex(), 4], "error": None})
            elif m["method"] == "mining.authorize":
                send({"id": None, "method": "mining.set_difficulty", "params": [tsp.DIFF]})
                send({"id": m["id"], "result": True, "error": None})
                send({"id": None, "method": "mining.notify",
                      "params": ["job1", tsp.PREV, tsp.CB1, tsp.CB2, [tsp.BRANCH],
                                 tsp.VERSION, tsp.NBITS, tsp.NTIME, True]})
            elif m["method"] == "mining.submit":
                _, job, en2, ntime, nonce = m["params"]
                count += 1
                if count <= REJECT_FIRST:
                    why = "test reject %d" % count
                else:
                    h = tsp.qhash(tsp.build_header(bytes.fromhex(en2), ntime, nonce))
                    why = None if int.from_bytes(h, "little") <= int(2.0 ** 224 / tsp.DIFF) else "low difficulty share"
                send({"id": m["id"], "result": why is None, "error": why})
    except OSError:
        pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib")
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--want", type=int, default=8)
    ap.add_argument("--diag-file", default=None)
    a = ap.parse_args()
    diag_file = a.diag_file or os.path.join(HERE, "build", "test-diag.jsonl")
    try:
        os.remove(diag_file)
    except FileNotFoundError:
        pass
    s = socket.create_server(("127.0.0.1", 0))
    def accept():
        while True:
            c, _ = s.accept()
            threading.Thread(target=serve, args=(c,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    lib = ctypes.CDLL(a.lib)
    lib.pm_start_ex.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
    lib.pm_start_ex.restype = ctypes.c_int
    lib.pm_pause.argtypes = [ctypes.c_int]
    lib.pm_pause.restype = ctypes.c_int
    BIG, SMALL = 512 << 20, 256 << 20
    mem = mmap.mmap(-1, 4 * BIG + SMALL, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mem))
    big = (ctypes.c_uint64 * 4)(*[base + i * BIG for i in range(4)])
    args = (f"host=127.0.0.1 port={s.getsockname()[1]} wallet=test worker=t batch=8388608 "
            f"fee=0 log_level=status diag=1 diag_file={diag_file}")
    assert lib.pm_start_ex(big, base + 4 * BIG, SMALL, args.encode()) == 0
    t = time.time()
    while time.time() - t < a.seconds:
        if os.path.exists(diag_file):
            with open(diag_file) as f:
                if sum(1 for l in f if '"outcome"' in l) >= a.want:
                    break
        time.sleep(0.2)
    # Read + assert before pm_pause: pause may terminate the host
    # process in this harness (see test_strict_pool.py ordering).
    if not os.path.exists(diag_file):
        print("FAIL no diag file at", diag_file, flush=True)
        os._exit(1)
    records = [json.loads(l) for l in open(diag_file) if l.strip()]
    shares = [r for r in records if "outcome" in r]
    rej = [r for r in shares if r["outcome"] == "rejected"]
    acc = [r for r in shares if r["outcome"] == "accepted"]
    print(f"diag lines {len(records)}, shares {len(shares)}, accepted {len(acc)}, rejected {len(rej)}", flush=True)
    failures = []
    def check(cond, what):
        print(("PASS " if cond else "FAIL ") + what, flush=True)
        if not cond:
            failures.append(what)
    check(len(shares) >= a.want, "enough share records")
    check(len(rej) >= REJECT_FIRST, "rejects recorded")
    if rej:
        r = rej[0]
        check(r["error"] and "test reject" in r["error"], "reject reason captured")
        check(isinstance(r["pool_reply"], str) and '"result":false' in r["pool_reply"].replace(" ", ""),
              "raw pool reply captured")
        check(r["job_id"] == "job1" and r["nonce_hex"], "job/nonce captured")
        check(len(r["header_hex"]) == 160 and len(r["target_hex"]) == 64
              and len(r["final_hash_hex"]) == 64, "header/target/hash lengths")
        check(r["meets_target"] is True, "rejected share still meets target (locally verified)")
        check(r["header_hex"][-8:] == r["nonce_hex"], "header nonce bytes match nonce_hex")
        check(r["current_job_id"] == "job1", "current job recorded")
    if acc:
        check(acc[0]["error"] is None, "accepted record has no error")
    print("pause returned", lib.pm_pause(20000), "(0 = clean)", flush=True)
    os._exit(0 if not failures else 1)

if __name__ == "__main__":
    main()
