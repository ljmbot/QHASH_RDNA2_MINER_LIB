#!/usr/bin/env python3
"""Loopback test for the Unmineable (login-protocol) branch of libqtc_idle.

Fake pool on 127.0.0.1 answers `login` with a job at difficulty 1
(target = all ones, so every kernel candidate is a share), then checks
that `submit` lines carry the session id, the job id, a 64-byte nonce
whose first bytes are the pool extranonce, and a 64-byte result.
Run from ~/qhash-idle so qhash_poseidon.cl is found by the worker.

  python3 test_unmineable_pool.py build/libqtc_idle.so
"""
import ctypes, json, mmap, os, socket, sys, threading, time

LIB = sys.argv[1] if len(sys.argv) > 1 else "build/libqtc_idle.so"
SESSION = "00000000-0000-4000-8000-000000000001"
JOB_ID = "deadbeef_1"
MINING_HASH = "00" * 32
EXTRANONCE = bytes.fromhex("a1b2c3d4")
DIFFICULTY = 1

seen = {"login": None, "submits": [], "bad": []}
srv = socket.create_server(("127.0.0.1", 0))


def serve(conn):
    send = lambda o: conn.sendall((json.dumps(o) + "\n").encode())
    try:
        for line in conn.makefile("r"):
            m = json.loads(line)
            if m["method"] == "login":
                p = m.get("params", {})
                seen["login"] = p
                if p.get("login") != "ETH:0xabc" or p.get("algo") != "quantus":
                    seen["bad"].append(f"login params: {p}")
                send({"id": m["id"], "error": None, "result": {
                    "id": SESSION, "status": "OK", "extensions": ["keepalive"],
                    "job": {"difficulty": DIFFICULTY, "extranonce": EXTRANONCE.hex(),
                            "job_id": JOB_ID, "mining_hash": MINING_HASH,
                            "target": "ff" * 64}}})
            elif m["method"] == "submit":
                p = m.get("params", {})
                ok = (p.get("id") == SESSION and p.get("job_id") == JOB_ID
                      and len(p.get("nonce", "")) == 128
                      and len(p.get("result", "")) == 128
                      and bytes.fromhex(p.get("nonce", "00" * 64))[:len(EXTRANONCE)] == EXTRANONCE
                      and all(c in "0123456789abcdef" for c in p.get("nonce", "") + p.get("result", "")))
                if not ok:
                    seen["bad"].append(f"bad submit: {p}")
                seen["submits"].append(p)
                send({"id": m["id"], "error": None, "result": {"status": "OK"}})
            elif m["method"] == "keepalived":
                send({"id": m["id"], "error": None, "result": {"status": "KEEPALIVED"}})
    except (OSError, ValueError):
        pass


def accept():
    while True:
        c, _ = srv.accept()
        threading.Thread(target=serve, args=(c,), daemon=True).start()


threading.Thread(target=accept, daemon=True).start()

os.environ["QTC_POSEIDON_BATCH"] = "65536"
lib = ctypes.CDLL(LIB)
lib.pm_start_ex.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
                            ctypes.c_uint64, ctypes.c_char_p]
BIG, SMALL = 512 << 20, 256 << 20
mem = mmap.mmap(-1, 4 * BIG + SMALL, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
base = ctypes.addressof(ctypes.c_char.from_buffer(mem))
big = (ctypes.c_uint64 * 4)(*[base + i * BIG for i in range(4)])
args = (f"host=127.0.0.1 port={srv.getsockname()[1]} protocol=unmineable "
        f"wallet=ETH:0xabc worker=worker fee=0 log_level=status status=5")
assert lib.pm_start_ex(big, base + 4 * BIG, SMALL, args.encode()) == 0
t = time.time()
while time.time() - t < 120 and len(seen["submits"]) < 5:
    time.sleep(0.2)
print("pause returned", lib.pm_pause(20000), "(0 = clean)", flush=True)
print("login:", seen["login"], flush=True)
print(f"submits: {len(seen['submits'])}, bad: {seen['bad']}", flush=True)
if seen["login"] and len(seen["submits"]) >= 5 and not seen["bad"]:
    print("UNMINEABLE LOOPBACK PASS", flush=True)
    os._exit(0)
print("UNMINEABLE LOOPBACK FAIL", flush=True)
os._exit(1)
