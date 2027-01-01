#!/usr/bin/env python3
"""Cross-protocol fee loopback test.

Production is Unmineable (Quantus, login protocol); the fee venue is
a QTC Yiimp pool. Inside a fee window (first fee_seconds of the hour,
pinned via QTC_FEE_NOW) the worker must mine QTC on the Yiimp pool
as a QTC_CONTRIBUTORS wallet, and outside the window it must use
the Unmineable login and never touch the Yiimp pool.

  Phase A: pinned inside the window -> Yiimp authorize as the
           contributor wallet, no Unmineable login.
  Phase B: pinned outside the window -> Unmineable login, no
           Yiimp authorize.

Two fake pools, one fresh library process per phase (the library
latches started/args; a restart in-process is refused by design).
"""
import ctypes, json, mmap, os, socket, struct, subprocess, sys, threading, time

BIG, SMALL = 512 << 20, 256 << 20
HERE = os.path.dirname(os.path.abspath(__file__))
DIFFICULTY = 24
EN1, EN2_SIZE = "dd3c5396", 4
VERSION, NBITS = "04000020", "1a0f88b9"
NTIME = 1798403690
OPERATOR = "bc1qs7n4tmcqgp0gkjf6g7g804jnxa5247l4x2yu35"  # QTC_CONTRIBUTORS[0]
SESSION = "00000000-0000-4000-8000-000000000001"
LIB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "build", "libqtc_idle.so")


def _hour_boundary():
    return (int(time.time()) // 3600) * 3600


EVEN_HOUR = _hour_boundary()


def build_job():
    coinb1 = "01000000010000000000000000000000000000000000000000000000ffffffff0c03a8df01"
    coinb2 = "ffffffff02141f062a0100000016001477004b233be28eb890d663a85daede4ca7c1df750000000000000000266a24aa21a9ede75c8f426d72c176ec0c3c69b23f1a45a6627b96387b0f6a9644b255283b4b6000000000"
    coinbase = bytes.fromhex(coinb1) + bytes.fromhex(EN1) + b"\x00" * EN2_SIZE + bytes.fromhex(coinb2)
    def sha256d(b):
        import hashlib
        return hashlib.sha256(hashlib.sha256(b).digest()).digest()
    root = sha256d(coinbase)
    branch_step = bytes.fromhex("d8f42aa6295b0fa74393561ad609eedf055e623e71ebc134d605cb0c4365a3ac")
    merkle = sha256d(root + branch_step)
    prevhash = "a946bf9d85362d5626d29010dd1848c646eb990e9e68823b00000c6400000000"
    header = bytes.fromhex(VERSION) + bytes.fromhex(prevhash) + merkle \
        + struct.pack("<I", NTIME) + bytes.fromhex(NBITS) + b"\x00\x00\x00\x00"
    params = ["job1", prevhash, coinb1, coinb2, [branch_step.hex()], VERSION, NBITS,
              struct.pack("<I", NTIME).hex(), True]
    return header, params


class YiimpPool:
    """Fake Yiimp pool recording the wallet of every authorize."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        _, self.params = build_job()
        self.authorized_wallets = []
        self.stop = False
        threading.Thread(target=self._serve, daemon=True).start()

    def _send(self, conn, obj):
        conn.sendall((json.dumps(obj) + "\n").encode())

    def _serve(self):
        while not self.stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            try:
                f = conn.makefile("r", encoding="utf-8", newline="\n")
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if msg.get("method") == "mining.subscribe":
                        self._send(conn, {"id": msg.get("id"),
                                          "result": [[["mining.set_difficulty", "abc123"],
                                                      ["mining.notify", "abc123"]],
                                                     EN1, EN2_SIZE],
                                                     "error": None})
                    elif msg.get("method") == "mining.authorize":
                        params = msg.get("params", [])
                        self.authorized_wallets.append(str(params[0]).split(".")[0])
                        self._send(conn, {"id": None, "method": "mining.set_difficulty",
                                          "params": [DIFFICULTY]})
                        self._send(conn, {"id": msg.get("id"), "result": True, "error": None})
                        self._send(conn, {"id": None, "method": "mining.notify",
                                          "params": self.params})
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def close(self):
        self.stop = True
        try:
            self.sock.close()
        except OSError:
            pass


class UnmineablePool:
    """Fake Unmineable pool recording logins; answers with a job."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        self.logins = []
        self.stop = False
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while not self.stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            try:
                for line in conn.makefile("r", encoding="utf-8", newline="\n"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if msg.get("method") == "login":
                        self.logins.append(msg.get("params", {}))
                        conn.sendall((json.dumps({"id": msg.get("id"), "error": None,
                            "result": {"id": SESSION, "status": "OK",
                                       "extensions": ["keepalive"],
                                       "job": {"difficulty": 1, "extranonce": "a1b2c3d4",
                                               "job_id": "deadbeef_1",
                                               "mining_hash": "00" * 32,
                                               "target": "ff" * 64}}}) + "\n").encode())
                    elif msg.get("method") == "keepalived":
                        conn.sendall((json.dumps({"id": msg.get("id"), "error": None,
                            "result": {"status": "KEEPALIVED"}}) + "\n").encode())
                    elif msg.get("method") == "submit":
                        conn.sendall((json.dumps({"id": msg.get("id"), "error": None,
                            "result": {"status": "OK"}}) + "\n").encode())
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def close(self):
        self.stop = True
        try:
            self.sock.close()
        except OSError:
            pass


def run_phase(yiimp, um, fee_now, label, seconds=20):
    env = dict(os.environ)
    env["QTC_FEE_NOW"] = str(fee_now)
    env["QTC_FEE_HOST"] = "127.0.0.1"  # test-only override of the fixed fee venue
    env["QTC_FEE_PORT"] = str(yiimp.port)
    env["QTC_POSEIDON_BATCH"] = "65536"
    script = f"""
import ctypes, mmap, os, time
lib = ctypes.CDLL({LIB!r})
lib.pm_start_ex.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
lib.pm_start_ex.restype = ctypes.c_int
lib.pm_pause.argtypes = [ctypes.c_int]
lib.pm_pause.restype = ctypes.c_int
BIG, SMALL = 512 << 20, 256 << 20
mem = mmap.mmap(-1, 4 * BIG + SMALL, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
base = ctypes.addressof(ctypes.c_char.from_buffer(mem))
big = (ctypes.c_uint64 * 4)(*[base + i * BIG for i in range(4)])
args = (f"host=127.0.0.1 port={um.port} protocol=unmineable wallet=ETH:0xabc "
        f"worker=feetest fee=10.0 "
        f"log_level=status status_secs=10 batch=1048576").encode()
rc = lib.pm_start_ex(big, base + 4 * BIG, SMALL, args)
assert rc == 0, f'start rc={{rc}}'
time.sleep({seconds})
print('pause:', lib.pm_pause(20000))
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True,
                         text=True, env=env, timeout=180)
    print(f"--- {label} worker output (tail) ---")
    for line in (out.stdout + out.stderr).splitlines()[-10:]:
        print("   ", line)
    assert out.returncode == 0, f"{label}: worker exited {out.returncode}"
    print(f"{label}: yiimp authorizes={yiimp.authorized_wallets} um logins={len(um.logins)}")


def main():
    # Phase A: 5 s into the hour, inside the 360 s (10%) fee window.
    yiimp, um = YiimpPool(), UnmineablePool()
    try:
        run_phase(yiimp, um, EVEN_HOUR + 5, "PHASE A (fee window)", seconds=25)
    finally:
        yiimp.close(); um.close()
    assert OPERATOR in yiimp.authorized_wallets, \
        f"PHASE A: expected Yiimp authorize as {OPERATOR}, got {yiimp.authorized_wallets}"
    assert not um.logins, f"PHASE A: Unmineable must not be used in a fee window, got {um.logins}"
    print("PHASE A OK: QTC fee pool used, Unmineable untouched")

    # Phase B: 1000 s into the hour, outside the window.
    yiimp, um = YiimpPool(), UnmineablePool()
    try:
        run_phase(yiimp, um, EVEN_HOUR + 1000, "PHASE B (production)", seconds=12)
    finally:
        yiimp.close(); um.close()
    assert um.logins, "PHASE B: expected an Unmineable login"
    assert not yiimp.authorized_wallets, \
        f"PHASE B: Yiimp fee pool must not be used outside a window, got {yiimp.authorized_wallets}"
    print("PHASE B OK: Unmineable used, fee pool untouched")

    # Phase C: pinned 10 s before the 360 s window ends -> fee first,
    # then the session must expire at window end and fall back to
    # Unmineable on its own (no restart). A deadline of the next
    # hour boundary would stay on Yiimp for the whole run.
    yiimp, um = YiimpPool(), UnmineablePool()
    try:
        run_phase(yiimp, um, EVEN_HOUR + 350, "PHASE C (window expiry)", seconds=25)
    finally:
        yiimp.close(); um.close()
    assert OPERATOR in yiimp.authorized_wallets, \
        f"PHASE C: expected Yiimp authorize as {OPERATOR}, got {yiimp.authorized_wallets}"
    assert um.logins, "PHASE C: expected Unmineable login after window expiry"
    print("PHASE C OK: fee expired at window end, back to Unmineable")
    print("CROSS-PROTOCOL FEE TEST PASSED")


if __name__ == "__main__":
    main()
