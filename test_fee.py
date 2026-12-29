#!/usr/bin/env python3
"""Fee-schedule loopback test: drive the worker's wall-clock fee
windows with QTC_FEE_NOW and prove the authorized wallet actually
switches to the contributor during a fee window, then back to the
operator wallet after the window closes.

Two fake pools are not needed: the fee stays on the same pool, so
one fake Yiimp pool records every authorize's wallet. The test
starts with the clock inside a fee window whose contributor is #1
(the operator, a no-op), then the test harness cannot move the
worker's pinned clock — so instead the clock is pinned to an
odd-hour fee window (contributor #1 = operator) for the first
phase... no: to see a real switch we pin to an EVEN hour's fee
window is also contributor #0. With K=2, odd hours map to
contributor #1 (the test address). So:

  Phase A: QTC_FEE_NOW = odd hour + 5 s (inside the 18 s window)
           -> worker must authorize as the CONTRIBUTOR wallet.
  Phase B: restart the library with QTC_FEE_NOW = odd hour + 3600
           (next hour, contributor #0 = operator) and the worker
           must authorize as the OPERATOR wallet.

The worker is started once per phase (the library latches
started/args; a restart in-process is refused by design).
"""
import ctypes, hashlib, json, mmap, os, socket, struct, subprocess, sys, threading, time

BIG, SMALL = 512 << 20, 256 << 20
HERE = os.path.dirname(os.path.abspath(__file__))
DIFFICULTY = 24
EN1, EN2_SIZE = "dd3c5396", 4
VERSION, NBITS = "04000020", "1a0f88b9"
NTIME = 1798403690
OPERATOR = "bc1qs7n4tmcqgp0gkjf6g7g804jnxa5247l4x2yu35"
CONTRIB = "bc1qfee2testcontributor00000000000000000000000000000"
# Compute a real hour boundary at test time: an even hour index
# (contributor #0 = operator) and the next hour (odd index ->
# contributor #1 = the test address).
def _hour_boundary():
    now = int(time.time())
    return (now // 3600) * 3600
EVEN_HOUR = _hour_boundary() if (_hour_boundary() // 3600) % 2 == 0 else _hour_boundary() + 3600
ODD_HOUR = EVEN_HOUR + 3600


def build_job():
    coinb1 = "01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff0c03a8df01"
    coinb2 = "ffffffff02141f062a0100000016001477004b233be28eb890d663a85daede4ca7c1df750000000000000000266a24aa21a9ede75c8f426d72c176ec0c3c69b23f1a45a6627b96387b0f6a9644b255283b4b6000000000"
    coinbase = bytes.fromhex(coinb1) + bytes.fromhex(EN1) + b"\x00" * EN2_SIZE + bytes.fromhex(coinb2)
    def sha256d(b):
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


class RecordingPool:
    """Fake Yiimp pool that records the wallet of every authorize."""
    def __init__(self, header, params):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        self.header, self.params = header, params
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
                    method = msg.get("method", "")
                    if method == "mining.subscribe":
                        self._send(conn, {"id": msg.get("id"),
                                          "result": [[[ "mining.set_difficulty", "abc123"],
                                                      ["mining.notify", "abc123"]],
                                                     EN1, EN2_SIZE],
                                          "error": None})
                    elif method == "mining.authorize":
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


def run_phase(pool, fee_now, expect_wallet, label):
    """Start the library in a fresh subprocess pinned to fee_now and
    wait until the pool records an authorize for expect_wallet."""
    env = dict(os.environ)
    env["QTC_FEE_NOW"] = str(fee_now)
    env["QTC_FEE_TEST_CONTRIB"] = "1"
    script = f"""
import ctypes, mmap, os, time
lib = ctypes.CDLL({os.path.join(HERE, 'build', 'libqtc_idle.so')!r})
lib.pm_start_ex.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
lib.pm_start_ex.restype = ctypes.c_int
lib.pm_pause.argtypes = [ctypes.c_int]
lib.pm_pause.restype = ctypes.c_int
BIG, SMALL = 512 << 20, 256 << 20
mem = mmap.mmap(-1, 4 * BIG + SMALL, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
base = ctypes.addressof(ctypes.c_char.from_buffer(mem))
big = (ctypes.c_uint64 * 4)(*[base + i * BIG for i in range(4)])
args = (f"host=127.0.0.1 port={pool.port} worker=feetest wallet={OPERATOR} "
        "log_level=debug status_secs=10 fee=0.5").encode()
rc = lib.pm_start_ex(big, base + 4 * BIG, SMALL, args)
assert rc == 0, f'start rc={{rc}}'
time.sleep(25)
print('pause:', lib.pm_pause(10000))
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True,
                         text=True, env=env, timeout=120)
    print(f"--- {label} worker output (tail) ---")
    for line in (out.stdout + out.stderr).splitlines()[-8:]:
        print("   ", line)
    assert out.returncode == 0, f"{label}: worker exited {out.returncode}"
    assert expect_wallet in pool.authorized_wallets, \
        f"{label}: expected authorize as {expect_wallet}, got {pool.authorized_wallets}"
    print(f"{label}: authorized as {expect_wallet} OK (all authorizes: {pool.authorized_wallets})")


def main():
    header, params = build_job()
    pool = RecordingPool(header, params)
    try:
        # Phase A: inside an odd-hour fee window (5 s in, window is 18 s).
        run_phase(pool, ODD_HOUR + 5, CONTRIB, "PHASE A (odd-hour fee window)")
        # Phase B: even hour -> operator.
        run_phase(pool, EVEN_HOUR + 5, OPERATOR, "PHASE B (even hour, operator)")
    finally:
        pool.close()
    print("FEE TEST PASSED")


if __name__ == "__main__":
    main()
