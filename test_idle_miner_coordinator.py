#!/usr/bin/env python3
"""Unit test for the idle-miner coordinator guard + start/stop
decision logic, using a fake engine. Loads server.py's Service
class without starting the server: we only need the methods, so we
import the module and build a bare instance."""
import importlib.util
import json
import subprocess
import sys
import threading
import time
import types

spec = importlib.util.spec_from_file_location(
    "server", "/home/lmeek/strata/terminal/serve/server.py")
srv = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(srv)
except SystemExit:
    pass  # main() guard should prevent this; tolerate anyway

class FakeEngine:
    def __init__(self):
        self.alive_flag = True
        self.starts = 0
        self.pauses = 0
        self.fail_start = False
    def alive(self):
        return self.alive_flag
    def idle_start(self, timeout=60.0):
        if self.fail_start:
            raise ValueError("fake refusal")
        self.starts += 1
        return {"freed": 2458313728}
    def idle_pause(self, timeout_ms=10000, timeout=30.0):
        self.pauses += 1
        return "paused"

def make_service(engine):
    s = srv.Service.__new__(srv.Service)
    s.engine = engine
    s.fifo = threading.Lock()
    s.status_lock = threading.Lock()
    s.status = {"busy": False, "queued": 0}
    s.last_request_at = time.time() - 3600  # long idle
    s.started_at = time.time() - 7200
    s.idle_miner = {"enabled": True, "lib": "/tmp/x.so", "args": "host=h",
                    "idle_delay_s": 60, "max_session_s": 1200, "power_cap_w": 180}
    s.idle_miner_active = False
    s.idle_miner_started_at = None
    s.idle_miner_power_cap_w = 180.0
    s.idle_miner_marker = None
    return s

failures = 0
def check(cond, what):
    global failures
    if cond:
        print("PASS:", what)
    else:
        print("FAIL:", what)
        failures += 1

# 1. power guard: real rocm-smi on an idle card (31 W) -> ok
s = make_service(FakeEngine())
check(s.idle_miner_power_ok(), "power guard allows idle card")

# 2. power guard refuses at cap: fake subprocess
orig_run = subprocess.run
class FakeOut:
    def __init__(self, stdout, rc=0):
        self.stdout = stdout
        self.returncode = rc
subprocess.run = lambda *a, **k: FakeOut(json.dumps(
    {"card0": {"Average Graphics Package Power (W)": "250.0",
               "Temperature (Sensor edge) (C)": "41.0"}}))
check(not s.idle_miner_power_ok(), "power guard refuses 250 W >= 180 cap")
subprocess.run = lambda *a, **k: FakeOut(json.dumps(
    {"card0": {"Average Graphics Package Power (W)": "50.0",
               "Temperature (Sensor edge) (C)": "81.0"}}))
check(not s.idle_miner_power_ok(), "power guard refuses 81 C >= 80")
subprocess.run = lambda *a, **k: FakeOut(json.dumps(
    {"card0": {"Average Graphics Package Power (W)": "179.0",
               "Temperature (Sensor edge) (C)": "79.0"}}))
check(s.idle_miner_power_ok(), "power guard allows 179 W / 79 C")
subprocess.run = lambda *a, **k: FakeOut("not json", rc=1)
check(s.idle_miner_power_ok(), "power guard allows when probe fails")
subprocess.run = orig_run

# 3. marker disables
s.idle_miner_marker = "/tmp/idle_miner_test_marker"
open(s.idle_miner_marker, "w").close()
check(s.idle_miner_disabled(), "marker disables")
check(s.idle_miner_start() == "refused", "start refused while marker present")
import os; os.unlink(s.idle_miner_marker)
check(not s.idle_miner_disabled(), "marker removal re-enables")

# 4. busy -> busy
s.status["busy"] = True
check(s.idle_miner_start() == "busy", "start busy when status busy")
s.status["busy"] = False

# 5. not loaded
e = FakeEngine(); e.alive_flag = False
s2 = make_service(e)
check(s2.idle_miner_start() == "not loaded", "start not loaded")

# 6. engine refusal
e = FakeEngine(); e.fail_start = True
s3 = make_service(e)
check(s3.idle_miner_start() == "refused", "start refused on engine ERR")
check(not s3.idle_miner_active, "not active after refusal")

# 7. happy start + stop
e = FakeEngine()
s4 = make_service(e)
check(s4.idle_miner_start() == "mining", "start mining")
check(s4.idle_miner_active and e.starts == 1, "active after start")
check(s4.idle_miner_stop() == "paused", "stop pauses")
check(not s4.idle_miner_active and e.pauses == 1, "inactive after stop")
check(s4.idle_miner_stop() == "idle", "stop when idle is no-op")

# 8. idle_for gate
s5 = make_service(FakeEngine())
s5.last_request_at = time.time()
check(s5.idle_miner_start(idle_for=60) == "busy", "idle_for gate blocks recent request")

# 9. start_idle_miner is a no-op without config
s6 = make_service(FakeEngine())
s6.idle_miner = None
s6.start_idle_miner()  # must not raise / spawn
check(True, "start_idle_miner no-op without config")

# 10. stop clears the active flag even when the pause raises
class RaisingEngine(FakeEngine):
    def idle_pause(self, timeout_ms=10000, timeout=30.0):
        raise RuntimeError("simulated pause fault")
e = RaisingEngine()
s7 = make_service(e)
check(s7.idle_miner_start() == "mining", "start mining before pause fault")
check(s7.idle_miner_stop() == "failed", "stop reports failed when pause raises")
check(not s7.idle_miner_active, "active flag cleared on pause fault")
check(s7.idle_miner_stop() == "idle", "stop after fault is no-op idle")

# 11. mid-session power/temp stop gate (83 C, not 80 C)
subprocess.run = lambda *a, **k: FakeOut(json.dumps(
    {"card0": {"Average Graphics Package Power (W)": "50.0",
               "Temperature (Sensor edge) (C)": "82.0"}}))
check(s.idle_miner_power_stop_ok(), "stop gate allows 82 C")
subprocess.run = lambda *a, **k: FakeOut(json.dumps(
    {"card0": {"Average Graphics Package Power (W)": "50.0",
               "Temperature (Sensor edge) (C)": "83.0"}}))
check(not s.idle_miner_power_stop_ok(), "stop gate stops at 83 C")
subprocess.run = lambda *a, **k: FakeOut(json.dumps(
    {"card0": {"Average Graphics Package Power (W)": "185.0",
               "Temperature (Sensor edge) (C)": "41.0"}}))
check(not s.idle_miner_power_stop_ok(), "stop gate stops at >= 180 W")
subprocess.run = lambda *a, **k: FakeOut("not json", rc=1)
check(s.idle_miner_power_stop_ok(), "stop gate allows when probe fails")
subprocess.run = orig_run

print("FAILURES:", failures)
sys.exit(1 if failures else 0)
