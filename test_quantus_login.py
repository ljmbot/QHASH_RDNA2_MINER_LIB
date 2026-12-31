#!/usr/bin/env python3
"""Quantus (Unmineable) login-protocol connectivity diagnostic.

The quantus.unmineable.com pool does NOT speak Yiimp stratum
(mining.subscribe / mining.authorize -> -32601 "Unsupported Quantus
method"). It speaks the login/job protocol used by DoriMiner:

  -> {"id":1,"method":"login","params":{"agent":...,"login":"WALLET.WORKER","pass":...}}
  <- {"id":1,"error":null,"result":{"id":SESSION,"job":{...},"extensions":["keepalive"],"status":"OK"}}
  <- {"jsonrpc":"2.0","method":"job","params":{"clean_jobs":true,"job":{...}}}
  -> {"id":N,"method":"keepalived","params":{"id":SESSION}}   (if extension advertised)
  -> {"id":N,"method":"submit","params":{"id":SESSION,"job_id":...,"nonce":"<128 hex>","result":"<128 hex>"}}

Job shape: {"difficulty": <number|string>, "extranonce": "<hex>",
            "job_id": "...", "mining_hash": "<32 bytes hex>", "target": "<hex>"}.
Shares are Poseidon2 over mining_hash[32] || nonce[64]; this tool only
checks connectivity/handshake/job flow -- it never submits a share, so
it is safe to run without the GPU or the Strata engine.

Usage:
  python3 test_quantus_login.py [--seconds 20]
      [--host quantus.unmineable.com] [--port 3333]
      [--login 'ETH:0x...WORKER'] [--pass x] [--agent qtc_idle-diag/1.0]
Exit 0 = logged in and saw at least one job. Non-zero otherwise.
"""
import argparse, json, socket, sys, time


def recv_line(sock, buf, timeout):
    sock.settimeout(timeout)
    while b"\n" not in buf:
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            return None, buf
        if not chunk:
            return "", buf
        buf += chunk
    line, _, rest = buf.partition(b"\n")
    return line.decode(errors="replace").rstrip("\r"), rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="quantus.unmineable.com")
    ap.add_argument("--port", type=int, default=3333)
    ap.add_argument("--login", default="ETH:0x6db419366db23ff19b0210875da466c393962b69.LLM")
    ap.add_argument("--pass", dest="password", default="x")
    ap.add_argument("--agent", default="qtc_idle-diag/1.0")
    ap.add_argument("--seconds", type=int, default=20)
    a = ap.parse_args()

    try:
        sock = socket.create_connection((a.host, a.port), timeout=10)
    except OSError as e:
        print(f"FAIL: connect {a.host}:{a.port}: {e}")
        return 1
    buf = b""
    print(f"connected {a.host}:{a.port}")
    sock.sendall((json.dumps({"id": 1, "method": "login", "params": {
        "agent": a.agent, "login": a.login, "pass": a.password}}) + "\n").encode())
    line, buf = recv_line(sock, buf, 15)
    if not line:
        print("FAIL: no login reply (timeout/EOF)")
        return 1
    print("login reply:", line[:600])
    try:
        resp = json.loads(line)
    except json.JSONDecodeError:
        print("FAIL: login reply is not JSON")
        return 1
    if resp.get("error"):
        print(f"FAIL: login rejected: {resp['error']}")
        return 1
    result = resp.get("result") or {}
    session = result.get("id")
    if not session:
        print("FAIL: login reply has no session id")
        return 1
    keepalive = "keepalive" in (result.get("extensions") or [])
    print(f"logged in: session={session} keepalive_extension={keepalive}")

    jobs = 0
    def show_job(job, source):
        nonlocal jobs
        jobs += 1
        print(f"job[{source}] #{jobs}: job_id={job.get('job_id')} "
              f"difficulty={job.get('difficulty')} "
              f"extranonce={job.get('extranonce')} "
              f"mining_hash={str(job.get('mining_hash'))[:32]}... "
              f"target={str(job.get('target'))[:32]}...")

    if result.get("job"):
        show_job(result["job"], "login")

    deadline = time.time() + a.seconds
    next_keepalive = time.time() + 30
    next_id = 2
    while time.time() < deadline:
        wait = min(5.0, max(0.1, deadline - time.time()))
        if keepalive and time.time() >= next_keepalive:
            sock.sendall((json.dumps({"id": next_id, "method": "keepalived",
                                 "params": {"id": session}}) + "\n").encode())
            print(f"keepalived id={next_id}")
            next_id += 1
            next_keepalive = time.time() + 30
        line, buf = recv_line(sock, buf, wait)
        if line is None:
            continue
        if not line:
            print("FAIL: connection closed by pool")
            return 1
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            print("non-JSON line:", line[:200])
            continue
        if msg.get("method") == "job":
            job = (msg.get("params") or {}).get("job")
            if job:
                show_job(job, "push")
            else:
                print("job push without job object:", line[:200])
        elif msg.get("id") == next_id - 1 and msg.get("method") is None:
            # keepalived reply: DoriMiner accepts result.status == "KEEPALIVED"
            print("keepalived reply:", line[:200])
        else:
            print("other line:", line[:300])
    sock.close()
    print(f"done: {jobs} job(s) seen")
    return 0 if jobs else 1


if __name__ == "__main__":
    sys.exit(main())
