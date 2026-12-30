#!/usr/bin/env python3
"""Forensic analysis of qhash-idle diagnostic JSONL (rejects.jsonl).

Re-checks every share record independently of the miner's own
verification: rebuilds the header from the record, recomputes the
QHash (NumPy, same independent implementation as test_strict_pool.py),
compares the hash and the target, and classifies each record.

Usage:
  python3 analyze_rejects.py rejects.jsonl [--want-rejects] [--verbose]
  python3 analyze_rejects.py rejects.jsonl --csv rejects.csv

Output classes (per record, first failing check wins):
  ok                    hash recomputed, meets target, matches recorded hash
  hash_mismatch         recomputed hash != recorded final_hash_hex
  over_target           recomputed hash > target
  header_mismatch       header_hex nonce bytes != nonce_hex (LE)
  ntime_mismatch        header ntime bytes != ntime_hex
  malformed             missing/bad fields, bad hex lengths
  uncheckable           no header/target (e.g. send_failed with no hash)

Summary: outcome counts, error-reason histogram for rejects,
stale-job heuristic (job_id != current_job_id), and per-job tables.
Exit code: 0 if every rejected record is hash-valid and meets the
target, 1 if any rejected record fails the independent re-check.
"""
import argparse, collections, json, math, struct, sys

sys.path.insert(0, ".")
import test_strict_pool as tsp  # independent NumPy QHash + header builder

def load(path):
    recs = []
    for ln, line in enumerate(open(path, errors="replace"), 1):
        line = line.strip()
        if not line:
            continue
        try:
            recs.append((ln, json.loads(line)))
        except json.JSONDecodeError as e:
            recs.append((ln, {"_bad_json": str(e), "_raw": line}))
    return recs

def check_record(r):
    if "_bad_json" in r or "outcome" not in r:
        return "malformed", "unparseable or not a share record"
    for f in ("header_hex", "target_hex", "nonce_hex", "final_hash_hex", "ntime_hex"):
        if f not in r or not isinstance(r[f], str):
            return "malformed", f"missing {f}"
    try:
        header = bytes.fromhex(r["header_hex"])
        target = bytes.fromhex(r["target_hex"])
        recorded_hash = bytes.fromhex(r["final_hash_hex"])
        nonce = bytes.fromhex(r["nonce_hex"])
    except ValueError:
        return "malformed", "bad hex"
    if len(header) != 80 or len(target) != 32 or len(recorded_hash) != 32 or len(nonce) != 4:
        return "malformed", "wrong field lengths"
    if header[76:80] != nonce:
        return "header_mismatch", "header nonce bytes != nonce_hex"
    if struct.pack("<I", int(r["ntime_hex"], 16)) != header[68:72]:
        return "ntime_mismatch", "header ntime bytes != ntime_hex"
    recomputed = tsp.qhash(header)
    if recomputed != recorded_hash:
        return "hash_mismatch", f"recomputed {recomputed.hex()} != recorded {recorded_hash.hex()}"
    if int.from_bytes(recomputed, "little") > int.from_bytes(target, "big"):
        return "over_target", "recomputed hash exceeds target"
    return "ok", ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--want-rejects", action="store_true",
                    help="exit 1 if no rejected records present")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    recs = load(a.path)
    shares = [(ln, r) for ln, r in recs if "outcome" in r]
    print(f"lines {len(recs)}, share records {len(shares)}")
    by_outcome = collections.Counter(r["outcome"] for _, r in shares)
    for k in sorted(by_outcome):
        print(f"  {k}: {by_outcome[k]}")
    reasons = collections.Counter()
    verdicts = collections.Counter()
    stale = 0
    rows = []
    bad_rejects = 0
    for ln, r in shares:
        verdict, why = check_record(r)
        verdicts[verdict] += 1
        is_reject = r["outcome"] == "rejected"
        if is_reject:
            reasons[r.get("error") or "(no error recorded)"] += 1
            if r.get("current_job_id") and r["current_job_id"] != r.get("job_id"):
                stale += 1
            if verdict != "ok":
                bad_rejects += 1
        rows.append((ln, r.get("outcome"), r.get("job_id"), r.get("nonce_hex"),
                     r.get("error"), verdict, why,
                     r.get("current_job_id"), r.get("meets_target")))
        if a.verbose and (is_reject or verdict != "ok"):
            print(f"  line {ln} {r.get('outcome')} job={r.get('job_id')} "
                  f"nonce={r.get('nonce_hex')} verdict={verdict} {why} "
                  f"error={r.get('error')!r} current_job={r.get('current_job_id')}")
    print("verdicts:", dict(sorted(verdicts.items())))
    if reasons:
        print("reject reasons:")
        for reason, n in reasons.most_common():
            print(f"  {n:4d}  {reason}")
    print(f"rejects on a job that had already changed (stale heuristic): {stale}")
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["line", "outcome", "job_id", "nonce_hex", "error",
                        "verdict", "why", "current_job_id", "meets_target"])
            w.writerows(rows)
        print(f"wrote {a.csv}")
    if a.want_rejects and by_outcome.get("rejected", 0) == 0:
        print("FAIL: no rejected records found")
        return 1
    if bad_rejects:
        print(f"FAIL: {bad_rejects} rejected record(s) failed independent re-check")
        return 1
    print("OK: all rejected records are hash-valid and meet the target "
          "(rejection is pool-side, not a hash/target bug)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
