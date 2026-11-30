"""Collect one run_fig5.sh experiment into a flat table (runs on the master VM).

usage: extract_fig5.py STAMP [RESULT_ROOT]      (default ~/expirementresult)
Reads RESULT_ROOT/<STAMP>-fig5-<interface>/logs/<ds>_k<k>_np<nprobe>.log and
writes RESULT_ROOT/<STAMP>-fig5.json (list of rows) and .csv. Each row:
dataset, k, interface, nprobe, recall, r2, and every HSTATS field (qps,
latency_ms, dim_ops, bytes_fwd, cand_offered, busy_skew, comm_time,
compute_time, other_time, mem_mb, prune_rate). Runs without a result line are
listed as missing, never dropped silently.
"""
import csv
import glob
import json
import os
import re
import sys

stamp = sys.argv[1]
root = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/expirementresult")
rows, missing = [], []
for folder in sorted(glob.glob(os.path.join(root, f"{stamp}-fig5-*"))):
    iface = os.path.basename(folder)[len(f"{stamp}-fig5-"):]
    for log in sorted(glob.glob(os.path.join(folder, "logs", "*.log"))):
        m = re.match(r"(.+)_k(\d+)_np(\d+)\.log$", os.path.basename(log))
        if not m:
            continue
        ds, k, np_ = m.group(1), int(m.group(2)), int(m.group(3))
        txt = open(log, errors="replace").read()
        r = re.search(r"^recall: ([\d.eE+-]+) r2: ([\d.eE+-]+)", txt, re.M)
        h = re.search(r"^HSTATS (.*)$", txt, re.M)
        if not r or not h:
            missing.append(f"{iface} {ds} k={k} np={np_}")
            continue
        row = {"dataset": ds, "k": k, "interface": iface, "nprobe": np_,
               "recall": float(r.group(1)), "r2": float(r.group(2))}
        for kv in h.group(1).split():
            key, val = kv.split("=")
            if key != "recall":
                row[key] = float(val)
        rows.append(row)
rows.sort(key=lambda x: (x["dataset"], x["k"], x["interface"], x["nprobe"]))
json.dump(rows, open(os.path.join(root, f"{stamp}-fig5.json"), "w"), indent=1)
if rows:
    keys = list(rows[0].keys())
    with open(os.path.join(root, f"{stamp}-fig5.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
print(f"{len(rows)} runs extracted, {len(missing)} missing")
for m in missing:
    print("missing:", m)
