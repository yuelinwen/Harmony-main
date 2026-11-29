"""Collect a run_suite.sh result folder into one JSON (runs on vdb1).
usage: extract_suite.py RESULT_DIR > summary.json
Output: {dataset: {"sweep": {layout: {nprobe: stats}}, "abl": {...},
                   "skew": {...}, "faiss": {nprobe: {recall, qps, time}}, "nq": n}}
stats are the HSTATS fields plus "hprune" (pruned share per chain position,
from the raw skip/compare counts) and "busy_skew" (max/min busy time, from
runs.csv, which is what the result pages plot).

Adapted from the Harmony-o version (commit 63f30fe): datasets, nprobes and
layouts are read from the log names instead of being fixed, so a partial
suite (e.g. only sift, or NPS="16") extracts too."""
import csv
import json
import os
import re
import sys

OUT = sys.argv[1]
LOG = os.path.join(OUT, "logs")
runs = list(csv.DictReader(open(os.path.join(OUT, "measurements", "runs.csv"))))
LOGS = sorted(os.listdir(LOG))


def parse(path):
    txt = open(path).read()
    m = re.search(r"^HSTATS (.*)$", txt, re.M)
    if not m:
        raise SystemExit("no HSTATS in " + path)
    h = {k: float(v) for k, v in (kv.split("=") for kv in m.group(1).split())}
    h["hprune"] = [int(sk) / int(cp) if int(cp) else 0.0
                   for sk, cp in re.findall(r"^HPRUNE .* skip=(\d+) compare=(\d+) ", txt, re.M)]
    rows = [r for r in runs if r["qps"] == "%.3f" % h["qps"] and r["recall"] == "%.6f" % h["recall"]]
    if len(rows) != 1:
        raise SystemExit("%s: %d runs.csv rows match" % (path, len(rows)))
    h["busy_skew"] = float(rows[0]["busy_skew"])
    h["nq"] = int(rows[0]["nq"])
    return h


out = {}
for name in LOGS:
    m = re.match(r"^(.+?)_(1x4|2x2|4x1)_np(\d+)\.log$", name)
    if m:
        ds, lay, np = m.groups()
        out.setdefault(ds, {"sweep": {}, "abl": {}, "skew": {}, "faiss": {}})
        out[ds]["sweep"].setdefault(lay, {})[np] = parse(os.path.join(LOG, name))
        continue
    m = re.match(r"^(.+?)_abl_(\w+)\.log$", name)
    if m:
        ds, a = m.groups()
        out.setdefault(ds, {"sweep": {}, "abl": {}, "skew": {}, "faiss": {}})
        out[ds]["abl"][a] = parse(os.path.join(LOG, name))
        continue
    m = re.match(r"^(.+?)_skew_w([\d.]+)\.log$", name)
    if m:
        ds, r = m.groups()
        out.setdefault(ds, {"sweep": {}, "abl": {}, "skew": {}, "faiss": {}})
        out[ds]["skew"][r] = parse(os.path.join(LOG, name))

for ds, d in out.items():
    nqs = {s["nq"] for g in (*d["sweep"].values(), d["abl"], d["skew"]) for s in g.values()}
    if len(nqs) != 1:
        raise SystemExit("%s: runs disagree on nq: %s" % (ds, sorted(nqs)))
    d["nq"] = nqs.pop()

for name in LOGS:
    m = re.match(r"^(.+?)_faiss_np(\d+)\.log$", name)
    if not m:
        continue
    ds, np = m.groups()
    txt = open(os.path.join(LOG, name)).read()
    f = re.findall(r"Faiss nprobe: (\d+) time: ([\d.e-]+) recall: ([\d.]+)", txt)
    if not f:
        raise SystemExit("no faiss line in " + name)
    _, t, r = f[-1]
    if ds not in out:
        raise SystemExit("faiss log for %s but no harmony runs to take nq from" % ds)
    out[ds]["faiss"][np] = {"time": float(t), "recall": float(r), "qps": out[ds]["nq"] / float(t)}

json.dump(out, sys.stdout, indent=1)
