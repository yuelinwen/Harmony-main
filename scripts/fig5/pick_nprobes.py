"""Pick the 30 nprobe values of one (dataset, k) from a Faiss pilot log.

usage: pick_nprobes.py PILOT_LOG NLIST OUT_FILE [N=30]
The pilot log has lines "Faiss nprobe: P time: T recall: R ...". Faiss IVF
with nlist = sqrt(N) recalls the same as Harmony's exact search (sift np16:
0.8711 vs 0.8718), so its curve tells where recall crosses 80% and ~100%.
Like ADSampling's Figure 5 (recall >= 80% only), the N values run
geometrically from the nprobe where recall reaches 0.80 to the smallest one
where it reaches 0.999 (or the largest tested), rounded to distinct integers.
"""
import math
import re
import sys

log, nlist, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 30
pts = sorted({int(p): float(r) for p, r in
              re.findall(r"Faiss nprobe: (\d+) time: [\d.e+-]+ recall: ([\d.]+)", open(log).read())}.items())
assert len(pts) >= 3, "pilot log has too few points"


def crossing(target):
    """nprobe (real) where recall first reaches target, log-interpolated."""
    for (p0, r0), (p1, r1) in zip(pts, pts[1:]):
        if r0 < target <= r1:
            t = (target - r0) / (r1 - r0)
            return math.exp(math.log(p0) + t * (math.log(p1) - math.log(p0)))
    return pts[0][0] if pts[0][1] >= target else None


lo = crossing(0.80) or pts[0][0]
# Upper end: recall 0.999, or 0.001 below the plateau when the curve flattens
# before that (MSong sits at ~0.998-0.999 from nprobe 64 to 768; points
# spread over the plateau would all land on the same recall).
top = max(r for _, r in pts)
hi = crossing(min(0.999, top - 0.001)) or pts[-1][0]
lo, hi = max(1.0, lo), min(float(nlist), max(hi, lo * 2))
vals = sorted({min(nlist, max(1, round(lo * (hi / lo) ** (i / (N - 1))))) for i in range(N)})
# small ranges collapse after rounding: top up with the nearest unused integers
cand = list(range(max(1, int(lo)), nlist + 1))
while len(vals) < N and len(vals) < len(cand):
    gaps = [(vals[i + 1] - vals[i], i) for i in range(len(vals) - 1)]
    g, i = max(gaps) if gaps else (0, 0)
    if g > 1:
        vals.insert(i + 1, (vals[i] + vals[i + 1]) // 2)
    else:
        vals.append(vals[-1] + 1)
    vals = sorted(set(vals))
open(out, "w").write(" ".join(map(str, vals)) + "\n")
print(f"recall(nprobe) pilot: " + ", ".join(f"{p}:{r:.3f}" for p, r in pts))
print(f"0.80 at ~{lo:.1f}, 0.999 at ~{hi:.1f} -> {len(vals)} nprobes: {' '.join(map(str, vals))}")
