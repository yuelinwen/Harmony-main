"""Write groundtruth_20.bin next to groundtruth_100.bin for every dataset.

usage: prep_gt20.py [DATA_ROOT]     (default ~/Dataset)
groundtruth_100.bin holds nq*100 int64 ids then nq*100 float32 squared L2
distances, each row ascending. The top-20 is the first 20 of each row.
"""
import os
import sys

import numpy as np

root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Dataset")
for ds in sorted(os.listdir(root)):
    res = os.path.join(root, ds, "result")
    src = os.path.join(res, "groundtruth_100.bin")
    if not os.path.exists(src):
        continue
    q = os.path.join(root, ds, "origin", f"{ds}_query.fvecs")
    d = int(np.fromfile(q, dtype=np.int32, count=1)[0])
    nq = os.path.getsize(q) // (4 * (d + 1))
    g = np.fromfile(src, dtype=np.uint8)
    assert g.size == nq * 100 * 12, f"{ds}: groundtruth_100 size"
    ids = g[:nq * 800].view(np.int64).reshape(nq, 100)
    dist = g[nq * 800:].view(np.float32).reshape(nq, 100)
    assert (np.diff(dist.astype(np.float64), axis=1) >= -1e-6 * dist[:, 1:]).all(), f"{ds}: rows not ascending"
    out = os.path.join(res, "groundtruth_20.bin")
    with open(out, "wb") as f:
        f.write(np.ascontiguousarray(ids[:, :20]).tobytes())
        f.write(np.ascontiguousarray(dist[:, :20]).tobytes())
    assert os.path.getsize(out) == nq * 20 * 12
    print(f"{ds}: groundtruth_20.bin ({nq} queries)")
