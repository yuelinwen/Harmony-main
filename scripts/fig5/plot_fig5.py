"""Build the Figure-5-style HTML page from extract_fig5.py outputs.

usage: plot_fig5.py OUT.html SUBTITLE EXTRACT.json [EXTRACT.json ...]
Each EXTRACT.json is a <STAMP>-fig5.json written by extract_fig5.py (one per
cluster). Rows of all files are merged; the page template sits next to this
script (fig5_template.html). Only recall >= 80% is plotted, as in the paper;
the table view lists every run.
"""
import json
import os
import sys

out, subtitle, *inputs = sys.argv[1:]
rows = []
for p in inputs:
    for r in json.load(open(p)):
        rows.append({k: r[k] for k in ("dataset", "k", "interface", "nprobe", "recall", "qps")})
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig5_template.html")).read()
data = {"meta": {"subtitle": subtitle}, "rows": rows}
open(out, "w").write(tpl.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
print(f"{out}: {len(rows)} runs from {len(inputs)} file(s)")
