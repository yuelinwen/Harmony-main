"""新: 整个文件都是新加的。把 run_suite.sh 的日志汇总成一张表。

用法：python3 extract_suite.py 结果文件夹
输出：结果文件夹/summary.csv，每个实验一行。重复几次时，时间类的数字取中位数，并写出 QPS 的最小和最大值。

列的意思：
  section     faiss / even / skew0.8 / noprune / blocksend / noopt / build
  method      作者的 Harmony：1xN = Harmony-dimension，Nx1 = Harmony-vector，其他 = Harmony
              我们加的方法：adsampling、dade-stripe、dade-stripe-compact，后面可以带 +load-aware、+route、+cost-model
  layout      team 数 x 每个 team 的 worker 数。auto:2x4 = --cost-model 自动选了 2x4
  speedup     QPS ÷ 同一个 nprobe 的 Faiss QPS
  compute_s、comm_s、other_s   每个 worker 平均的计算、等待和传输、其他时间（论文 6.3.1）
  busy_skew   最忙的 worker 的计算时间 ÷ 平均
  train_s、add_s   建索引的时间：训练簇中心、放入向量（论文 6.4.1，只有 build 有）
  prune_pct   第 1、2、3…… 个 worker 收到时，已经被剪掉的百分比（论文 6.3.3）
"""
import csv
import os
import re
import sys
from statistics import median

out = sys.argv[1]
NAME = re.compile(r"(.+)_(\w+)_np(\d+)_k(\d+)_r(\d+)\.log$")
COLUMNS = ["dataset", "section", "method", "layout", "k", "nprobe", "reps", "qps", "qps_min", "qps_max", "recall",
           "speedup", "latency_ms", "compute_s", "comm_s", "other_s", "busy_skew", "dim_ops", "bytes_fwd", "mem_mb",
           "prune_pct", "train_s", "add_s"]


def fields(line):
    """把 'HSTATS a=1 b=2' 变成 {'a': 1.0, 'b': 2.0}"""
    return {k: float(v) for k, v in (kv.split("=") for kv in line.split()[1:])}


def method(layout, variant):
    if layout == "single":
        return "Faiss"
    if variant != "baseline":
        return variant
    teams, size = map(int, layout.split("x"))
    return "Harmony-dimension" if teams == 1 else "Harmony-vector" if size == 1 else "Harmony"


# Step 1：读每个日志。runs[(数据集, 实验, 方法, 布局, k, nprobe)] = 每次重复的结果
runs, bad = {}, []
picked = {}  # 和 runs 的键一样：--cost-model 选了哪些布局
logs = os.path.join(out, "logs")
for ds in sorted(os.listdir(logs)):
    for name in sorted(os.listdir(os.path.join(logs, ds))):
        m = NAME.match(name)
        if not m:
            continue
        section, layout, nprobe, k, _ = m.groups()
        section, _, variant = section.partition("@")  # 例如 even@adsampling；没写方法就是 baseline
        variant = variant or "baseline"
        with open(os.path.join(logs, ds, name), errors="replace") as f:
            lines = f.read().splitlines()
        if layout == "single":
            found = [fields(x) for x in lines if x.startswith("HFAISS ")]
            for r in found:
                runs.setdefault((ds, section, variant, layout, int(k), int(r["nprobe"])), []).append(r)
        else:
            found = [fields(x) for x in lines if x.startswith("HSTATS ")]
            t = [f"{a}x{b}" for a, b in re.findall(r"^cost_model: this run uses --team (\d+) --group \d+ --block (\d+)",
                                                   "\n".join(lines), re.M)]
            if found and t:
                picked.setdefault((ds, section, variant, layout, int(k), int(nprobe)), set()).update(t)
            for r in found:
                r["prune"] = [fields(x)["rate"] for x in lines if x.startswith("HPRUNE ")]
                runs.setdefault((ds, section, variant, layout, int(k), int(nprobe)), []).append(r)
        if section == "build":  # Harmony 打印 "train elapsed: 1.23s"，Faiss 打印 "train: 1.23s"
            for key in ("train", "add"):
                t = [float(y[1]) for y in (re.match(rf"{key}(?: elapsed)?: ([\d.]+)s", x) for x in lines) if y]
                for r in found:
                    r[key] = t[0] if t else 0.0
        if not found:
            bad.append(f"{ds}/{name}")

# Step 2：取中位数，写成一行
rows = []
for (ds, section, variant, layout, k, nprobe), rs in sorted(runs.items()):
    mid = lambda key: median(r[key] for r in rs)
    auto = picked.get((ds, section, variant, layout, k, nprobe))
    row = {"dataset": ds, "section": section, "method": method(layout, variant),
           "layout": "auto:" + "/".join(sorted(auto)) if auto else layout, "k": k,
           "nprobe": nprobe,
           "reps": len(rs), "qps": f"{mid('qps'):.1f}", "qps_min": f"{min(r['qps'] for r in rs):.1f}",
           "qps_max": f"{max(r['qps'] for r in rs):.1f}", "recall": f"{mid('recall'):.4f}"}
    faiss = runs.get((ds, "faiss", "baseline", "single", k, nprobe))
    if faiss and section == "even":
        row["speedup"] = f"{mid('qps') / median(r['qps'] for r in faiss):.2f}"
    if section == "build":
        row.update(train_s=f"{mid('train'):.2f}", add_s=f"{mid('add'):.2f}")
    if layout != "single":
        row.update(latency_ms=f"{mid('latency_ms'):.4f}", compute_s=f"{mid('compute_time'):.4f}",
                   comm_s=f"{mid('comm_time'):.4f}", other_s=f"{mid('other_time'):.4f}",
                   busy_skew=f"{mid('busy_skew'):.3f}", dim_ops=int(mid("dim_ops")), bytes_fwd=int(mid("bytes_fwd")),
                   mem_mb=int(mid("mem_mb")),
                   prune_pct=" ".join(f"{100 * median(p):.2f}" for p in zip(*(r["prune"] for r in rs))))
    rows.append(row)

# Step 3：写 CSV，并打印主要的几列
path = os.path.join(out, "summary.csv")
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, COLUMNS)
    w.writeheader()
    w.writerows(rows)
SHOW = ["dataset", "section", "method", "layout", "nprobe", "qps", "recall", "speedup", "busy_skew", "prune_pct"]
width = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) if rows else len(c) for c in SHOW}
for r in [{c: c for c in SHOW}] + rows:
    print("  ".join(str(r.get(c, "")).ljust(width[c]) for c in SHOW).rstrip())
print(f"{len(rows)} 行 → {path}")
if bad:
    print("没有结果的日志：" + "，".join(bad))
