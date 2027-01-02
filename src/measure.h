// 新: 整个文件都是新加的。measure.h：测量代码（作者原来没有）。把一次运行的测量结果写进 CSV，用的是 Harmony 自己的 CsvWriter。
//
// 每次运行会在 dir 里追加 6 个文件，用 run_id 对应：
//   runs.csv                 每次运行一行：QPS、召回率、计算量、传输量、内存
//   dims_evaluated.csv       每个位置算了几维，占不剪枝时的百分之几
//   candidates_per_hop.csv   每个位置还剩几个向量
//   bytes_per_hop.csv        每个位置传了几个字节
//   busy_skew.csv            每个 worker 的计算、等待时间和计算量（看负载是否均匀）
//   threshold_staleness.csv  每一轮用的阈值比最后的阈值松多少
// 列名里的 bvec = team 数，bdim = 每个 team 的 worker 数，hop_id = 位置（这里从 1 开始）。
#ifndef MEASURE_H
#define MEASURE_H

#include <unistd.h>

#include <ctime>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

#include "load_aware.h"
#include "runstats.h"
#include "utils.h"

namespace harmony {

//   all             gatherWorkerStats 的结果
//   staleness...    Index 里统计的阈值差距，每一轮一个数
//   variant         方法的名字，例如 baseline
//   dir             CSV 放在哪个文件夹
//   其余            这次运行的参数和结果
inline void writeMeasurements(const std::vector<WorkerStat>& all, const std::vector<double>& stalenessSum,
                              const std::vector<double>& stalenessMax, const std::vector<long long>& stalenessCount,
                              const std::vector<long long>& noBoundCount, const std::string& variant, size_t teamCount,
                              size_t teamSize, size_t groupCount, size_t blockCount, size_t nprobe, size_t k, size_t nq,
                              size_t d, double queryTime, float recall, const std::string& dir) {
    if (all.size() < 2) {
        return;  // 这种切法没有统计
    }
    std::filesystem::create_directories(dir);

    // run_id = 时间 + 进程号，每次运行都不同
    char stamp[32];
    time_t now = time(nullptr);
    struct tm tmv;
    localtime_r(&now, &tmv);
    strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H:%M:%S", &tmv);
    const std::string runId = std::format("{}-{}", stamp, getpid());

    // 每个文件前 6 列都一样
    auto headers = [](std::vector<std::string> columns) {
        columns.insert(columns.begin(), {"run_id", "variant", "bvec", "bdim", "nprobe", "k"});
        return columns;
    };
    auto writeId = [&](CsvWriter& writer) { writer << runId << variant << teamCount << teamSize << nprobe << k; };
    // 百分比 a / b；b 是 0 时返回 0
    auto percent = [](double a, double b) { return b > 0 ? 100.0 * a / b : 0.0; };

    // Step 1：把所有 worker 的数字按位置加起来
    WorkerStat sum;
    for (size_t r = 1; r < all.size(); r++) {
        for (int p = 0; p < kMaxChainPos; p++) {
            sum.skipByPos[p] += all[r].skipByPos[p];
            sum.prunedByPos[p] += all[r].prunedByPos[p];
            sum.compareByPos[p] += all[r].compareByPos[p];
            sum.bytesByPos[p] += all[r].bytesByPos[p];
            sum.heapBytesByPos[p] += all[r].heapBytesByPos[p];
            sum.dimsEvalByPos[p] += all[r].dimsEvalByPos[p];
        }
        sum.bytesFwd += all[r].bytesFwd;
        sum.maxRssKb = std::max(sum.maxRssKb, all[r].maxRssKb);
    }
    int hops = 0;  // 一共用到几个位置
    for (int p = 0; p < kMaxChainPos; p++) {
        if (sum.compareByPos[p] > 0) {
            hops = p + 1;
        }
    }

    // Step 2：计算量
    {
        CsvWriter writer(dir + "/dims_evaluated.csv",
                         headers({"hop_id", "dims_evaluated", "dims_no_pruning", "pct_of_no_pruning"}), true, false);
        for (int p = 0; p < hops; p++) {
            long long noPruning = sum.compareByPos[p] * all[1].blockDim;
            writeId(writer);
            writer << p + 1 << sum.dimsEvalByPos[p] << noPruning
                   << std::format("{:.4f}", percent(sum.dimsEvalByPos[p], noPruning)) << std::endl;
        }
    }

    // Step 3：还剩几个向量。reached = 到达时没被剪掉；alive = 离开时没被剪掉；forwarded = 传出去几个
    {
        CsvWriter writer(dir + "/candidates_per_hop.csv",
                         headers({"hop_id", "reached", "alive", "skipped_pct", "forwarded"}), true, false);
        for (int p = 0; p < hops; p++) {
            long long reached = sum.compareByPos[p] - sum.skipByPos[p];
            writeId(writer);
            writer << p + 1 << reached << reached - sum.prunedByPos[p]
                   << std::format("{:.4f}", 100.0 - percent(reached, sum.compareByPos[0]))
                   << sum.bytesByPos[p] / (long long)sizeof(float) << std::endl;
        }
    }

    // Step 4：传输量
    {
        CsvWriter writer(dir + "/bytes_per_hop.csv",
                         headers({"hop_id", "bytes_fwd", "bytes_per_query", "heap_bytes"}), true, false);
        for (int p = 0; p < hops; p++) {
            writeId(writer);
            writer << p + 1 << sum.bytesByPos[p] << std::format("{:.2f}", (double)sum.bytesByPos[p] / (double)nq)
                   << sum.heapBytesByPos[p] << std::endl;
        }
    }

    // Step 5：每个 worker 的时间和计算量。run_skew = 最忙的计算时间 ÷ 最闲的计算时间
    double busyMin = all[1].searchTime, busyMax = all[1].searchTime;
    for (size_t r = 2; r < all.size(); r++) {
        busyMin = std::min(busyMin, all[r].searchTime);
        busyMax = std::max(busyMax, all[r].searchTime);
    }
    double runSkew = busyMin > 0 ? busyMax / busyMin : 0.0;
    {
        CsvWriter writer(
            dir + "/busy_skew.csv",
            headers({"worker", "row", "col", "busy_s", "total_s", "idle_pct", "other_pct", "run_skew", "dims"}), true,
            false);
        for (size_t r = 1; r < all.size(); r++) {
            const WorkerStat& s = all[r];
            writeId(writer);
            writer << r << s.teamId << s.rankInsideTeam << std::format("{:.6f}", s.searchTime)
                   << std::format("{:.6f}", s.totalTime) << std::format("{:.2f}", percent(s.waitTime, s.totalTime))
                   << std::format("{:.2f}", percent(s.totalTime - s.waitTime - s.searchTime, s.totalTime))
                   << std::format("{:.4f}", runSkew) << s.dimsEval() << std::endl;
        }
    }

    // Step 6：阈值松多少
    double staleSum = 0;
    long long staleCount = 0;
    {
        CsvWriter writer(dir + "/threshold_staleness.csv",
                         headers({"round", "mean_pct", "worst_pct", "queries", "no_bound"}), true, false);
        for (size_t r = 0; r < stalenessSum.size(); r++) {
            staleSum += stalenessSum[r];
            staleCount += stalenessCount[r];
            writeId(writer);
            writer << r + 1 << std::format("{:.4f}", percent(stalenessSum[r], stalenessCount[r]))
                   << std::format("{:.4f}", 100.0 * stalenessMax[r]) << stalenessCount[r] << noBoundCount[r]
                   << std::endl;
        }
    }

    // Step 7：这次运行的汇总
    long long dimOps = 0;
    for (int p = 0; p < hops; p++) {
        dimOps += sum.dimsEvalByPos[p];
    }
    size_t groupSize = nq / groupCount;         // 一个 group 有几个 query
    size_t blockSize = groupSize / blockCount;  // 一个 block 有几个 query
    CsvWriter writer(dir + "/runs.csv",
                     headers({"nq", "d", "workers", "qps", "latency_ms", "recall", "dim_ops", "bytes_fwd",
                              "cand_offered", "busy_skew", "stale_mean_pct", "mem_mb", "group", "block", "group_size",
                              "block_size"}),
                     true, false);
    writeId(writer);
    writer << nq << d << all.size() - 1 << std::format("{:.3f}", (double)nq / queryTime)
           << std::format("{:.4f}", queryTime / (double)nq * 1000.0) << std::format("{:.6f}", recall) << dimOps
           << sum.bytesFwd << sum.compareByPos[0] << std::format("{:.4f}", runSkew)
           << std::format("{:.4f}", percent(staleSum, staleCount)) << sum.maxRssKb / 1024 << groupCount << blockCount
           << groupSize << blockSize << std::endl;
}

// --load-aware：打印一行 HLOAD，看搜索时负载到底均不均匀。
//   team_...     每个 team 算了多少维
//   worker_...   每个 worker 算了多少维
//   busy_...     每个 worker 计算了几秒
// imbalance = 标准差 ÷ 平均，0 最好；peak = 最大 ÷ 平均，1 最好
inline void printLoad(const std::vector<WorkerStat>& all, size_t teamCount, size_t teamSize) {
    std::vector<double> teamDims(teamCount, 0), dims, busy;
    for (size_t r = 1; r < all.size(); r++) {
        dims.push_back((double)all[r].dimsEval());
        busy.push_back(all[r].searchTime);
        teamDims[(r - 1) / teamSize] += dims.back();
    }
    printf("HLOAD team_imbalance=%.4f team_peak=%.4f worker_imbalance=%.4f worker_peak=%.4f "
           "busy_imbalance=%.4f busy_peak=%.4f\n",
           loadaware::imbalance(teamDims), loadaware::peak(teamDims), loadaware::imbalance(dims),
           loadaware::peak(dims), loadaware::imbalance(busy), loadaware::peak(busy));
}

}  // namespace harmony

#endif
