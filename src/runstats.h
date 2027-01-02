// 新: 整个文件都是新加的。runstats.h：测量代码（作者原来没有）。收集每个 worker 的计数，并打印一次运行的汇总。
//
// 作者的 GroupWorker 本来就统计了等待时间、计算时间和剪枝数量，但打印开关是关的（utils.h 的 printSwitch）。
// 这里不打开那个开关，而是让每个 worker 在搜索结束后把数字发给 master，由 master 统一输出：
//   worker：GroupWorker::search 的最后  → gatherWorkerStats
//   master：Index::postSearch           → gatherWorkerStats
// 发送在 query_time 计时结束之后，所以不影响测到的时间。只有 group 切法（默认）会统计。
#ifndef RUNSTATS_H
#define RUNSTATS_H

#include <mpi.h>
#include <sys/resource.h>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace harmony {

// 一个 block 在 team 里最多经过几个 worker。超过的都算进最后一格，不会越界
static const int kMaxChainPos = 16;

// 一个 worker 搜索完后上报的数字。
// ByPos 数组按“位置”分开统计：位置 p = 这个 block 已经被 p 个 worker 算过（从 0 开始）。
struct WorkerStat {
    double waitTime = 0;           // 等待和传输的时间（秒）
    double searchTime = 0;         // 算距离的时间（秒）
    double totalTime = 0;          // 总时间（秒）
    long long totalSkip = 0;       // 收到时已经被剪掉的数量
    long long totalCompare = 0;    // 一共要比较几次
    long long bytesFwd = 0;        // 传给下一个 worker 的字节数
    long long maxRssKb = 0;        // 内存最高用了多少（KB）
    long long teamId = 0;          // 第几个 team（从 1 开始）
    long long rankInsideTeam = 0;  // team 里的第几个 worker（从 1 开始）
    long long blockDim = 0;        // 这个 worker 负责几维
    long long skipByPos[kMaxChainPos] = {0};       // 前面的 worker 已经剪掉的数量
    long long compareByPos[kMaxChainPos] = {0};    // 要比较的数量
    long long prunedByPos[kMaxChainPos] = {0};     // 在这个位置被剪掉的数量
    long long dimsEvalByPos[kMaxChainPos] = {0};   // 真正算了几维
    long long bytesByPos[kMaxChainPos] = {0};      // 传给下一个 worker 的字节数
    long long heapBytesByPos[kMaxChainPos] = {0};  // 最后一个 worker 发给 master 的 top-k 字节数

    // 这个 worker 一共算了几维
    long long dimsEval() const {
        long long sum = 0;
        for (int p = 0; p < kMaxChainPos; p++) {
            sum += dimsEvalByPos[p];
        }
        return sum;
    }
};

// 当前进程内存最高用了多少（KB）
inline long long maxRssKb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (long long)ru.ru_maxrss;  // Linux 的单位是 KB
}

// 把所有 worker 的 WorkerStat 收到 master。每个进程都要调用一次。
// 返回：master 得到 workerCount + 1 个（[0] 是 master 自己，不用），worker 得到空的
inline std::vector<WorkerStat> gatherWorkerStats(const WorkerStat& mine, int rank, int worldSize) {
    std::vector<WorkerStat> all(worldSize);
    MPI_Gather(&mine, sizeof(WorkerStat), MPI_BYTE, all.data(), sizeof(WorkerStat), MPI_BYTE, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        all.clear();
    }
    return all;
}

// 打印一次运行的汇总，方便脚本读取：
//   HSTATS 一行：QPS、召回率、计算量、传输量、时间分解、内存
//   HPRUNE 每个位置一行：剪枝率（论文 6.3.3 的表 3）
// all：gatherWorkerStats 的结果；nq：query 数；queryTime：搜索时间（秒）；recall：召回率
inline void printRunStats(const std::vector<WorkerStat>& all, size_t nq, double queryTime, float recall) {
    if (all.size() < 2) {
        return;
    }
    size_t workers = all.size() - 1;

    double waitSum = 0, searchSum = 0, otherSum = 0, searchMax = 0;
    long long dimOps = 0, candOffered = 0, bytesFwd = 0, rssKb = 0;
    long long skipSum = 0, compareSum = 0;
    for (size_t r = 1; r < all.size(); r++) {
        const WorkerStat& s = all[r];
        waitSum += s.waitTime;
        searchSum += s.searchTime;
        otherSum += s.totalTime - s.waitTime - s.searchTime;
        searchMax = std::max(searchMax, s.searchTime);
        skipSum += s.totalSkip;
        compareSum += s.totalCompare;
        dimOps += s.dimsEval();
        bytesFwd += s.bytesFwd;
        rssKb = std::max(rssKb, s.maxRssKb);
        // 同一个 team 的 worker 比较的是同一批向量，所以每个 team 只数第一个 worker
        if (s.rankInsideTeam == 1) {
            candOffered += s.totalCompare;
        }
    }
    double searchMean = searchSum / (double)workers;
    // 注意：这里的 busy_skew 是 最大 ÷ 平均；runs.csv 里的是 最大 ÷ 最小
    double busySkew = (searchMean > 0) ? (searchMax / searchMean) : 0;
    double pruneRate = (compareSum > 0) ? ((double)skipSum / (double)compareSum) : 0;

    printf("HSTATS qps=%.3f latency_ms=%.4f recall=%.6f dim_ops=%lld bytes_fwd=%lld "
           "cand_offered=%lld busy_skew=%.4f comm_time=%.4f compute_time=%.4f "
           "other_time=%.4f mem_mb=%lld prune_rate=%.4f\n",
           (double)nq / queryTime, queryTime / (double)nq * 1000.0, (double)recall, dimOps, bytesFwd, candOffered,
           busySkew, waitSum / (double)workers, searchMean, otherSum / (double)workers, rssKb / 1024, pruneRate);

    // 位置 0 前面没有 worker，剪枝率一定是 0，可以用来检查统计有没有错
    long long blockDim = all[1].blockDim;
    for (int pos = 0; pos < kMaxChainPos; pos++) {
        long long skip = 0, compare = 0;
        for (size_t r = 1; r < all.size(); r++) {
            skip += all[r].skipByPos[pos];
            compare += all[r].compareByPos[pos];
        }
        if (compare == 0) {
            continue;
        }
        printf("HPRUNE pos=%d dims=%lld skip=%lld compare=%lld rate=%.4f\n", pos, (long long)pos * blockDim, skip,
               compare, (double)skip / (double)compare);
    }
    fflush(stdout);
}

// 每个 worker 打印一行（--result_diag）。all：gatherWorkerStats 的结果
inline void printWorkerStats(const std::vector<WorkerStat>& all) {
    for (size_t r = 1; r < all.size(); r++) {
        const WorkerStat& s = all[r];
        printf("HWORKER node=%zu dims=%lld search=%.6f wait=%.6f total=%.6f rss_mb=%lld\n", r, s.dimsEval(),
               s.searchTime, s.waitTime, s.totalTime, s.maxRssKb / 1024);
    }
    fflush(stdout);
}

// 算一段数据的 FNV-1a 哈希，用来比较两次运行的结果是否一样。p：数据；n：几个字节；h：初始值
inline unsigned long long fnv1a(const void* p, size_t n, unsigned long long h = 1469598103934665603ULL) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// 搜索结果的哈希。一个 query 内部的先后不影响结果。labels：结果编号；nq：query 数；k：top-k 的 k
inline unsigned long long hashLabels(const int64_t* labels, size_t nq, size_t k) {
    unsigned long long h = 1469598103934665603ULL;
    for (size_t q = 0; q < nq; q++) {
        unsigned long long perQuery = 0;
        for (size_t j = 0; j < k; j++) {
            perQuery += fnv1a(&labels[q * k + j], sizeof(int64_t));
        }
        h = fnv1a(&perQuery, sizeof(perQuery), h);
    }
    return h;
}

}  // namespace harmony

#endif
