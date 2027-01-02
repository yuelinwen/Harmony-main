// 新: 整个文件都是新加的。load-aware 的计算部分，说明见 load_aware.h
#include "load_aware.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace harmony {
namespace loadaware {

static double sumOf(const std::vector<double>& x) { return std::accumulate(x.begin(), x.end(), 0.0); }

double imbalance(const std::vector<double>& x) {
    const double mean = sumOf(x) / x.size();
    double square = 0;
    for (double v : x) square += (v - mean) * (v - mean) / x.size();
    return mean > 0 ? std::sqrt(square) / mean : 0;
}

double peak(const std::vector<double>& x) {
    const double sum = sumOf(x);
    return sum > 0 ? *std::max_element(x.begin(), x.end()) * x.size() / sum : 1;
}

std::vector<int> contiguous(size_t nlist, size_t teams) {
    std::vector<int> team(nlist);
    for (size_t l = 0; l < nlist; l++) team[l] = (int)std::min(l / (nlist / teams), teams - 1) + 1;
    return team;
}

std::vector<double> perTeam(const std::vector<int>& team, const std::vector<double>& what, size_t teams) {
    std::vector<double> sum(teams, 0);
    for (size_t l = 0; l < team.size(); l++) sum[team[l] - 1] += what[l];
    return sum;
}

std::vector<size_t> route(const int64_t* probes, size_t n, size_t nprobe, const std::vector<int>& team,
                          const std::vector<size_t>& firstTeam) {
    const size_t G = firstTeam.size(), teams = *std::max_element(firstTeam.begin(), firstTeam.end());

    // Step 1：给每个 query 和每个 group 打分。最近的簇得 1 分，第 2 近得 1/2 分，第 3 近得 1/3 分……
    // 分数加给存着这个簇的 team。group 的分数 = 它第一个搜的 team 的分数
    // 例：3 个最近的簇分别在 team 2、team 1、team 2 → team 1 得 0.5 分，team 2 得 1 + 0.33 = 1.33 分
    std::vector<double> score(n * G);
#pragma omp parallel for
    for (size_t q = 0; q < n; q++) {
        std::vector<double> held(teams + 1, 0);
        for (size_t r = 0; r < nprobe; r++)
            if ((size_t)team[probes[q * nprobe + r]] <= teams) held[team[probes[q * nprobe + r]]] += 1.0 / (r + 1);
        for (size_t g = 0; g < G; g++) score[q * G + g] = held[firstTeam[g]];
    }

    // Step 2：query 按编号的次序选，每个 query 选还没满的 group 里分数最高的。每个 group 放 n / G 个 query
    std::vector<size_t> group(n), rows(n), used(G, 0);
    for (size_t q = 0; q < n; q++) {
        size_t best = G;
        for (size_t g = 0; g < G; g++)
            if (used[g] < n / G && (best == G || score[q * G + g] > score[q * G + best])) best = g;
        group[q] = best;
        used[best]++;
    }

    // Step 3：排出新的次序。group 1 的 query 放最前面，然后是 group 2……；同一个 group 里仍按编号排
    std::vector<size_t> next(G);
    for (size_t g = 0; g < G; g++) next[g] = g * (n / G);
    for (size_t q = 0; q < n; q++) rows[next[group[q]]++] = q;
    return rows;
}

void Balancer::start(const std::vector<double>& probes) {
    load.resize(size.size());
    for (size_t l = 0; l < size.size(); l++) load[l] = probes[l] * size[l];
    const double sum = sumOf(load);
    if (sum > 0)
        for (double& v : load) v /= sum;
}

std::vector<int> Balancer::plan(size_t teams) const {
    const size_t nlist = size.size();
    const double room = quota * sumOf(size) / teams;  // 一个 team 最多存几个向量
    // 簇按工作量从大到小排
    std::vector<size_t> order(nlist);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return load[a] > load[b]; });
    std::vector<double> work(teams, 0), stored(teams, 0);  // 每个 team 现在的工作量、存了几个向量
    std::vector<int> team(nlist);
    for (size_t l : order) {
        // 还放得下的 team 里，选工作量最少的；一样少（例如没有 query 搜到的簇）就选存得最少的
        size_t best = teams;
        for (size_t a = 0; a < teams; a++) {
            if (stored[a] + size[l] > room) continue;
            if (best == teams || work[a] < work[best] || (work[a] == work[best] && stored[a] < stored[best])) best = a;
        }
        // 每个 team 都放不下了：给存得最少的
        if (best == teams) best = std::min_element(stored.begin(), stored.end()) - stored.begin();
        team[l] = (int)best + 1;
        work[best] += load[l];
        stored[best] += size[l];
    }
    return team;
}

}  // namespace loadaware
}  // namespace harmony
