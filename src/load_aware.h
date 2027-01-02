#pragma once
// 新: 整个文件都是新加的。load-aware：按工作量把簇分给各个 team（论文图 3、4.2.1 和 6.2.2 节）。作者的代码没有实现这部分。
//
// 原来的 Harmony：按簇的编号分。例如 1000 个簇、2 个 team：簇 1-500 给 team 1，簇 501-1000 给 team 2。
// 问题：如果很多 query 都要搜簇 1-500，team 1 很忙，team 2 没事做，总时间由最忙的 team 决定。
//
// --load-aware   分簇（Balancer）
//   Step 1  估计每个簇的工作量 = 被 query 搜到几次 × 簇里有几个向量
//           次数从过去的 query 里数（--load_history 文件）；没有这个文件，就随机抽 1000 个底库向量当作 query
//   Step 2  从工作量最大的簇开始，每次分给现在工作量最少的 team
//           每个 team 最多存"平均数 × --load_quota"个向量，免得某台机器内存不够
//   例：4 个簇的工作量是 50、30、20、10，分给 2 个 team：
//       簇        给谁      team 1 共    team 2 共
//       50        team 1    50           0
//       30        team 2    50           30
//       20        team 2    50           50
//       10        team 1    60           50
//
// --load_route   query 先去哪个 team（route）。要和 --load-aware 一起用
//   Harmony 里，一个 group 的 query 依次搜每个 team，前一个 team 找到的结果能帮后一个 team 剪枝。
//   所以让每个 query 先去存着它最近的那些簇的 team：阈值一开始就比较小，后面剪得更多。
//   论文只提到会调整 query 的分配（load-aware routing），没有写怎么做，这个规则是我们定的。
//
// 和 --cost-model 一起用时：先对每种 team 数各分一次簇，再估算每种布局的时间，选最快的（cost_plan.h）。

#include <cstddef>
#include <cstdint>
#include <vector>

namespace harmony {

inline bool loadAware = false;  // --load-aware。每个进程从同样的命令行参数里读，所以都一样

namespace loadaware {

// 两个数都用来看 team（或 worker）之间忙得均不均匀。x：每个 team 的工作量
double imbalance(const std::vector<double>& x);  // 标准差 ÷ 平均数，0 = 完全一样
double peak(const std::vector<double>& x);       // 最忙的 ÷ 平均数，1 = 完全一样

// 作者原来的分法：按簇的编号分成连续的几段。返回每个簇属于哪个 team（team 从 1 开始）
std::vector<int> contiguous(size_t nlist, size_t teams);

// 把每个簇的数字（工作量或向量数）按 team 加起来。team：每个簇属于哪个 team；返回值第 0 格是 team 1
std::vector<double> perTeam(const std::vector<int>& team, const std::vector<double>& what, size_t teams);

// --load_route：决定 query 的新次序。返回值 rows：rows[i] = 第 i 行放哪个 query（从 0 开始），每个 group 的行数一样多。
//   probes     每个 query 要搜的 nprobe 个簇，从近到远
//   n          有几个 query
//   team       每个簇属于哪个 team
//   firstTeam  每个 group 第一个搜的是哪个 team
std::vector<size_t> route(const int64_t* probes, size_t n, size_t nprobe, const std::vector<int>& team,
                          const std::vector<size_t>& firstTeam);

// master 用它来分簇
struct Balancer {
    double quota = 1.1;        // --load_quota：一个 team 最多存平均数的几倍
    std::vector<double> size;  // 每个簇有几个向量
    std::vector<double> load;  // 每个簇的工作量，占全部的几分之几（加起来是 1）

    // Step 1：算出 load。probes：每个簇被搜到几次
    void start(const std::vector<double>& probes);
    // Step 2：把簇分给 teams 个 team，返回每个簇属于哪个 team（从 1 开始）
    std::vector<int> plan(size_t teams) const;
};

}  // namespace loadaware
}  // namespace harmony
