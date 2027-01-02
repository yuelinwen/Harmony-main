// ============================================================================
// Index.h：Index 类的声明。Index 就是 IVF 索引：把所有向量聚成 nlist 个簇，搜索时只看最近的几个簇。
//
// master 用它训练索引、给 worker 发数据、发 query、收结果。
// worker 也有一个 Index 对象，但只用它来存自己那部分向量。
// 具体实现都在 Index.cpp。
// ============================================================================
#ifndef INDEX_H
#define INDEX_H

#include <memory>
#include "Clustering.h"  // k-means 聚类
#include "IVF.h"  // IVF：一个簇
#include "IVFScan.hpp"  // 在一个簇里逐个算距离
#include "common.h"  // 公共类型：距离类型、优化等级等
#include "node.h"  // 三种 worker：Worker、BaseWorker、GroupWorker

namespace harmony {

namespace costplan { struct Request; struct Layout; }  // 新: cost_plan.h

// Index：整个向量索引。
class Index {
   public:
    // 构造函数：只记下参数、分配空间，还没有数据。
    Index(size_t d = 0,  // 维度
          size_t nlist = 0,  // 簇的数量
          size_t nprobe = 0,  // 每个 query 搜几个簇
          MetricType metric = MetricType::METRIC_L2,  // 距离类型，默认 L2
          OptLevel opt_level = OptLevel::OPT_NONE,  // 优化等级，默认不优化
          size_t sub_k = 0,  // 每个向量记录几个邻居（Tribase 留下的）
          size_t sub_nlist = 1,  // 子索引的簇数（Tribase 留下的）
          size_t sub_nprobe = 1,  // 子索引要搜几个簇（Tribase 留下的）
          bool verbose = false,  // 是否打印更多信息
          EdgeDevice edge_device_enabled = EdgeDevice::EDGEDEVIVE_DISABLED  // 是否用“边缘设备”的慢速算法（做对比用）
          );

    // 移动赋值：把另一个索引的数据直接搬过来，不复制
    Index& operator=(Index&& other) noexcept;
    
    // SearchMode：几种切法
    enum class SearchMode {
        BRUTE_FORCE,  // 暴力搜索，不用索引
        ORIGINAL,  // 单机版，不用 worker
        DIVIDE_IVF,  // 只按向量切：每个 worker 管一部分簇（论文里的 baseline）
        DIVIDE_DIM,  // 只按维度切：每个 worker 管一段维度
        DIVIDE_GROUP,  // 混合切：先按向量分给 team，team 内再按维度切（Harmony 的默认）
    };

    // 把切法变成文字，打印和写 CSV 用。mode：切法
    static std::string to_string(SearchMode mode) {
        switch (mode) {
            case SearchMode::BRUTE_FORCE: return "Brute Force";
            case SearchMode::ORIGINAL: return "Original";
            case SearchMode::DIVIDE_IVF: return "Baseline";
            case SearchMode::DIVIDE_DIM: return "Dim     ";
            case SearchMode::DIVIDE_GROUP: return "Group   ";
            default: return "Unknown";
        }
    }

    // Param：一次搜索的全部设置，由 query.cpp 的 Step 14.2 填好。
    struct Param {
        bool orderOptimize = true;  // 是否用“错开顺序”
        SearchMode mode;  // 切法
        bool divideIVFVersionOriginal = false;  // 单机版是否只搜一部分簇
        size_t startIVFId = 0, ivfCount = 0;  // 只搜一部分簇时：从第几个簇开始、搜几个
        size_t block_dim;  // 每个 worker 管几维（目前没用到）
        idx_t* queryCompareSize;  // 每个 query 要比较几个向量（目前没用到）
        idx_t* queryCompareSizePreSum;  // 上面那个数组的前缀和（目前没用到）
        idx_t queryStart;  // 从第几个 query 开始（目前没用到）
        idx_t* listidqueries;  // 每个 query 要搜的簇（目前没用到）
        bool pruning = false;  // 是否剪枝
        bool period = false;  // 是否用“周期式”的次序（参数已注释掉，一直是 false）
        bool fullWarmUp = false;  // 是否用标准答案当阈值
        float* heapTops = nullptr;  // fullWarmUp 时用的阈值，每个 query 一个

        size_t groupCount, teamCount, teamSize;  // group 数、team 数、每个 team 的 worker 数
        bool hardInBalance = false;  // 是否故意制造不均衡
        size_t hardInBalanceTeam;  // 不均衡实验的 team 数
        float hardInBalanceRatio;  // team 内部的不均衡程度
        float hardInBalanceTeamRatio;  // team 之间的不均衡程度
        unsigned hardInBalanceSeed = 42;  // 新: 作者固定用 42。--load_history 换一个种子，当作"过去的 query"
    };
    // ---------- 建索引 ----------
    // train：用 k-means 找出 nlist 个簇中心。n：向量数；codes：向量数据；faiss：是否改用 faiss 训练；lite：是否少迭代几次
    void train(size_t n, const float* codes, bool faiss = false, bool lite = false);

    // 给一批向量找各自最近的那 1 个簇（单线程）。结果写进 distances 和 labels
    void single_thread_nearest_cluster_search(size_t n, const float* queries, float* distances, idx_t* labels);
    // 单机版搜索（单线程，处理 n 个 query）
    void single_thread_search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio, Stats* stats);
    // 单机版搜索，只看编号在 [startIVF, startIVF + ivfCount) 里的簇；返回一共搜了几个簇
    int single_thread_search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio,
                                 Stats* stats, size_t startIVF, size_t ivfCount);
    // 单机版搜索的最简版，不做任何优化（目前没被调用）
    void single_thread_search_simple(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio, Stats* stats);
    // void single_thread_search_worker(size_t n, const float* queries, float* distances, float ratio, Stats* stats, Param* param, float* originalQuery, float* heapTop, idx_t* listidqueries);
    // ---------- 分布式搜索：master 这一边 ----------
    // “只按维度切”的 master
    void single_thread_search_block(size_t n, const float* queries, size_t k, float* distances, idx_t* label);
    // “混合切”的 master，重点看这个
    void search_group_master(size_t n, const float* queries, size_t k, float* distances, idx_t* label);
    // “只按向量切”的 master
    void search_divide_ivf(size_t n, const float* queries, size_t k, float* distances, idx_t* labels);
    // add：把 n 个向量放进各自最近的簇
    void add(size_t n, const float* codes);
    // 只有声明，没有实现
    void add_simple(size_t n, const float* codes);
    // search：搜索的总入口，按切法调用上面的某一个。ratio：搜索比例
    Stats search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio = 1);
    // 保存索引到文件
    void save_index(std::string path) const;
    // 只有声明，没有实现
    void save_index(std::string path, SearchMode mode) const;
    // 从文件加载索引
    void load_index(std::string path);
    // 内容已全部注释掉，什么都不做
    void load_SPANN(std::string path);
    // void initWorkers(size_t workerCount, float* querys, size_t querySize, size_t blockCount, size_t nb);
    // 打印索引的基本信息
    void printIndex();
   
    // preSearch：搜索前把向量分发给所有 worker
    //   nb：向量总数；workerCount：worker 数；blockCount：block 数
    //   warmUpSearchList：预热搜几个簇；warmUpSearchListSize：每个簇取几个向量
    //   param：设置；path：分发时顺便写的文件
    void preSearch(size_t nb, size_t workerCount, size_t blockCount, size_t warmUpSearchList, size_t warmUpSearchListSize, Param* param, std::string path);
    // postSearch：搜索后收集各 worker 的剪枝率
    // 新: 混合切时，收每个 worker 的测量数字
    void postSearch();
    // 新: ADSampling 和 DADE：把所有底库向量和簇中心乘同一个正交矩阵 P。距离不变，只改内存，不改硬盘上的索引
    void rotate(const std::vector<float>& P);
    // 新: --load-aware：数一下这 n 个 query 把每个簇搜了几次（每个 query 搜最近的 nprobe 个簇）
    std::vector<double> countProbes(size_t n, const float* queries, Param* param, size_t workerCount);
    // 新: --cost_plan、--cost-model：估算每种布局的时间并打印，返回最快的布局。在 preSearch 之前调用。代码在 cost_plan.cpp
    costplan::Layout costPlan(const costplan::Request& req, Param* param);
    // Declare other search-related methods
    // get_scanner：按距离类型和优化等级，返回一个“扫描器”（在一批向量里逐个算距离）
    std::unique_ptr<IVFScanBase> get_scanner(MetricType metric, OptLevel opt_level, size_t k, EdgeDevice edge_device_enabled = EdgeDevice::EDGEDEVIVE_DISABLED);

   private:
    // 预热：先在最近的几个簇里粗略搜一遍，得到每个 query 的初始阈值
    void warmUpSearch(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, idx_t* listidqueries);
    // 给每个 query 找最近的 nprobe 个簇，结果放进 listidqueries
    void findNearNprobeOfCentroidIds(size_t n, const float* queries);
    // 新: --load_route：把 query 换一个次序再搜，搜完把结果放回原来的次序
    void searchRouted(size_t n, const float* queries, size_t k, float* distances, idx_t* labels);
   public:
    size_t d;  // 维度
    size_t nlist;  // 簇的数量
    size_t nprobe;  // 每个 query 搜几个簇
    size_t workerCount;  // worker 的数量
    size_t blockCount;  // block 的数量
    size_t blockSize, groupSize;  // 每个 block 有几个 query；每个 group 有几个 query
    MetricType metric;  // 距离类型
    OptLevel opt_level;  // 搜索时用的优化等级
    OptLevel added_opt_level;  // 建索引时用的优化等级

    size_t sub_k;  // 每个向量记录几个邻居（Tribase 留下的）
    size_t sub_nlist;  // 子索引的簇数（Tribase 留下的）
    size_t sub_nprobe;  // 子索引要搜几个簇（Tribase 留下的）

    bool verbose;  // 是否打印更多信息
    EdgeDevice edge_device_enabled;  // 是否用慢速算法
    MyStopWatch uniWatch;  // 总计时器

    std::unique_ptr<IVF[]> lists;             // Represents all clusters, identified by index, each IVF represents a cluster  // 所有的簇，lists[i] 是第 i 个簇
    std::unique_ptr<float[]> centroid_codes;  // Cluster centroids represented as vectors  // 所有簇中心的向量，共 nlist × d 个数
    std::unique_ptr<idx_t[]> centroid_ids;    // Cluster centroid IDs, usually sequential numbers like 1, 2, 3,...  // 簇中心的编号：0, 1, 2, ...
    // std::unique_ptr<tribase::Node[]> nodes;
    std::unique_ptr<float[]> distancesForNQuerys;  // 目前没用到
    idx_t presumeTotalQueryCompareSize = 0;  // 估计所有 query 一共要比较几次，worker 按它准备空间
    // std::vector<std::unique_ptr<float[]>> blockDistancesBuffer;
    std::vector<std::vector<idx_t>> workerSearchBlockOrder;  // Each worker has a corresponding order of block IDs for computation  // “只按维度切”用：每个 worker 依次算哪些 block
    std::vector<std::vector<idx_t>> blockSearchedOrder;  // “只按维度切”用：每个 block 依次经过哪些 worker
    size_t warmUpSearchList = 0;      // Number of clusters to search in warm-up phase  // 预热时搜几个簇
    size_t warmUpSearchListSize = 0;  // Number of vectors to take from each cluster during warm-up  // 预热时每个簇取几个向量

    // idx_t presumeNq = 370, 
    idx_t presumeK = 100;  // 预设 k 最大是 100，用来提前分配空间
    std::vector<std::unique_ptr<float[]>> distancesHeapBuffer;  // “只按向量切”用：每个 worker 发回的距离
    std::vector<std::unique_ptr<idx_t[]>> labelsHeapBuffer;  // “只按向量切”用：每个 worker 发回的编号

    // idx_t threashHold = INT_MAX;
    bool blockMalloc = false;  // Whether distanceForNQuerys represents just one block or all blocks  // 目前没用到

    std::unique_ptr<float[]> originalQuery;  // worker 用：收到的完整 query（切维度之前）
    // std::unique_ptr<float[]> heapTops;

    // std::unique_ptr<float[]> distanceHeapForBlock;
    // std::unique_ptr<idx_t[]> idHeapForBlock;
    Param* param;  // 当前这次搜索的设置

    SearchOrder groupSearchOrder, blockSearchOrder;  // team 之间的次序（先算哪个 group）；team 内部的次序（先算哪个 block）
    vector<size_t> beginIVFs;  // beginIVFs[t]：team t 从第几个簇开始
    vector<size_t> ivfCounts;  // ivfCounts[t]：team t 有几个簇
    // ---- 新: load-aware（load_aware.h） ----
    std::vector<int> listTeam;  // --load-aware：每个簇属于哪个 team（从 1 开始），代替上面的两个范围
    bool loadRoute = false;     // --load_route
    bool probesKnown = false;   // listidqueries 已经算好了，search_group_master 不用再算
    // 新: 这个 team 有没有这个簇。没打开 load-aware 时，和作者的一样按编号的范围判断
    bool inTeam(size_t list, size_t teamId) const {
        return loadAware ? listTeam[list] == (int)teamId
                         : list >= beginIVFs[teamId] && list < beginIVFs[teamId] + ivfCounts[teamId];
    }
    std::unique_ptr<idx_t[]> listidqueries;  // 每个 query 要搜的簇编号，n 行 nprobe 列，从近到远
    double trainTime = 0, addTime = 0, preSearchTime = 0;  // 训练时间、加入向量的时间、分发数据的时间（秒）
    // ---- 新: 测量 ----
    // 每个 worker 的数字，postSearch 里收到
    std::vector<WorkerStat> lastWorkerStats;
    // 阈值松多少：发给 team 的阈值，比它算完后的阈值大百分之几。每一轮一个数
    std::vector<float> sentThreshold;
    std::vector<double> stalenessSum;
    std::vector<double> stalenessMax;
    std::vector<long long> stalenessCount;
    // 没有阈值可用的 query 数（前面没找够 k 个）
    std::vector<long long> noBoundCount;
};

}  // namespace harmony

#endif  // INDEX_H
