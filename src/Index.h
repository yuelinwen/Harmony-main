#ifndef INDEX_H
#define INDEX_H

#include <memory>
#include "Clustering.h"
#include "IVF.h"
#include "IVFScan.hpp"
#include "common.h"
#include "node.h"

namespace harmony {

namespace costplan { struct Request; struct Layout; }  // cost_plan.h

class Index {
   public:
    Index(size_t d = 0,
          size_t nlist = 0,
          size_t nprobe = 0,
          MetricType metric = MetricType::METRIC_L2,
          OptLevel opt_level = OptLevel::OPT_NONE,
          size_t sub_k = 0,
          size_t sub_nlist = 1,
          size_t sub_nprobe = 1,
          bool verbose = false,
          EdgeDevice edge_device_enabled = EdgeDevice::EDGEDEVIVE_DISABLED
          );

    Index& operator=(Index&& other) noexcept;
    
    enum class SearchMode {
        BRUTE_FORCE,
        ORIGINAL,
        DIVIDE_IVF,
        DIVIDE_DIM,
        DIVIDE_GROUP,
    };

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

    struct Param {
        bool orderOptimize = true;
        SearchMode mode;
        bool divideIVFVersionOriginal = false;
        size_t startIVFId = 0, ivfCount = 0;
        size_t block_dim;
        idx_t* queryCompareSize;
        idx_t* queryCompareSizePreSum;
        idx_t queryStart;
        idx_t* listidqueries;
        bool pruning = false;
        bool period = false;
        bool fullWarmUp = false;
        float* heapTops = nullptr;

        size_t groupCount, teamCount, teamSize;
        bool hardInBalance = false;
        size_t hardInBalanceTeam;
        float hardInBalanceRatio;
        float hardInBalanceTeamRatio;
        unsigned hardInBalanceSeed = 42;  // 作者固定用 42。--load_history 换一个种子，当作"过去的 query"
    };
    void train(size_t n, const float* codes, bool faiss = false, bool lite = false);

    void single_thread_nearest_cluster_search(size_t n, const float* queries, float* distances, idx_t* labels);
    void single_thread_search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio, Stats* stats);
    int single_thread_search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio,
                                 Stats* stats, size_t startIVF, size_t ivfCount);
    void single_thread_search_simple(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio, Stats* stats);
    // void single_thread_search_worker(size_t n, const float* queries, float* distances, float ratio, Stats* stats, Param* param, float* originalQuery, float* heapTop, idx_t* listidqueries);
    void single_thread_search_block(size_t n, const float* queries, size_t k, float* distances, idx_t* label);
    void search_group_master(size_t n, const float* queries, size_t k, float* distances, idx_t* label);
    void search_divide_ivf(size_t n, const float* queries, size_t k, float* distances, idx_t* labels);
    void add(size_t n, const float* codes);
    void add_simple(size_t n, const float* codes);
    Stats search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio = 1);
    void save_index(std::string path) const;
    void save_index(std::string path, SearchMode mode) const;
    void load_index(std::string path);
    void load_SPANN(std::string path);
    // void initWorkers(size_t workerCount, float* querys, size_t querySize, size_t blockCount, size_t nb);
    void printIndex();
   
    void preSearch(size_t nb, size_t workerCount, size_t blockCount, size_t warmUpSearchList, size_t warmUpSearchListSize, Param* param, std::string path);
    void postSearch();
    // ADSampling 和 DADE：把所有底库向量和簇中心乘同一个正交矩阵 P。距离不变，只改内存，不改硬盘上的索引
    void rotate(const std::vector<float>& P);
    // --load-aware：数一下这 n 个 query 把每个簇搜了几次（每个 query 搜最近的 nprobe 个簇）
    std::vector<double> countProbes(size_t n, const float* queries, Param* param, size_t workerCount);
    // --cost_plan、--cost-model：估算每种布局的时间并打印，返回最快的布局。在 preSearch 之前调用。代码在 cost_plan.cpp
    costplan::Layout costPlan(const costplan::Request& req, Param* param);
    // Declare other search-related methods
    std::unique_ptr<IVFScanBase> get_scanner(MetricType metric, OptLevel opt_level, size_t k, EdgeDevice edge_device_enabled = EdgeDevice::EDGEDEVIVE_DISABLED);

   private:
    void warmUpSearch(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, idx_t* listidqueries);
    void findNearNprobeOfCentroidIds(size_t n, const float* queries);
    // --load_route：把 query 换一个次序再搜，搜完把结果放回原来的次序
    void searchRouted(size_t n, const float* queries, size_t k, float* distances, idx_t* labels);
   public:
    size_t d;
    size_t nlist;
    size_t nprobe;
    size_t workerCount;
    size_t blockCount;
    size_t blockSize, groupSize;
    MetricType metric;
    OptLevel opt_level;
    OptLevel added_opt_level;

    size_t sub_k;
    size_t sub_nlist;
    size_t sub_nprobe;

    bool verbose;
    EdgeDevice edge_device_enabled;
    MyStopWatch uniWatch;

    std::unique_ptr<IVF[]> lists;             // Represents all clusters, identified by index, each IVF represents a cluster
    std::unique_ptr<float[]> centroid_codes;  // Cluster centroids represented as vectors
    std::unique_ptr<idx_t[]> centroid_ids;    // Cluster centroid IDs, usually sequential numbers like 1, 2, 3,...
    // std::unique_ptr<tribase::Node[]> nodes;
    std::unique_ptr<float[]> distancesForNQuerys;
    idx_t presumeTotalQueryCompareSize = 0;
    // std::vector<std::unique_ptr<float[]>> blockDistancesBuffer;
    std::vector<std::vector<idx_t>> workerSearchBlockOrder;  // Each worker has a corresponding order of block IDs for computation
    std::vector<std::vector<idx_t>> blockSearchedOrder;
    size_t warmUpSearchList = 0;      // Number of clusters to search in warm-up phase
    size_t warmUpSearchListSize = 0;  // Number of vectors to take from each cluster during warm-up

    // idx_t presumeNq = 370, 
    idx_t presumeK = 100;
    std::vector<std::unique_ptr<float[]>> distancesHeapBuffer;
    std::vector<std::unique_ptr<idx_t[]>> labelsHeapBuffer;

    // idx_t threashHold = INT_MAX;
    bool blockMalloc = false;  // Whether distanceForNQuerys represents just one block or all blocks

    std::unique_ptr<float[]> originalQuery;
    // std::unique_ptr<float[]> heapTops;

    // std::unique_ptr<float[]> distanceHeapForBlock;
    // std::unique_ptr<idx_t[]> idHeapForBlock;
    Param* param;

    SearchOrder groupSearchOrder, blockSearchOrder;
    vector<size_t> beginIVFs;
    vector<size_t> ivfCounts;
    // ---- load-aware（load_aware.h） ----
    std::vector<int> listTeam;  // --load-aware：每个簇属于哪个 team（从 1 开始），代替上面的两个范围
    bool loadRoute = false;     // --load_route
    bool probesKnown = false;   // listidqueries 已经算好了，search_group_master 不用再算
    // 这个 team 有没有这个簇。没打开 load-aware 时，和作者的一样按编号的范围判断
    bool inTeam(size_t list, size_t teamId) const {
        return loadAware ? listTeam[list] == (int)teamId
                         : list >= beginIVFs[teamId] && list < beginIVFs[teamId] + ivfCounts[teamId];
    }
    std::unique_ptr<idx_t[]> listidqueries;
    double trainTime = 0, addTime = 0, preSearchTime = 0;
    // ---- 测量 ----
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
