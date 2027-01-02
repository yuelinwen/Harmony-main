// ============================================================================
// stats.h：一次搜索的统计信息（时间、召回率、剪枝数量等），以及打印、写 CSV。
// ============================================================================
#pragma once
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

#include "common.h"
#include "utils.h"

namespace harmony {
// Stats：一次搜索的统计信息
class Stats {
   public:
    size_t total_count;  // 一共有几个向量要比较

    // 三角剪枝跳过的数量（Tribase 用）
    // triangle part
    size_t skip_triangle_count;  // 太靠近簇中心，跳过的数量
    size_t skip_triangle_large_count;  // 太远离簇中心，跳过的数量

    // 邻居剪枝的数量（Tribase 用）
    // subNN part
    size_t check_subnn_L2_ele_count;  // L2：一共检查了几个邻居
    size_t check_subnn_IP_ele_count;  // 内积：一共检查了几个邻居
    size_t check_subnn_L2_count;  // L2：检查了几次
    size_t check_subnn_IP_count;  // 内积：检查了几次
    size_t skip_subnn_L2_count;  // L2：跳过了几个向量
    size_t skip_subnn_IP_count;  // 内积：跳过了几个向量

    size_t simi_update_count;  // top-k 被更新了几次
    size_t dis_calculate_count;  // 真正算了几次距离

    size_t nlist;  // 簇的数量
    size_t nq, nb, d, k;  // query 数、向量数、维度、top-k 的 k
    size_t nprobe;  // 每个 query 搜几个簇
    std::string mode;  // 切法的名字

    bool divideIVF, disableOrderOptimize, pruning, blockSend;  // 是否只按向量切（没有赋值）；是否关掉错开顺序；是否剪枝；是否阻塞式发送
    size_t block, worker, group, team;  // block 数、worker 数、group 数、team 数
    double blockVersionSpeedUpWithOriginal;  // 目前没用到

    double faiss_query_time;  // faiss 的搜索时间（秒）
    double query_time, original_time;  // 我们的搜索时间；用来对比的时间（秒）
    double trainTime, addTime, preSearchTime, inBalanceRatio, inBalanceRatioTeam;  // 训练、加入向量、分发数据的时间；team 内部和 team 之间的不均衡程度
    double brute_ratio;  // 暴力搜索的比例
    OptLevel opt_level;  // 优化等级

    double recall, recall_loose;  // 召回率；宽松的召回率（目前没用到）
    double r2;  // 距离总和比标准答案大多少，0 表示一样好
    double variance;  // 每个簇被搜次数的标准差，越大说明越不均匀
    float simi_ratio;  // 搜索比例
    char* nodeList;  // 目前没用到

    // 下面这些由 summary() 算出来
    // summary
   private:
    float pruning_triangle;  // 三角剪枝（近）的比例（%）
    float pruning_triangle_large;  // 三角剪枝（远）的比例（%）
    float pruning_subnn_L2;  // L2 邻居剪枝的比例（%）
    float pruning_subnn_IP;  // 内积邻居剪枝的比例（%）
    float check_subnn_L2;  // L2：平均每次检查几个邻居
    float check_subnn_IP;  // 内积：平均每次检查几个邻居

    float simi_update_rate;  // top-k 被更新的比例（%）

    float time_speedup;  // 和 faiss 相比的速度（%），100 表示一样快
    float pruning_speedup;  // 因为剪枝，少算了多少（%），100 表示没有少算

   public:
    // 把所有计数清零
    void reset() {
        total_count = 0;
        skip_triangle_count = 0;
        skip_triangle_large_count = 0;
        check_subnn_L2_ele_count = 0;
        check_subnn_IP_ele_count = 0;
        check_subnn_L2_count = 0;
        check_subnn_IP_count = 0;
        skip_subnn_L2_count = 0;
        skip_subnn_IP_count = 0;
        simi_update_count = 0;
    }

    // 构造函数：计数清零
    Stats() { reset(); }

    // 根据计数，算出各种比例
    void summary() {
        dis_calculate_count = total_count - skip_triangle_count - skip_triangle_large_count - skip_subnn_L2_count - skip_subnn_IP_count;
        simi_update_rate = dis_calculate_count == 0 ? 0 : 100.0 * simi_update_count / dis_calculate_count;
        pruning_triangle = skip_triangle_count == 0 ? 0 : 100.0 * skip_triangle_count / total_count;
        pruning_triangle_large = skip_triangle_large_count == 0 ? 0 : 100.0 * skip_triangle_large_count / total_count;
        pruning_subnn_L2 = skip_subnn_L2_count == 0 ? 0 : 100.0 * skip_subnn_L2_count / total_count;
        pruning_subnn_IP = skip_subnn_IP_count == 0 ? 0 : 100.0 * skip_subnn_IP_count / total_count;
        check_subnn_IP = check_subnn_IP_count == 0 ? 0 : 1.0 * check_subnn_IP_ele_count / check_subnn_IP_count;
        check_subnn_L2 = check_subnn_L2_count == 0 ? 0 : 1.0 * check_subnn_L2_ele_count / check_subnn_L2_count;

        time_speedup = query_time == 0 ? 0 : 100.0 * faiss_query_time / query_time;
        pruning_speedup = dis_calculate_count == 0 ? 0 : 100.0 * total_count / dis_calculate_count;
    }

    // 打印结果
    void print() {
        summary();
        std::cout << std::format("nprobe:{} opt_level: {} simi_ratio: {}\n", nprobe, static_cast<int>(opt_level), simi_ratio)
                //   << std::format("tri: {}({:.2f}%) tri_large: {}({:.2f}%) subnn_L2: {}({:.2f}%) subnn_IP: {}({:.2f}%)\n", skip_triangle_count, pruning_triangle, skip_triangle_large_count, pruning_triangle_large, skip_subnn_L2_count, pruning_subnn_L2, skip_subnn_IP_count, pruning_subnn_IP)
                //   << std::format("simi_update_rate: {:.2f}% check_L2: {} check_IP: {}\n", simi_update_rate, check_subnn_L2, check_subnn_IP)
                  << std::format("time_speedup: {:.2f}% pruning_speedup: {:.2f}% faiss_query_time: {:.6f} query_time: {:.6f}\n", time_speedup, pruning_speedup, faiss_query_time, query_time)
                  << std::format("recall: {} r2: {}\n", recall, r2);
    }

    // 写进 CSV（旧的格式，目前没被调用）。filename：文件名；append：是否接着写；dataset：数据集名字
    void toCsv(std::string filename, bool append, std::string dataset = "Unknown") {
        CsvWriter writer(filename,  // 写 CSV 的工具
                         {"dataset", "nlist", "nprobe", "opt_level", "simi_ratio",
                          "tri", "tri_large", "subnn_L2", "subnn_IP", "simi_update_rate",
                          "check_L2", "check_IP",
                          "time_speedup", "pruning_speedup", "query_time",
                          "recall", "r2"},
                         append, false);
        summary();
        writer << dataset << nlist << nprobe << static_cast<int>(opt_level) << simi_ratio
               << skip_triangle_count << skip_triangle_large_count << skip_subnn_L2_count << skip_subnn_IP_count << simi_update_rate / 100
               << check_subnn_L2 << check_subnn_IP
               << time_speedup / 100 << pruning_speedup / 100 << query_time
               << recall << r2 << std::endl;
    }
    // 写进 CSV（query.cpp 用的是这个）。参数同上
    void myToCsv(std::string filename, bool append, std::string dataset = "Unknown") {
        CsvWriter writer(filename,  // 写 CSV 的工具
                         {"dataset", "mode", "nb", "nq", "d", "nlist", "nprobe", "k", "divideIVF", "orderOptimize", "UnblockSend", "cut", "block", "worker",
                          "group", "team", 
                          "time_speedup", "query_time", "original_time",
                          "recall", "r2", "variance", "train_time", "add_time", "preSearch_time", "ratio", "teamRatio", "brute_ratio"},
                         append, false);
        summary();
        writer << dataset << mode << nb << nq << d << nlist << nprobe << k <<  divideIVF << !disableOrderOptimize << !blockSend << pruning << block << worker 
               << group << team
               << time_speedup << query_time << original_time
               << recall << r2 << variance << trainTime << addTime << preSearchTime << inBalanceRatio << inBalanceRatioTeam << brute_ratio << std::endl;
    }
};

// 把每个线程的统计信息加在一起。stats：每个线程各一份
inline Stats mergeStats(std::vector<Stats>& stats) {
    Stats merged;  // 加起来的结果
    for (auto& s : stats) {
        merged.total_count += s.total_count;
        merged.skip_triangle_count += s.skip_triangle_count;
        merged.skip_triangle_large_count += s.skip_triangle_large_count;
        merged.check_subnn_L2_ele_count += s.check_subnn_L2_ele_count;
        merged.check_subnn_IP_ele_count += s.check_subnn_IP_ele_count;
        merged.check_subnn_L2_count += s.check_subnn_L2_count;
        merged.check_subnn_IP_count += s.check_subnn_IP_count;
        merged.skip_subnn_L2_count += s.skip_subnn_L2_count;
        merged.skip_subnn_IP_count += s.skip_subnn_IP_count;
        merged.simi_update_count += s.simi_update_count;
    }
    return merged;
}
}  // namespace tribase