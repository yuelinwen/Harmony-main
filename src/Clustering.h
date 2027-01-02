// ============================================================================
// Clustering.h：k-means 聚类的声明。它把所有向量分成 nlist 个簇，得到每个簇的中心。
// 具体实现在 Clustering.cpp。
// ============================================================================
#pragma once

#include <eigen3/Eigen/Dense>
#include <memory>
#include <random>
#include <vector>

#include "common.h"
#include "utils.h"

namespace harmony {

// ClusteringParameters：k-means 的参数（Index::train 会改掉其中几个）
struct ClusteringParameters {
    int niter = 25;  // 迭代几次
    int seed = 1234;  // 随机种子
    int max_points_per_centroid = 256;  // 平均每个簇最多用几个向量来训练
    MetricType metric = MetricType::METRIC_L2;    // 距离类型
};

// Clustering：做一次 k-means
class Clustering {
   public:
    // 构造函数。d：维度；nlist：簇的数量；verbose：是否打印进度；cp：参数
    Clustering(size_t d, size_t nlist, bool verbose = false, const ClusteringParameters& cp = ClusteringParameters());
    // 训练。n：向量数；candidate_codes：向量数据
    void train(size_t n, const float* candidate_codes);
    // 取出簇中心（新分配一块内存，用完要自己释放）
    float* get_centroids() const;
    // 取出簇中心，写到 centroid_codes 指定的地方
    void get_centroids(float* centroid_codes) const;

   private:
    size_t d;  // 维度
    size_t nlist;  // 簇的数量
    bool verbose;  // 是否打印进度
    ClusteringParameters cp;  // 参数

    std::vector<float> centroids;  // 所有簇中心，共 nlist × d 个数

    // 向量太多时，随机抽一部分来训练。n：会被改成抽样后的数量；sampling_codes：输出抽到的向量
    void subsample_training_set(size_t& n, const float* candidate_codes, float*& sampling_codes);
    // 随机选 nlist 个向量，当最初的簇中心
    void initialize_centroids(size_t n, const float* candidate_codes);
    // 迭代一次：每个向量找最近的簇中心，再重新算每个簇的中心
    void update_centroids(size_t n, const float* candidate_codes);
    // 给簇中心加一点点扰动（目前没被调用）
    void apply_centroid_perturbations();
};

}  // namespace tribase