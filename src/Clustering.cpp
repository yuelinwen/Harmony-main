// ============================================================================
// Clustering.cpp：k-means 聚类的实现，由 Index::train 调用。
//
// train() 的步骤：
//   Step 1  向量太多就随机抽一部分
//   Step 2  随机选 nlist 个向量当最初的簇中心
//   Step 3  反复迭代：每个向量找最近的簇中心 → 用簇里向量的平均值当新的簇中心
// ============================================================================
#include "Clustering.h"

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace harmony {

// 构造函数：记下参数，簇中心先全部设成 0
Clustering::Clustering(size_t d, size_t nlist, bool verbose, const ClusteringParameters& cp)
    : d(d), nlist(nlist), verbose(verbose), cp(cp), centroids(nlist * d, 0.0f) {}

// 训练。n：向量数；candidate_codes：向量数据
void Clustering::train(size_t n, const float* candidate_codes) {
    // Step 1：抽样
    float* sampling_codes = nullptr;  // 抽到的向量；没有抽样时是空的
    const float* sampled_codes = candidate_codes;  // 实际用来训练的向量
    subsample_training_set(n, candidate_codes, sampling_codes);

    // If subsampling actually allocated memory, update sampled_codes to point to the new sampled data
    if (sampling_codes != nullptr) {
        sampled_codes = sampling_codes;
    }

    // Start timing
    auto start = std::chrono::high_resolution_clock::now();  // 开始时间

    // Step 2：选最初的簇中心
    initialize_centroids(n, sampled_codes);

    // End timing
    auto end = std::chrono::high_resolution_clock::now();  // 结束时间

    // Compute and output execution time
    std::chrono::duration<double, std::milli> elapsed = end - start;  // 用的时间（算出来了，但没有使用）

    // Step 3：迭代 niter 次。iter：第几次
    for (int iter = 0; iter < cp.niter; ++iter) {
        if (verbose) {
            std::cout << "Iteration " << iter + 1 << " of " << cp.niter << std::endl;
        }
        update_centroids(n, sampled_codes);
    }

    // Note: If sampled_codes was newly allocated, it needs to be freed here
    if (sampling_codes) {
        delete[] sampling_codes;
    }
}

// 向量太多时，随机抽一部分。参数见 Clustering.h
void Clustering::subsample_training_set(size_t& n, const float* candidate_codes, float*& sampling_codes) {
    size_t max_samples = nlist * cp.max_points_per_centroid;  // 最多用几个向量
    if (n <= max_samples) {
        // If the number of data points is less than or equal to the maximum sample size, no subsampling is needed
        return;
    }

    std::vector<size_t> indices(n);  // 0 ~ n-1 的编号，打乱后取前面的
    std::iota(indices.begin(), indices.end(), 0);  // Fill indices

    std::shuffle(indices.begin(), indices.end(), std::default_random_engine(cp.seed));  // Shuffle indices randomly

    sampling_codes = new float[max_samples * d];  // 放抽到的向量

#pragma omp parallel for
    for (size_t i = 0; i < max_samples; ++i) {
        std::copy_n(candidate_codes + indices[i] * d, d, sampling_codes + i * d);
    }

    n = max_samples;  // Update the number of data points
}


// Pre
// 随机选 nlist 个不同的向量，当最初的簇中心。n：向量数；sampled_codes：向量数据
void Clustering::initialize_centroids(size_t n, const float* sampled_codes) {
    if (!sampled_codes) {
        std::cerr << "Error: sampled_codes is a null pointer." << std::endl;
        return;
    }

    // Generate random indices
    std::vector<size_t> indices(n);  // 0 ~ n-1 的编号，打乱后取前 nlist 个
    std::iota(indices.begin(), indices.end(), 0);                                       // Fill indices starting from 0
    std::shuffle(indices.begin(), indices.end(), std::default_random_engine(cp.seed));  // Shuffle indices using random engine

    // Select initial centroids based on shuffled indices
    centroids.resize(nlist * d);  // Ensure centroids has enough space to store all centers
    for (size_t i = 0; i < nlist; ++i) {
        size_t index = indices[i];                                            // Get the random index  // 抽到第几个向量
        std::copy_n(sampled_codes + index * d, d, centroids.data() + i * d);  // Copy the selected point as a centroid
    }
}



// 迭代一次。n：向量数；sampled_codes：向量数据
void Clustering::update_centroids(size_t n, const float* sampled_codes) {
    Eigen::Map<const Eigen::MatrixXf> codes(sampled_codes, d, n);  // 所有向量，看成一个矩阵，每列是一个向量
    Eigen::Map<Eigen::MatrixXf> centers(centroids.data(), d, nlist);  // 所有簇中心，看成一个矩阵，每列是一个中心

    std::vector<size_t> counts(nlist, 0);  // 每个簇分到几个向量
    Eigen::MatrixXf new_centroids = Eigen::MatrixXf::Zero(d, nlist);  // 每个簇里所有向量的和

    // 第一部分：每个向量找最近的簇中心（L2：距离最小的）
    if (cp.metric == MetricType::METRIC_L2) {
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            size_t closest_centroid = 0;  // 目前最近的簇中心
            float min_dist = std::numeric_limits<float>::max();  // 目前最小的距离
            for (size_t j = 0; j < nlist; ++j) {  // j：第几个簇中心
                float dist = (centers.col(j) - codes.col(i)).squaredNorm();  // 到这个簇中心的距离
                if (dist < min_dist) {
                    min_dist = dist;
                    closest_centroid = j;
                }
            }

            #pragma omp atomic
            counts[closest_centroid]++;  // 这个簇多了一个向量

            #pragma omp critical
            {
                new_centroids.col(closest_centroid) += codes.col(i);  // 把向量加到这个簇的总和里
            }
        }
    // 第一部分：每个向量找最近的簇中心（内积：内积最大的）
    } else if (cp.metric == MetricType::METRIC_IP) {
        Eigen::MatrixXf normalized_codes = codes.colwise().normalized();  // 长度变成 1 的向量

        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            size_t closest_centroid = 0;  // 目前最近的簇中心
            float max_ip = std::numeric_limits<float>::lowest();  // 目前最大的内积
            for (size_t j = 0; j < nlist; ++j) {
                float ip = normalized_codes.col(i).dot(centers.col(j));  // 和这个簇中心的内积
                if (ip > max_ip) {
                    max_ip = ip;
                    closest_centroid = j;
                }
            }

            #pragma omp atomic
            counts[closest_centroid]++;

            #pragma omp critical
            {
                new_centroids.col(closest_centroid) += codes.col(i); 
            }
        }
    }

    // 第二部分：新的簇中心 = 簇里向量的平均值（没分到向量的簇，中心不变）
    for (size_t i = 0; i < nlist; ++i) {
        if (counts[i] > 0) {
            centers.col(i) = new_centroids.col(i) / counts[i];
        }
    }

}


// 给簇中心加一点点扰动（目前没被调用）
void Clustering::apply_centroid_perturbations() {
    for (size_t i = 0; i < nlist; ++i) {
        for (size_t j = 0; j < d; ++j) {
            // For centroids with odd indices (starting from 0, so this checks for even indices)
            if (i % 2 == 0) {
                centroids[i * d + j] -= 1e-6;
            } else {  // For centroids with even indices
                centroids[i * d + j] += 1e-6;
            }
        }
    }
}


// 取出簇中心，返回一块新内存
float* Clustering::get_centroids() const {
    float* centroid_codes = new float[nlist * d];  // 新分配的内存
    std::memcpy(centroid_codes, centroids.data(), sizeof(float) * nlist * d);
    return centroid_codes;
}

// 取出簇中心，写到 centroid_codes
void Clustering::get_centroids(float* centroid_codes) const {
    std::memcpy(centroid_codes, centroids.data(), sizeof(float) * nlist * d);
}

}  // namespace tribase