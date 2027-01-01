// ============================================================================
// IVFScan.hpp：扫描器。给它一个 query 和一批向量，它逐个算距离，把最近的 k 个留在堆里。
//
// 用在：找最近的簇、预热、单机版搜索。
// 分布式的 worker 不用它，worker 自己在 node.cpp 里算（因为只算一段维度）。
// ============================================================================
#pragma once
#include "common.h"
#include "heap.hpp"
#include "stats.h"
#include "utils.h"

// 打开后用 utils.h 里自己写的距离函数；关掉就改用 hnswlib 的
#define MANUAL_SIMD

#ifndef MANUAL_SIMD
#include "hnswlib/hnswlib.h"
#endif

namespace harmony {

// IVFScanBase：扫描器的公共部分。真正的扫描在下面的子类 IVFScan 里实现
class IVFScanBase {
   public:
    size_t d;  // 维度
    size_t k;  // 保留几个最近的
    const float* query;  // 当前的 query
    float query_norm;  // query 长度的平方

    // 构造函数。d：维度；k：保留几个最近的
    IVFScanBase(size_t d, size_t k)
        : d(d), k(k) {}

    // 换一个 query。query：新的 query
    void set_query(const float* query) {
        this->query = query;
        this->query_norm = calculatedInnerProduct(query, query, d);
    }

    // 最简单的扫描：从头到尾每个向量都算。
    //   list_size：几个向量；codes：向量数据；ids：向量编号；simi：top-k 距离（堆）；idxi：top-k 编号
    virtual void lite_scan_codes(size_t list_size,
                                 const float* codes,
                                 const size_t* ids,
                                 float* simi,
                                 idx_t* idxi) = 0;

    // 只扫描第 scan_begin 到 scan_end - 1 个向量，其他参数同上
    virtual void scan_codes(size_t scan_begin,
                            size_t scan_end,
                            size_t list_size,
                            const float* codes,
                            const size_t* ids,
                            float* simi,
                            idx_t* idxi) = 0;

    // 带 Tribase 剪枝的扫描，所以参数特别多（剪枝代码现在已注释掉，大部分参数用不到）
    virtual void scan_codes(size_t scan_begin,
                            size_t scan_end,
                            size_t list_size,
                            const float* codes,
                            const size_t* ids,
                            const float* codes_norms,  // 每个向量长度的平方
                            const float centroid2query,  // query 到簇中心的距离
                            const float* candicate2centroid,  // 每个向量到簇中心的距离
                            const float* sqrt_candicate2centroid,  // 上面的平方根
                            const size_t sub_k,  // 每个向量有几个邻居
                            const idx_t* nearest_IP_id,  // 方向最接近的邻居的编号
                            const float* nearest_IP_dis,  // 对应的内积
                            const idx_t* farest_IP_id,  // 方向最相反的邻居的编号
                            const float* farest_IP_dis,  // 对应的内积
                            const idx_t* nearest_L2_id,  // L2 邻居的编号
                            const float* nearest_L2_dis,  // L2 邻居的距离
                            bool* if_skip,  // 每个向量是否可以跳过
                            float* simi,  // top-k 距离（堆）
                            idx_t* idxi,  // top-k 编号
                            Stats* stats,  // 统计信息
                            const float* centroid_code) = 0;  // 簇中心的向量
};

// IVFScan：真正的扫描器。距离类型、优化等级、设备类型在编译时就固定，运行时不用再判断。
//   metric：距离类型；opt_level：优化等级；edge_device_enabled：设备类型（注意 ENABLED 的值是 0）
template <MetricType metric, OptLevel opt_level, EdgeDevice edge_device_enabled>
class IVFScan : public IVFScanBase {
   public:

#if defined(MANUAL_SIMD)
    using dis_calculator_t = std::function<float(const float*, const float*, size_t)>;  // 距离函数的类型：输入两个向量和维度，返回距离
    dis_calculator_t dis_calculator;  // 实际使用的距离函数
    // 构造函数：按距离类型选好距离函数。名字带 0 的是不做编译优化的慢速版
    IVFScan(size_t d, size_t k)
        : IVFScanBase(d, k) {
        if constexpr (metric == MetricType::METRIC_IP) {
            if constexpr (edge_device_enabled) {
                dis_calculator = calculatedInnerProduct0;
            } else {
                dis_calculator = calculatedInnerProduct;
            }
        } else if constexpr (metric == MetricType::METRIC_L2) {
            if constexpr (edge_device_enabled) {
                dis_calculator = calculatedEuclideanDistance0;
            } else {
                dis_calculator = calculatedEuclideanDistance;
            }
        } else {
            static_assert(false, "Unsupported metric type");
        }
    }
#else
    hnswlib::DISTFUNC<float> dis_calculator;  // 用 hnswlib 时的距离函数
    // 构造函数：用 hnswlib 的距离函数
    IVFScan(size_t d, size_t k)
        : IVFScanBase(d, k) {
        if constexpr (metric == MetricType::METRIC_IP) {
            auto s = hnswlib::InnerProductSpace(d);  // hnswlib 的内积计算工具
            dis_calculator = s.get_dist_func();
        } else if constexpr (metric == MetricType::METRIC_L2) {
            auto s = hnswlib::L2Space(d);  // hnswlib 的 L2 计算工具
            dis_calculator = s.get_dist_func();
        } else {
            static_assert(false, "Unsupported metric type");
        }
    }
#endif

    // 最简单的扫描，参数见 IVFScanBase
    void lite_scan_codes(size_t list_size,
                         const float* codes,
                         const size_t* ids,
                         float* simi,
                         idx_t* idxi) override {
        for (size_t i = 0; i < list_size; i++) {  // i：第几个向量
            const float* candicate = codes + i * d;  // 当前向量
            float dis = 0;  // 算出来的距离
            if constexpr (metric == MetricType::METRIC_IP) {
                if constexpr (!edge_device_enabled) {
                    dis = calculatedInnerProduct(query, candicate, d);
                } else {
                    dis = calculatedInnerProduct0(query, candicate, d);
                }
                if (dis > simi[0]) {  // 内积：比堆里最小的大，就换进去
                    heap_replace_top<metric>(k, simi, idxi, dis, ids[i]);
                }
            } else if constexpr (metric == MetricType::METRIC_L2) {
            if constexpr (!edge_device_enabled) {
                dis = calculatedEuclideanDistance(query, candicate, d);
            } else {
                dis = calculatedEuclideanDistance0(query, candicate, d);
            }
            if (dis < simi[0]) {  // L2：比堆里最大的小，就换进去
                heap_replace_top<metric>(k, simi, idxi, dis, ids[i]);
            }
            } else {
                static_assert(false, "Unsupported metric type");
            }
        }
    }

    // 只扫描一段的版本，参数见 IVFScanBase
    void scan_codes(size_t scan_begin,
                    size_t scan_end,
                    [[maybe_unused]] size_t list_size,
                    const float* codes,
                    const size_t* ids,
                    float* simi,
                    idx_t* idxi) override {
        for (size_t i = scan_begin; i < scan_end; i++) {  // i：第几个向量
            const float* candicate = codes + i * d;  // 当前向量
            float dis = 0;  // 算出来的距离
            if constexpr (metric == MetricType::METRIC_IP) {
                if constexpr (!edge_device_enabled) {
                    dis = calculatedInnerProduct(query, candicate, d);
                } else {
                    dis = calculatedInnerProduct0(query, candicate, d);
                }
                if (dis > simi[0]) {  // 内积：比堆里最小的大，就换进去
                    heap_replace_top<metric>(k, simi, idxi, dis, ids[i]);
                }
            } else if constexpr (metric == MetricType::METRIC_L2) {
                if constexpr (!edge_device_enabled) {
                    dis = calculatedEuclideanDistance(query, candicate, d);
                } else {
                    dis = calculatedEuclideanDistance0(query, candicate, d);
                }
                if (dis < simi[0]) {  // L2：比堆里最大的小，就换进去
                    heap_replace_top<metric>(k, simi, idxi, dis, ids[i]);
                }
            } else {
                static_assert(false, "Unsupported metric type");
            }
        }
    }

    // 带 Tribase 剪枝的版本，参数见 IVFScanBase。现在剪枝代码都注释掉了，效果等于每个都算
    void scan_codes(size_t scan_begin,
                    size_t scan_end,
                    [[maybe_unused]] size_t list_size,
                    const float* codes,
                    const size_t* ids,
                    [[maybe_unused]] const float* codes_norms,
                    const float centroid2query,
                    const float* candicate2centroid,
                    const float* sqrt_candicate2centroid,
                    const size_t sub_k,
                    const idx_t* nearest_IP_id,
                    const float* nearest_IP_dis,
                    const idx_t* farest_IP_id,
                    const float* farest_IP_dis,
                    const idx_t* nearest_L2_id,
                    const float* nearest_L2_dis,
                    bool* if_skip,
                    float* simi,
                    idx_t* idxi,
                    Stats* stats,
                    [[maybe_unused]] const float* centroid_code = nullptr) override {
        // 下面 7 个变量都是剪枝用的，现在没有用到
        float max_radius;  // 簇里离簇中心最远的距离
        float diff_cos, diff_sin;  // 剪枝用的夹角的余弦、正弦
        float max_radius_plus_centroid2query;  // max_radius + centroid2query
        float inv_two_times_sqrt_max_radius_times_centroid2query;  // 1 ÷ (2 × 根号(max_radius × centroid2query))
        float inv_sqrt_centroid2query;  // 1 ÷ 根号(centroid2query)
        float point5_times_inv_sqrt_centroid2query;  // 0.5 ÷ 根号(centroid2query)
        float sqrt_simi;  // 第 k 近距离的平方根

        // auto dis_calculator = [](const float* vec1, const float* vec2, size_t size) {
        //     if constexpr (metric == MetricType::METRIC_IP) {
        //         return calculatedInnerProduct(vec1, vec2, size);
        //     } else if constexpr (metric == MetricType::METRIC_L2) {
        //         return calculatedEuclideanDistance(vec1, vec2, size);
        //     } else {
        //         static_assert(false, "Unsupported metric type");
        //     }
        // };

        // dis_comparator：dis 是不是比 simi 更好
        auto dis_comparator = [](float dis, float simi) {
            if constexpr (metric == MetricType::METRIC_IP) {
                return dis > simi;
            } else if constexpr (metric == MetricType::METRIC_L2) {
                return dis < simi;
            } else {
                static_assert(false, "Unsupported metric type");
            }
        };

        // if constexpr (opt_level & OptLevel::OPT_SUBNN_IP) {
        //     max_radius = candicate2centroid[scan_end - 1];
        //     max_radius_plus_centroid2query = max_radius + centroid2query;
        //     inv_two_times_sqrt_max_radius_times_centroid2query = 1 / (2 * sqrt(max_radius * centroid2query));
        //     inv_sqrt_centroid2query = 1 / sqrt(centroid2query);
        //     point5_times_inv_sqrt_centroid2query = 0.5 * inv_sqrt_centroid2query;
        //     if (max_radius + simi[0] >= centroid2query) {
        //         diff_cos = sqrt(centroid2query - simi[0]) * inv_sqrt_centroid2query;
        //     } else {
        //         diff_cos =
        //             (max_radius_plus_centroid2query - simi[0]) * inv_two_times_sqrt_max_radius_times_centroid2query;
        //     }
        //     diff_sin = sqrt(1 - diff_cos * diff_cos);
        // }
        // if constexpr (opt_level & OptLevel::OPT_SUBNN_L2) {
        //     sqrt_simi = sqrt(simi[0]);
        // }
        for (size_t i = scan_begin; i < scan_end; i++) {  // i：第几个向量
            // if constexpr ((opt_level & OptLevel::OPT_SUBNN_IP) || (opt_level & OptLevel::OPT_SUBNN_L2)) {
            //     _mm_prefetch((char*)(if_skip + i + 1), _MM_HINT_T0);
            //     if (if_skip[i]) {
            //         continue;
            //     }
            // }
            _mm_prefetch((char*)(codes + (i + 1) * d), _MM_HINT_T0);  // 提前把下一个向量读进缓存，加快速度
            const float* candicate = codes + i * d;  // 当前向量
            float dis;  // 算出来的距离
            if constexpr (metric == MetricType::METRIC_L2) {
#ifndef MANUAL_SIMD
                dis = dis_calculator(query, candicate, &d);
#else
                dis = dis_calculator(query, candicate, d);
#endif
                // dis = calculatedEuclideanDistance(query, candicate, query_norm, d);
                // const float candicate_norm = codes_norms[i];
                // dis = calculatedEuclideanDistance(query, candicate, query_norm, candicate_norm, d);
            } else {
#ifndef MANUAL_SIMD
                dis = dis_calculator(query, candicate, &d);
#else
                dis = dis_calculator(query, candicate, d);
#endif
            }

            // 比堆里最差的好：换进去
            if (dis_comparator(dis, simi[0])) {
                IF_STATS {
                    stats->simi_update_count++;
                }
                idx_t id = ids[i];  // 当前向量的编号
                heap_replace_top<metric>(k, simi, idxi, dis, id);

                // if constexpr (opt_level & OptLevel::OPT_SUBNN_IP) {
                //     if (max_radius + simi[0] >= centroid2query) {
                //         diff_cos = sqrt(centroid2query - simi[0]) * inv_sqrt_centroid2query;
                //     } else {
                //         diff_cos = (max_radius_plus_centroid2query - simi[0]) *
                //                    inv_two_times_sqrt_max_radius_times_centroid2query;
                //     }
                //     diff_sin = sqrt(1 - diff_cos * diff_cos);
                // }

                // if constexpr (opt_level & OptLevel::OPT_SUBNN_L2) {
                //     sqrt_simi = sqrt(simi[0]);
                // }
            }

// 下面注释掉的是 Tribase 用邻居剪枝的代码：如果当前向量离 query 很远，它的近邻也不可能进 top-k，可以跳过
//             if (opt_level & OptLevel::OPT_SUBNN_L2) {
//                 IF_STATS {
//                     stats->check_subnn_L2_count += 1;
//                 }
//                 size_t skip_fake_id_begin = i * sub_k;
//                 size_t skip_fake_id_end = skip_fake_id_begin + sub_k;
//                 skip_fake_id_begin += 1;
//                 for (size_t skip_fake_id = skip_fake_id_begin; skip_fake_id < skip_fake_id_end; skip_fake_id++) {
//                     float tmp_plus = nearest_L2_dis[skip_fake_id] + sqrt_simi;
//                     size_t skip_true_id = nearest_L2_id[skip_fake_id];
//                     if (skip_true_id > 0 && dis > tmp_plus * tmp_plus) {  // already sqrt nearest_L2_dis
// #ifdef CORRECTNESS_CHECK
// #ifndef MANUAL_SIMD
//                         float true_dis = dis_calculator(query, codes + skip_true_id * d, &d);
// #else
//                         float true_dis = dis_calculator(query, codes + skip_true_id * d, d);
// #endif
// #pragma omp critical
//                         if (true_dis < simi[0]) {
//                             std::cerr << "Error: " << true_dis << " " << dis << " " << nearest_L2_id[skip_fake_id] << std::endl;
//                             throw std::runtime_error("SUBNN_L2_NEAREST_ERROR");
//                         }
// #endif
//                         IF_STATS {
//                             if (!if_skip[skip_true_id] && i < skip_true_id) {
//                                 stats->skip_subnn_L2_count++;
//                             }
//                         }
//                         if_skip[skip_true_id] = true;
//                     } else {
//                         IF_STATS {
//                             stats->check_subnn_L2_ele_count += skip_fake_id - skip_fake_id_begin;
//                         }
//                         break;
//                     }
//                 }
//             }

//             if constexpr (opt_level & OptLevel::OPT_SUBNN_IP) {
//                 if (centroid2query > simi[0]) {
//                     float this_cos = (candicate2centroid[i] + centroid2query - dis) *
//                                      point5_times_inv_sqrt_centroid2query / sqrt_candicate2centroid[i];
//                     float this_sin = sqrt(1 - this_cos * this_cos);

//                     float tmpa = diff_cos * this_cos;
//                     float tmpb = diff_sin * this_sin;
//                     float cut_degree_cos_minus = tmpa + tmpb;
//                     float cut_degree_cos_plus = tmpa - tmpb;

//                     if (this_cos < diff_cos && this_cos > -diff_cos) {
//                         IF_STATS {
//                             stats->check_subnn_IP_count += 2;
//                         }
//                         size_t skip_fake_id_begin = i * sub_k;
//                         size_t skip_fake_id_end = skip_fake_id_begin + sub_k;
//                         skip_fake_id_begin += 1;
//                         for (size_t skip_fake_id = skip_fake_id_begin; skip_fake_id < skip_fake_id_end;
//                              skip_fake_id++) {
//                             size_t skip_true_id = nearest_IP_id[skip_fake_id];
//                             if (skip_true_id > 0 && nearest_IP_dis[skip_fake_id] > cut_degree_cos_minus) {
// #ifdef CORRECTNESS_CHECK
// #ifndef MANUAL_SIMD
//                                 float true_dis = dis_calculator(query, codes + skip_true_id * d, &d);
// #else
//                                 float true_dis = dis_calculator(query, codes + skip_true_id * d, d);
// #endif
// #pragma omp critical
//                                 if (true_dis < simi[0]) {
//                                     std::cerr << std::format("Error: query->p2: {} <= {}, nearestesIP: {}, cut: {}", sqrt(true_dis), sqrt(simi[0]), nearest_IP_dis[skip_fake_id], cut_degree_cos_minus) << std::endl;
//                                     std::cerr << std::format("query->p1: {}, max_r: {}, query->c: {}", sqrt(dis), sqrt(max_radius), sqrt(centroid2query)) << std::endl;
//                                     std::cerr << std::format("c->p1: {}, c->p2: {}", sqrt(candicate2centroid[i]), sqrt(candicate2centroid[skip_true_id])) << std::endl;
// #ifndef MANUAL_SIMD
//                                     assert(candicate2centroid[i] == dis_calculator(codes + i * d, centroid_code, &d));
//                                     assert(candicate2centroid[skip_true_id] == dis_calculator(codes + skip_true_id * d, centroid_code, &d));
// #else
//                                     assert(candicate2centroid[i] == dis_calculator(codes + i * d, centroid_code, d));
//                                     assert(candicate2centroid[skip_true_id] == dis_calculator(codes + skip_true_id * d, centroid_code, d));
// #endif
//                                     std::cout << (metric == MetricType::METRIC_L2) << std::endl;

//                                     output_codes(centroid_code, d);
//                                     output_codes(query, d);
//                                     output_codes(codes + i * d, d);
//                                     output_codes(codes + skip_true_id * d, d);
//                                     // throw std::runtime_error("SUBNN_IP_NEAREST_ERROR");
//                                     assert(false);
//                                 }
// #endif
//                                 IF_STATS {
//                                     if (!if_skip[skip_true_id] && i < skip_true_id) {
//                                         stats->skip_subnn_IP_count++;
//                                     }
//                                 }
//                                 if_skip[skip_true_id] = true;
//                             } else {
//                                 IF_STATS {
//                                     stats->check_subnn_IP_ele_count += skip_fake_id - skip_fake_id_begin;
//                                 }
//                                 break;
//                             }
//                         }

//                         skip_fake_id_begin = i * sub_k;
//                         skip_fake_id_end = skip_fake_id_begin + sub_k;
//                         for (size_t skip_fake_id = skip_fake_id_begin; skip_fake_id < skip_fake_id_end;
//                              skip_fake_id++) {
//                             size_t skip_true_id = farest_IP_id[skip_fake_id];
//                             if (skip_true_id > 0 && farest_IP_dis[skip_fake_id] < cut_degree_cos_plus) {
// #ifdef CORRECTNESS_CHECK
//                                 float true_dis = dis_calculator(query, codes + skip_true_id * d, &d);
// #pragma omp critical
//                                 if (true_dis < simi[0]) {
//                                     std::cerr << std::format("Error: query->p2: {} <= {}, farestesIP: {}, cut: {}", sqrt(true_dis), sqrt(simi[0]), farest_IP_dis[skip_fake_id], cut_degree_cos_plus) << std::endl;
//                                     std::cerr << std::format("query->p1: {}, max_r: {}, query->c: {}", sqrt(dis), sqrt(max_radius), sqrt(centroid2query)) << std::endl;
//                                     std::cerr << std::format("c->p1: {}, c->p2: {}", sqrt(candicate2centroid[i]), sqrt(candicate2centroid[skip_true_id])) << std::endl;
//                                     output_codes(centroid_code, d);
//                                     output_codes(query, d);
//                                     output_codes(codes + i * d, d);
//                                     output_codes(codes + skip_true_id * d, d);
//                                     // throw std::runtime_error("SUBNN_IP_FAREST_ERROR");
//                                     assert(false);
//                                 }
// #endif
//                                 IF_STATS {
//                                     if (!if_skip[skip_true_id] && i < skip_true_id) {
//                                         stats->skip_subnn_IP_count++;
//                                     }
//                                 }
//                                 if_skip[skip_true_id] = true;
//                             } else {
//                                 IF_STATS {
//                                     stats->check_subnn_IP_ele_count += skip_fake_id - skip_fake_id_begin;
//                                 }
//                                 break;
//                             }
//                         }
//                     }
//                 }
//             }
        }
    };
};  // namespace tribase
}  // namespace tribase