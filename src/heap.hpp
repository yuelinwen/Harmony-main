// ============================================================================
// heap.hpp：用“堆”保存 top-k。
//
// 堆的特点：不用把 k 个结果全排好序，就能马上知道“最差的那个”，它永远在 [0]。
//   L2：[0] 是 k 个里面最大的距离，也就是第 k 近的距离
//   内积：[0] 是 k 个里面最小的内积
// 新来的向量只要和 [0] 比：比它好就换进去，不然就不要。
// 剪枝用的阈值（heapTops）也就是这个 [0]。
//
// 每个堆用两个数组：bh_val 存距离，bh_ids 存对应的向量编号。
// ============================================================================
#ifndef TRIBASE_HEAP_HPP
#define TRIBASE_HEAP_HPP

#include <cassert>
#include <limits>
#include <queue>
#include <utility>

#include "common.h"

namespace harmony {

// 把堆清空：距离设成最差的值，编号设成 -1（表示没有）。
//   k：几个位置；bh_val：距离；bh_ids：编号
template <MetricType metric = MetricType::METRIC_L2>
inline void heap_init(size_t k, float* bh_val, idx_t* bh_ids) {
    static_assert(std::is_signed<idx_t>::value, "idx_t must be signed");  // 编号要能存 -1，所以必须是有符号的类型
#pragma omp parallel for
    for (size_t i = 0; i < k; i++) {
        if constexpr (metric == MetricType::METRIC_L2) {
            bh_val[i] = std::numeric_limits<float>::max();  // L2 最差的值：最大的数，也就是“无穷远”
        } else {
            bh_val[i] = std::numeric_limits<float>::lowest();  // 内积最差的值：最小的数
        }
        bh_ids[i] = -1;
    }
}

// 同上，只是距离类型在运行时才决定。metric：距离类型；size：几个位置；dis：距离；ids：编号
inline void init_result(MetricType metric, size_t size, float* dis, idx_t* ids) {
    if (metric == MetricType::METRIC_L2) {
        heap_init<MetricType::METRIC_L2>(size, dis, ids);
    } else {
        heap_init<MetricType::METRIC_IP>(size, dis, ids);
    }
}

// 用一个新结果换掉堆顶（最差的那个），再调整，让新的最差的回到堆顶。
//   k：堆里有几个；val：新的距离；id：新的编号
template <MetricType metric = MetricType::METRIC_L2>
inline void heap_replace_top(size_t k, float* bh_val, idx_t* bh_ids, float val, idx_t id) {
    bh_ids--;  // 指针往前移一格，这样下标可以从 1 开始
    bh_val--;
    size_t i = 1, i1, i2;  // i：空出来的位置；i1、i2：它的左、右两个孩子
    constexpr auto is_greater = [&](float a, float b) {  // is_greater：a 是不是比 b 更差
        if constexpr (metric == MetricType::METRIC_L2) {
            return a > b;
        } else {
            return a < b;
        }
    };
    while (1) {
        i1 = i * 2;
        i2 = i1 + 1;
        if (i1 > k)  // 没有孩子了：新结果就放在这里
            break;

        // 左孩子更差（或者没有右孩子）：和左孩子比
        if ((i2 == k + 1) || is_greater(bh_val[i1], bh_val[i2])) {
            // 新结果比孩子还差：就放在这里
            if (is_greater(val, bh_val[i1])) {
                break;
            }
            bh_val[i] = bh_val[i1];  // 否则让孩子往上移，继续往下找
            bh_ids[i] = bh_ids[i1];
            i = i1;
        // 右孩子更差：和右孩子比
        } else {
            if (is_greater(val, bh_val[i2])) {
                break;
            }
            bh_val[i] = bh_val[i2];
            bh_ids[i] = bh_ids[i2];
            i = i2;
        }
    }
    bh_val[i] = val;  // 把新结果放进找到的位置
    bh_ids[i] = id;
}

// 把堆排好序，最好的排在最前面。做法：每次把堆顶（最差的）放到最后，再调整剩下的。
template <MetricType metric = MetricType::METRIC_L2>
inline void heap_sort(size_t k, float* bh_val, idx_t* bh_ids) {
    for (int64_t i = k - 1; i >= 0; i--) {
        float val = bh_val[i];  // 原来在最后的距离
        idx_t id = bh_ids[i];  // 原来在最后的编号
        bh_val[i] = bh_val[0];
        bh_ids[i] = bh_ids[0];
        heap_replace_top<metric>(i, bh_val, bh_ids, val, id);
    }
}

// 同上，只是距离类型在运行时才决定。参数和 init_result 一样
inline void sort_result(MetricType metric, size_t size, float* dis, idx_t* ids) {
    if (metric == MetricType::METRIC_L2) {
        heap_sort<MetricType::METRIC_L2>(size, dis, ids);
    } else {
        heap_sort<MetricType::METRIC_IP>(size, dis, ids);
    }
}

// 检查结果有没有排好序，没排好就报错（调试用，目前没被调用）
inline void sorted_check(MetricType metric, size_t size, float* dis, [[maybe_unused]] idx_t* ids) {
    if (metric == MetricType::METRIC_L2) {
        for (size_t i = 1; i < size; i++) {
            if (dis[i - 1] > dis[i]) {
                // std::cerr << "dis[i - 1] > dis[i]: " << dis[i - 1] << " > " << dis[i] << std::endl;
                // std::cerr << "ids[i - 1]: " << ids[i - 1] << std::endl;
                // std::cerr << "ids[i]: " << ids[i] << std::endl;
                assert(false);
            }
        }
    } else {
        for (size_t i = 1; i < size; i++) {
            if (dis[i - 1] < dis[i]) {
                // std::cerr << "dis[i - 1] < dis[i]: " << dis[i - 1] << " < " << dis[i] << std::endl;
                // std::cerr << "ids[i - 1]: " << ids[i - 1] << std::endl;
                // std::cerr << "ids[i]: " << ids[i] << std::endl;
                assert(false);
            }
        }
    }
}

}  // namespace tribase

#endif  // TRIBASE_HEAP_HPP