// 测试 heap.hpp：从 100 个随机数里找最好的 20 个，和直接排序的结果比较。目前没有编译
#include "heap.hpp"
#include <algorithm>
#include <random>
#include "common.h"
#include "gtest/gtest.h"

// L2 用的堆：找最小的 k 个
TEST(HeapTest, MaxHeap) {  // big top heap
    using namespace tribase;
    int k = 20;  // 保留几个
    int n = 100;  // 一共几个数
    float* simi = new float[k];  // 堆里的值
    idx_t* idxi = new idx_t[k];  // 堆里的编号

    float* vals = new float[n];  // 随机生成的数
    idx_t* idxs = new idx_t[n];  // 每个数的编号

    std::random_device rd;  // 随机种子来源
    std::mt19937 gen(rd());  // 随机数生成器
    std::uniform_real_distribution<float> dis(0, 1);  // 0 到 1 之间的随机数
    for (int i = 0; i < n; i++) {
        vals[i] = dis(gen);
    }
    std::iota(idxs, idxs + n, 0);

    [[maybe_unused]] auto output = [&]() {  // output：打印堆里的值，调试用
        for (int j = 0; j < k; j++) {
            std::cout << simi[j] << " ";
        }
        std::cout << std::endl;
    };

    // 用堆找最小的 k 个
    heap_init<MetricType::METRIC_L2>(k, simi, idxi);
    for (int i = 0; i < n; i++) {
        if (vals[i] < simi[0]) {
            heap_replace_top<MetricType::METRIC_L2>(k, simi, idxi, vals[i], i);
        }
    }
    heap_sort<MetricType::METRIC_L2>(k, simi, idxi);

    // 检查 1：编号和值要对得上
    for (int i = 0; i < k; i++) {
        EXPECT_EQ(vals[idxi[i]], simi[i]);
    }

    // 检查 2：要和直接排序的前 k 个一样
    std::sort(vals, vals + n);
    for (int i = 0; i < k; i++) {
        EXPECT_EQ(vals[i], simi[i]);
    }
}

// 内积用的堆：找最大的 k 个，其他和上面一样
TEST(HeapTest, MinHeap) {  // small top heap
    using namespace tribase;
    int k = 20;  // 保留几个
    int n = 100;  // 一共几个数
    float* simi = new float[k];  // 堆里的值
    idx_t* idxi = new idx_t[k];  // 堆里的编号

    float* vals = new float[n];  // 随机生成的数
    idx_t* idxs = new idx_t[n];  // 每个数的编号

    std::random_device rd;  // 随机种子来源
    std::mt19937 gen(rd());  // 随机数生成器
    std::uniform_real_distribution<float> dis(0, 1);  // 0 到 1 之间的随机数
    for (int i = 0; i < n; i++) {
        vals[i] = dis(gen);
    }
    std::iota(idxs, idxs + n, 0);

    [[maybe_unused]] auto output = [&]() {  // output：打印堆里的值，调试用
        for (int j = 0; j < k; j++) {
            std::cout << simi[j] << " ";
        }
        std::cout << std::endl;
    };

    heap_init<MetricType::METRIC_IP>(k, simi, idxi);
    for (int i = 0; i < n; i++) {
        if (vals[i] > simi[0]) {
            heap_replace_top<MetricType::METRIC_IP>(k, simi, idxi, vals[i], i);
        }
    }
    heap_sort<MetricType::METRIC_IP>(k, simi, idxi);

    for (int i = 0; i < k; i++) {
        EXPECT_EQ(vals[idxi[i]], simi[i]);
    }

    std::sort(vals, vals + n, std::greater<float>());
    for (int i = 0; i < k; i++) {
        EXPECT_EQ(vals[i], simi[i]);
    }
}