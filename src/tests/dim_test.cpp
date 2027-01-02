// 测试不同维度下，我们的索引比 faiss 快多少。目前没有编译
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <chrono>
#include <format>
#include <memory>
#include <random>
#include "gtest/gtest.h"
#include "tribase.h"

// 用随机数据测一次，返回速度是 faiss 的几倍。d：维度
double test_dim(size_t d = 16) {
    using namespace tribase;
    [[maybe_unused]] size_t nb = 1000000, nq = 1000, k = 10;  // nb：向量数；nq：query 数；k：top-k
    std::unique_ptr<float[]> codes = std::make_unique<float[]>(nb * d);  // 随机生成的向量
    std::unique_ptr<float[]> queries = std::make_unique<float[]>(nq * d);  // 随机生成的 query
    size_t nlist = sqrt(nb);  // 簇的数量

    // Step 1：多线程生成随机数据
#pragma omp parallel
    {
        std::random_device rd;  // 随机种子来源
        std::mt19937 gen(rd());  // 随机数生成器
        std::uniform_real_distribution<float> dist(0.0, 1.0);  // 0 到 1 之间的随机数
        int thread_id = omp_get_thread_num();  // 当前线程的编号
        int thread_num = omp_get_num_threads();  // 线程总数
        for (size_t i = thread_id; i < nb * d; i += thread_num) {
            codes[i] = dist(gen);
        }
        for (size_t i = thread_id; i < nq * d; i += thread_num) {
            queries[i] = dist(gen);
        }
    }

    // Step 2：建我们的索引和 faiss 的索引
    Index index(d, nlist, nlist, METRIC_L2, OPT_TRIANGLE, 15, 1, 1, false);  // 我们的索引
    index.train(nb, codes.get());
    index.add(nb, codes.get());

    faiss::IndexFlatL2 quantizer(d);  // the other index  // faiss 用来找最近簇中心的索引
    faiss::IndexIVFFlat index_faiss(&quantizer, d, nlist);  // faiss 的 IVF 索引
    index_faiss.nprobe = nlist;
    index_faiss.train(nb, codes.get());
    index_faiss.add(nb, codes.get());

    std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);  // 我们搜到的距离
    std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);  // 我们搜到的编号

    const int loop = 10;  // 重复几次，取平均

    // Step 3：测我们的搜索时间
    auto start = std::chrono::high_resolution_clock::now();  // 开始时间
    index.nprobe = nlist;
    Stats stats;  // 统计信息
    for (int i = 0; i < loop; i++) {
        stats = index.search(nq, queries.get(), k, dis.get(), ids.get());
    }
    auto end = std::chrono::high_resolution_clock::now();  // 结束时间
    double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6 / loop;  // 平均每次几秒

    // Step 4：测 faiss 的搜索时间
    std::unique_ptr<float[]> g_dis = std::make_unique<float[]>(nq * k);  // faiss 搜到的距离
    std::unique_ptr<idx_t[]> g_ids = std::make_unique<idx_t[]>(nq * k);  // faiss 搜到的编号

    auto start2 = std::chrono::high_resolution_clock::now();  // 开始时间
    index_faiss.nprobe = nlist;
    for (int i = 0; i < loop; i++) {
        index_faiss.search(nq, queries.get(), k, g_dis.get(), g_ids.get());
    }
    auto end2 = std::chrono::high_resolution_clock::now();  // 结束时间
    double time2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2).count() / 1e6 / loop;  // 平均每次几秒

    // Step 5：打印比较结果
    std::cout << std::format("Time_our: {:.3f}\tTime_faiss: {:.3f}\tSpeedup: {:.3f}\n", time, time2, time2 / time);
    double recall = calculate_recall(ids.get(), dis.get(), g_ids.get(), g_dis.get(), nq, k, MetricType::METRIC_L2);  // 和 faiss 相比的召回率
    // ASSERT_FLOAT_EQ(recall, 1);
    return time2 / time;
}

// 对每个维度测 5 次，打印平均加速倍数
TEST(IndexDimTest, L2Test) {
    const int global_loop = 5;  // 每个维度测几次
    auto dims = {4, 8, 12, 16, 32, 64, 128};  // 要测的维度
    for(auto dim: dims){
        std::cout << dim << std::endl;
        double sum = 0;  // 加速倍数的总和
        for (int i = 0; i < global_loop; i++) {
            sum += test_dim(dim);
        }
        std::cout << sum / global_loop << std::endl;
    }
}