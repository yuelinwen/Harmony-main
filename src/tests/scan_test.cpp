// 测试扫描器（IVFScan）的速度：每秒能扫描多少 GB 数据。目前没有编译
#include <chrono>
#include <format>
#include <memory>
#include <random>
#include "IVFScan.hpp"
#include "common.h"
#include "gtest/gtest.h"

// 用随机数据扫描，打印速度
TEST(ScanTest, LiteScan) {
    using namespace tribase;
    [[maybe_unused]] int nb = 27134, nq = 1000, d = 420, k = 32;  // nb：向量数；nq：query 数；d：维度；k：top-k
    [[maybe_unused]] std::unique_ptr<IVFScanBase> scaner = std::make_unique<IVFScan<MetricType::METRIC_L2, OptLevel::OPT_NONE, EdgeDevice::EDGEDEVIVE_DISABLED>>(d, k);  // 扫描器
    std::unique_ptr<float[]> codes = std::make_unique<float[]>(nb * d);  // 随机生成的向量
    std::unique_ptr<size_t[]> code_ids = std::make_unique<size_t[]>(nb);  // 向量编号
    std::unique_ptr<float[]> queries = std::make_unique<float[]>(nq * d);  // 随机生成的 query

    std::random_device rd;  // 随机种子来源
    std::mt19937 gen(rd());  // 随机数生成器
    std::uniform_real_distribution<float> dist(0.0, 1.0);  // 0 到 1 之间的随机数

    for (int i = 0; i < nb * d; i++) {
        codes[i] = dist(gen);
    }
    std::iota(code_ids.get(), code_ids.get() + nb, 0);
    for (int i = 0; i < nq * d; i++) {
        queries[i] = dist(gen);
    }

    std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);  // 搜到的距离
    std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);  // 搜到的编号
    init_result(METRIC_L2, nq * k, dis.get(), ids.get());

    auto start = std::chrono::high_resolution_clock::now();  // 开始时间
    // 每个 query 扫描全部向量
    for (int i = 0; i < nq; i++) {
        scaner->set_query(queries.get() + i * d);
        scaner->lite_scan_codes(nb, codes.get(), code_ids.get(), dis.get() + i * k, ids.get() + i * k);
        sort_result(METRIC_L2, k, dis.get() + i * k, ids.get() + i * k);
    }
    auto end = std::chrono::high_resolution_clock::now();  // 结束时间

    double time = std::chrono::duration_cast<std::chrono::seconds>(end - start).count();  // 用了几秒（只算整数秒）
    size_t data_size = 1ul * nb * nq * d * sizeof(float);  // 一共扫描了多少字节
    // GB/s
    double bandwidth = 1.0 * data_size / time / 1e9;  // 每秒扫描多少 GB

    std::cout << std::format("Bandwidth: {:.2f} GB/s\tTime: {:.2f} s\n", bandwidth, time);
    // 打印前 10 个 query 的前 10 个结果
    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            std::cout << std::format("{:d}:{:.2f} ", ids[i * k + j], dis[i * k + j]);
        }
        std::cout << std::endl;
    }
}