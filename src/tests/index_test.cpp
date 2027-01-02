// 测试整个索引：和 faiss 比较召回率和时间，有 4 个测试。目前没有编译。
// 4 个测试的步骤都一样：准备数据 → 建索引 → 搜索 → 和 faiss 比较
#include "Index.h"
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <chrono>
#include <format>
#include <memory>
#include <random>
#include "common.h"
#include "gtest/gtest.h"

// 测试 1：L2 距离，不优化
TEST(IndexTest, L2NodeTest) {
    using namespace tribase;
    using namespace std;
    [[maybe_unused]] size_t nb = 20000, nq = 100, d = 16, k = 10, blockCount = 20, nodeCount = 4;  // nb：向量数；nq：query 数；d：维度；k：top-k；blockCount、nodeCount：没有用到
    std::unique_ptr<float[]> codes = std::make_unique<float[]>(nb * d);  // 随机生成的向量
    std::unique_ptr<float[]> queries = std::make_unique<float[]>(nq * d);  // 随机生成的 query
    size_t nlist = sqrt(nb);  // 簇的数量

    std::random_device rd;  // 随机种子来源
    std::mt19937 gen(rd());  // 随机数生成器
    std::uniform_real_distribution<float> dist(0.0, 1.0);  // 0 到 1 之间的随机数

    for (size_t i = 0; i < nb * d; i++) {
        codes[i] = dist(gen);
    }
    for (size_t i = 0; i < nq * d; i++) {
        queries[i] = dist(gen);
    }

    Index index(d, nlist, nlist, METRIC_L2, OPT_NONE, 15, 1, 1, false);  // 我们的索引
    index.train(nb, codes.get());
    index.add_simple(nb, codes.get()); //here
    // index.initWorkers(nodeCount, queries.get(), nq, blockCount, nb); //here

    faiss::IndexFlatL2 quantizer(d);  // the other index  // faiss 用来找最近簇中心的索引
    faiss::IndexIVFFlat index_faiss(&quantizer, d, nlist);  // faiss 的 IVF 索引
    index_faiss.nprobe = nlist;
    index_faiss.train(nb, codes.get());
    index_faiss.add(nb, codes.get());

    std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);  // 我们搜到的距离
    std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);  // 我们搜到的编号

    auto start = std::chrono::high_resolution_clock::now();  // 开始时间
    index.nprobe = nlist;
    Stats stats = index.search(nq, queries.get(), k, dis.get(), ids.get()); //here  // 搜索，返回统计信息
    auto end = std::chrono::high_resolution_clock::now();  // 结束时间
    double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6;  // 我们用的时间

    std::unique_ptr<float[]> g_dis = std::make_unique<float[]>(nq * k);  // faiss 搜到的距离
    std::unique_ptr<idx_t[]> g_ids = std::make_unique<idx_t[]>(nq * k);  // faiss 搜到的编号

    auto start2 = std::chrono::high_resolution_clock::now();  // faiss 的开始时间
    index_faiss.nprobe = 1;
    index_faiss.search(nq, queries.get(), k, g_dis.get(), g_ids.get());
    auto end2 = std::chrono::high_resolution_clock::now();  // faiss 的结束时间
    double time2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2).count() / 1e6;  // faiss 用的时间

    std::cout << std::format("Time_our:\t{}\nTime_faiss:\t{}\n", time, time2);
    // for(size_t i = 0; i < nq; i++) {
    //     std::cout << "Q" << i << " ";
    //     printVector(g_dis.get() + i * k, k, BLUE);
    //     printVector(dis.get() + i * k, k, BLUE);
    // }
    double recall = calculate_recall(ids.get(), dis.get(), g_ids.get(), g_dis.get(), nq, k, MetricType::METRIC_L2);  // 和 faiss 相比的召回率
    stats.recall = recall;
    stats.print();
    ASSERT_FLOAT_EQ(recall, 1);  // 召回率必须是 1
}

// 测试 2：L2 距离，用全部优化。变量的意思和测试 1 一样
TEST(IndexTest, L2Test) {
    using namespace tribase;
    [[maybe_unused]] size_t nb = 20000, nq = 100, d = 16, k = 10;
    std::unique_ptr<float[]> codes = std::make_unique<float[]>(nb * d);  // 随机生成的向量
    std::unique_ptr<float[]> queries = std::make_unique<float[]>(nq * d);  // 随机生成的 query
    size_t nlist = sqrt(nb);  // 簇的数量

    std::random_device rd;  // 随机种子来源
    std::mt19937 gen(rd());  // 随机数生成器
    std::uniform_real_distribution<float> dist(0.0, 1.0);  // 0 到 1 之间的随机数

    for (size_t i = 0; i < nb * d; i++) {
        codes[i] = dist(gen);
    }
    for (size_t i = 0; i < nq * d; i++) {
        queries[i] = dist(gen);
    }

    Index index(d, nlist, nlist, METRIC_L2, OPT_ALL, 15, 1, 1, false);  // 我们的索引，用全部优化
    index.train(nb, codes.get());
    index.add(nb, codes.get());

    faiss::IndexFlatL2 quantizer(d);  // the other index  // faiss 用来找最近簇中心的索引
    faiss::IndexIVFFlat index_faiss(&quantizer, d, nlist);  // faiss 的 IVF 索引
    index_faiss.nprobe = nlist;
    index_faiss.train(nb, codes.get());
    index_faiss.add(nb, codes.get());

    std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);  // 我们搜到的距离
    std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);  // 我们搜到的编号

    auto start = std::chrono::high_resolution_clock::now();  // 开始时间
    index.nprobe = nlist;
    Stats stats = index.search(nq, queries.get(), k, dis.get(), ids.get());
    auto end = std::chrono::high_resolution_clock::now();  // 结束时间
    double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6;  // 我们用的时间

    std::unique_ptr<float[]> g_dis = std::make_unique<float[]>(nq * k);  // faiss 搜到的距离
    std::unique_ptr<idx_t[]> g_ids = std::make_unique<idx_t[]>(nq * k);  // faiss 搜到的编号

    auto start2 = std::chrono::high_resolution_clock::now();  // faiss 的开始时间
    index_faiss.nprobe = 1;
    index_faiss.search(nq, queries.get(), k, g_dis.get(), g_ids.get());
    auto end2 = std::chrono::high_resolution_clock::now();  // faiss 的结束时间
    double time2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2).count() / 1e6;  // faiss 用的时间

    std::cout << std::format("Time_our:\t{}\nTime_faiss:\t{}\n", time, time2);
    double recall = calculate_recall(ids.get(), dis.get(), g_ids.get(), g_dis.get(), nq, k, MetricType::METRIC_L2);  // 和 faiss 相比的召回率
    stats.recall = recall;
    stats.print();
    ASSERT_FLOAT_EQ(recall, 1);  // 召回率必须是 1
}

// 测试 3：内积，用三角剪枝。变量的意思和测试 1 一样
TEST(IndexTest, IPTest) {
    using namespace tribase;
    [[maybe_unused]] size_t nb = 20000, nq = 100, d = 16, k = 10;
    std::unique_ptr<float[]> codes = std::make_unique<float[]>(nb * d);  // 随机生成的向量
    std::unique_ptr<float[]> queries = std::make_unique<float[]>(nq * d);  // 随机生成的 query
    size_t nlist = sqrt(nb);  // 簇的数量

    std::random_device rd;  // 随机种子来源
    std::mt19937 gen(rd());  // 随机数生成器
    std::uniform_real_distribution<float> dist(0.0, 1.0);  // 0 到 1 之间的随机数

    for (size_t i = 0; i < nb * d; i++) {
        codes[i] = dist(gen);
    }
    // 把每个向量的长度变成 1
    for (size_t i = 0; i < nb; i++) {
        float norm = calculatedInnerProduct(codes.get() + i * d, codes.get() + i * d, d);  // 长度的平方
        if (norm > 0) {
            for (size_t j = 0; j < d; j++) {
                codes[i * d + j] /= sqrt(norm);
            }
        }
    }

    for (size_t i = 0; i < nq * d; i++) {
        queries[i] = dist(gen);
    }
    // 把每个 query 的长度变成 1
    for (size_t i = 0; i < nq; i++) {
        float norm = calculatedInnerProduct(queries.get() + i * d, queries.get() + i * d, d);  // 长度的平方
        if (norm > 0) {
            for (size_t j = 0; j < d; j++) {
                queries[i * d + j] /= sqrt(norm);
            }
        }
    }

    Index index(d, nlist, nlist, METRIC_IP, OPT_TRIANGLE, 15, 1, 1, false);  // 我们的索引，用内积
    index.train(nb, codes.get());
    index.add(nb, codes.get());

    faiss::IndexFlatIP quantizer(d);  // the other index  // faiss 用来找最近簇中心的索引（内积）
    faiss::IndexIVFFlat index_faiss(&quantizer, d, nlist, faiss::METRIC_INNER_PRODUCT);
    index_faiss.nprobe = nlist;
    index_faiss.train(nb, codes.get());
    index_faiss.add(nb, codes.get());

    std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);  // 我们搜到的距离
    std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);  // 我们搜到的编号

    auto start = std::chrono::high_resolution_clock::now();  // 开始时间
    index.nprobe = nlist;
    Stats stats = index.search(nq, queries.get(), k, dis.get(), ids.get());
    auto end = std::chrono::high_resolution_clock::now();  // 结束时间
    double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6;  // 我们用的时间

    std::unique_ptr<float[]> g_dis = std::make_unique<float[]>(nq * k);  // faiss 搜到的距离
    std::unique_ptr<idx_t[]> g_ids = std::make_unique<idx_t[]>(nq * k);  // faiss 搜到的编号

    auto start2 = std::chrono::high_resolution_clock::now();  // faiss 的开始时间
    index_faiss.nprobe = nlist;
    index_faiss.search(nq, queries.get(), k, g_dis.get(), g_ids.get());
    auto end2 = std::chrono::high_resolution_clock::now();  // faiss 的结束时间
    double time2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2).count() / 1e6;  // faiss 用的时间

    std::cout << std::format("Time_our:\t{}\nTime_faiss:\t{}\n", time, time2);
    double recall = calculate_recall(ids.get(), dis.get(), g_ids.get(), g_dis.get(), nq, k, MetricType::METRIC_IP);
    stats.recall = recall;
    stats.print();
    ASSERT_FLOAT_EQ(recall, 1);  // 召回率必须是 1
}

// 测试 4：用真实数据集 msong，内积，不优化。变量的意思和测试 1 一样
TEST(IndexTest, DatasetTest) {
    using namespace tribase;
    using namespace std;
    auto [codes, nb, d] = loadFvecs("/home/lichengqi/vdb/VectorDB/benchmarks/msong/origin/msong_base.fvecs");  // codes：向量数据；nb：向量数；d：维度（路径是作者自己电脑上的）
    auto [queries, nq, _] = loadFvecs("/home/lichengqi/vdb/VectorDB/benchmarks/msong/origin/msong_query.fvecs");  // queries：query 数据；nq：query 数
    size_t k = 100;  // top-k 里的 k

    size_t nlist = sqrt(nb);  // 簇的数量

    // 把每个向量的长度变成 1
    for (size_t i = 0; i < nb; i++) {
        float norm = calculatedInnerProduct(codes.get() + i * d, codes.get() + i * d, d);  // 长度的平方
        if (norm > 0) {
            for (size_t j = 0; j < d; j++) {
                codes[i * d + j] /= sqrt(norm);
            }
        }
    }

    // 把每个 query 的长度变成 1
    for (size_t i = 0; i < nq; i++) {
        float norm = calculatedInnerProduct(queries.get() + i * d, queries.get() + i * d, d);  // 长度的平方
        if (norm > 0) {
            for (size_t j = 0; j < d; j++) {
                queries[i * d + j] /= sqrt(norm);
            }
        }
    }

    Index index(d, nlist, nlist, METRIC_IP, OPT_NONE, 15, 1, 1, false);  // 我们的索引，用内积
    cout << "START OF TRAIN" << endl;
    index.train(nb, codes.get());
    cout << "END OF TRAIN" << endl;
    index.add(nb, codes.get());
    cout << "END OF ADD" << endl;

    faiss::IndexFlatIP quantizer(d);  // the other index  // faiss 用来找最近簇中心的索引（内积）
    faiss::IndexIVFFlat index_faiss(&quantizer, d, nlist, faiss::METRIC_INNER_PRODUCT);
    index_faiss.nprobe = nlist;
    index_faiss.train(nb, codes.get());
    index_faiss.add(nb, codes.get());

    std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);  // 我们搜到的距离
    std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);  // 我们搜到的编号

    auto start = std::chrono::high_resolution_clock::now();  // 开始时间
    index.nprobe = nlist;
    Stats stats = index.search(nq, queries.get(), k, dis.get(), ids.get());
    auto end = std::chrono::high_resolution_clock::now();  // 结束时间
    double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6;  // 我们用的时间

    std::unique_ptr<float[]> g_dis = std::make_unique<float[]>(nq * k);  // faiss 搜到的距离
    std::unique_ptr<idx_t[]> g_ids = std::make_unique<idx_t[]>(nq * k);  // faiss 搜到的编号

    auto start2 = std::chrono::high_resolution_clock::now();  // faiss 的开始时间
    index_faiss.nprobe = nlist;
    index_faiss.search(nq, queries.get(), k, g_dis.get(), g_ids.get());
    auto end2 = std::chrono::high_resolution_clock::now();  // faiss 的结束时间
    double time2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2).count() / 1e6;  // faiss 用的时间

    std::cout << std::format("Time_our:\t{}\nTime_faiss:\t{}\n", time, time2);
    double recall = calculate_recall(ids.get(), dis.get(), g_ids.get(), g_dis.get(), nq, k, MetricType::METRIC_IP);
    stats.recall = recall;
    stats.print();
    ASSERT_FLOAT_EQ(recall, 1);  // 召回率必须是 1
}