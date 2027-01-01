// 测试把三角剪枝用在 HNSW（另一种索引）上的效果，结果写进 CSV。目前没有编译。
// 这是前作 Tribase 的实验，和 Harmony 的分布式搜索无关
#include "hnswlib/hnswlib.h"
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <argparse/argparse.hpp>
#include <filesystem>
#include "tribase.h"

// 程序入口。argc、argv：命令行参数
int main(int argc, char* argv[]) {
    // Step 1：定义并解析命令行参数
    argparse::ArgumentParser program("hnswlibtest");  // 保存所有命令行参数
    program.add_argument("--benchmarks_path").help("benchmarks path").default_value(std::string("../benchmarks"));  // 数据集总目录
    program.add_argument("--dataset").help("dataset name").default_value(std::string("sift10k"));  // 数据集名字
    program.add_argument("--k").help("knn").default_value(size_t(1)).action([](const std::string& value) -> size_t { return std::stoul(value); });  // top-k 里的 k
    program.add_argument("--tag").help("csv tag").default_value(std::string(""));  // CSV 文件名的后缀
    program.add_argument("--pure_hnsw").help("use pure hnsw").default_value(false).implicit_value(true);  // 是否用原版 HNSW（不剪枝）
    program.add_argument("--build_only").help("build only").default_value(false).implicit_value(true);  // 是否只建索引，不搜索
    try {
        program.parse_args(argc, argv);
    } catch (const std::runtime_error& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }
    std::string csv_tag = program.get<std::string>("tag");  // CSV 文件名的后缀，没填就用当前时间
    if (csv_tag.empty()) {
        csv_tag = std::format("{:%m-%d-%H-%M}", std::chrono::system_clock::now());
    }
    std::string benchmarks_path = program.get<std::string>("benchmarks_path");  // 数据集总目录
    std::string dataset = program.get<std::string>("dataset");  // 数据集名字
    std::string base_path = std::format("{}/{}/origin/{}_base.fvecs", benchmarks_path, dataset, dataset);  // 底库向量的文件
    std::string query_path = std::format("{}/{}/origin/{}_query.fvecs", benchmarks_path, dataset, dataset);  // query 的文件

    bool pure_hnsw = program.get<bool>("pure_hnsw");  // 是否用原版 HNSW
    bool build_only = program.get<bool>("build_only");  // 是否只建索引

    std::string index_path = std::format("{}/{}/index/hnsw_index_tri={}.index", benchmarks_path, dataset, !pure_hnsw);  // HNSW 索引文件的路径

    using namespace tribase;
    CsvWriter csv_add_time(std::format("hnswlib_add_time_{}.csv", csv_tag), {"dataset", "pure_hnsw",  // 记录建索引的时间
                                                                             "ef_construction",
                                                                             "time"});

    // Step 2：读数据
    auto [codes, nb, d] = loadFvecs(base_path);  // codes：向量数据；nb：向量数；d：维度
    auto [queries, nq, _] = loadFvecs(query_path);  // queries：query 数据；nq：query 数
    size_t k = program.get<size_t>("k");  // top-k 里的 k
    size_t gt_k = 100;  // 标准答案每个 query 存几个

    size_t nlist = sqrt(nb);  // 簇的数量

    std::string groundtruth_path = std::format("{}/{}/result/groundtruth_{}.bin", benchmarks_path, dataset, gt_k);  // 标准答案文件的路径（没有用到）

    std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);  // 标准答案的距离
    std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);  // 标准答案的编号

    // Step 3：建 HNSW 索引
    int dim = d;  // 维度
    int max_elements = nb;      // Maximum number of elements, should be known beforehand  // 最多放几个向量
    int M = 16;                 // Tightly connected with internal dimensionality of the data  // 每个点连几条边，越大越准，也越占内存
                                // strongly affects the memory consumption
    int ef_construction = 500;  // Controls index search speed/build speed tradeoff  // 建索引时看多少个候选，越大越准，也越慢
    hnswlib::L2Space space(dim);  // 用 L2 距离
    hnswlib::HierarchicalNSW<float>* alg_hnsw = new hnswlib::HierarchicalNSW<float>(&space, max_elements, M, ef_construction, 100UL, false, !pure_hnsw);  // HNSW 索引

    float* data = codes.get();  // 向量数据的位置
    float* query_data = queries.get();  // query 数据的位置

    auto start_add = std::chrono::high_resolution_clock::now();  // 开始时间
    alg_hnsw->addPoint(data, 0);
#pragma omp parallel for
    for (int i = 1; i < nb; i++) {
        alg_hnsw->addPoint(data + i * dim, i);
    }
    auto end_add = std::chrono::high_resolution_clock::now();  // 结束时间
    double time_add = std::chrono::duration_cast<std::chrono::microseconds>(end_add - start_add).count() / 1e6;  // 建索引用的时间
    csv_add_time << dataset << pure_hnsw << ef_construction << time_add << std::endl;  // log

    // 只建索引：保存索引，记录大小，然后退出
    if (build_only) {
        alg_hnsw->saveIndex(index_path);
        CsvWriter csv_index_size(std::format("hnswlib_index_size_{}.csv", csv_tag), {"dataset", "tri", "size(MB)"});  // 记录索引的大小
        // std::cout << std::format("Index ({}) size: {} MB", index_path, std::filesystem::file_size(index_path) / 1024 / 1024) << std::endl;
        csv_index_size << dataset << !pure_hnsw << 1.0 * std::filesystem::file_size(index_path) / 1024 / 1024 << std::endl;
        return 0;
    }
    CsvWriter csv_recall(std::format("hnswlib_recall_{}.csv", csv_tag), {"dataset", "k", "ef", "tri_ef", "time", "min_time", "recall"});  // 记录召回率和时间

    // Step 4：用我们的索引搜全部簇，结果当作标准答案
    Index index(d, nlist, 0, METRIC_L2, OPT_TRIANGLE, 15, 1, 1, false);  // 我们的索引
    index.train(nb, codes.get());
    index.add(nb, codes.get());
    auto start = std::chrono::high_resolution_clock::now();  // 开始时间
    index.nprobe = nlist;
    Stats stats = index.search(nq, queries.get(), k, dis.get(), ids.get());  // 统计信息
    auto end = std::chrono::high_resolution_clock::now();  // 结束时间
    double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6;  // 搜索时间（没有用到）

    std::vector<size_t> efs;  // 要测的 ef：搜索时看多少个候选，越大越准，也越慢
    // = {100, 200, 300, 400, 500, 600, 700, 800, 900, 1000};
    for (size_t ef = k; ef < 30; ef++) {
        efs.push_back(ef);
    }
    for (size_t ef = std::max((size_t)30, k); ef < 100; ef += 10) {
        efs.push_back(ef);
    }
    // for (size_t ef = std::max((size_t)100, k); ef < 1000; ef += 100) {
    //     efs.push_back(ef);
    // }
    bool stop_flag = false;  // 召回率到 1 就停
    // Step 5：对每个 ef 和剪枝程度，测时间和召回率
    for (size_t ef : efs) {
        const int loop = 5;  // 重复几次
        std::unique_ptr<float[]> hnswlib_dis = std::make_unique<float[]>(nq * k);  // HNSW 搜到的距离
        std::unique_ptr<idx_t[]> hnswlib_ids = std::make_unique<idx_t[]>(nq * k);  // HNSW 搜到的编号
        alg_hnsw->setEf(ef);

        //         auto start3 = std::chrono::high_resolution_clock::now();
        //         for (int t = 0; t < loop; t++) {
        // #pragma omp parallel for
        //             for (int i = 0; i < nq; i++) {
        //                 auto ret = alg_hnsw->searchKnn(query_data + i * d, k);
        //                 size_t sz = k - 1;
        //                 while (!ret.empty()) {
        //                     hnswlib_dis[i * k + sz] = ret.top().first;
        //                     hnswlib_ids[i * k + sz] = ret.top().second;
        //                     ret.pop();
        //                 }
        //             }
        //         }
        //         auto end3 = std::chrono::high_resolution_clock::now();
        //         double time3 = std::chrono::duration_cast<std::chrono::microseconds>(end3 - start3).count() / 1e6 / loop;

        //         double hnswlib_recall = calculate_recall(hnswlib_ids.get(), hnswlib_dis.get(), ids.get(), dis.get(), nq, k, MetricType::METRIC_L2);

        for (int64_t delta = 1; ef >= delta; delta += 4 * (delta >= 30) + 1) {  // delta：ef 减少多少
            if (pure_hnsw) {
                delta = ef;
            }
            size_t tri_ef = ef - delta;  // 剪枝用的 ef
            auto start4 = std::chrono::high_resolution_clock::now();  // 开始时间
            double min_time = 1e9;  // 最快的一次用了多久
            for (int t = 0; t < loop; t++) {
                auto start5 = std::chrono::high_resolution_clock::now();  // 这一次的开始时间
#pragma omp parallel for
                for (int i = 0; i < nq; i++) {
                    auto ret = alg_hnsw->searchKnn(query_data + i * d, k, nullptr, tri_ef);  // 一个 query 的搜索结果
                    size_t sz = k - 1;  // 结果从后往前放，这是当前位置
                    while (!ret.empty()) {
                        hnswlib_dis[i * k + sz] = ret.top().first;
                        hnswlib_ids[i * k + sz] = ret.top().second;
                        ret.pop();
                    }
                }
                auto end5 = std::chrono::high_resolution_clock::now();  // 这一次的结束时间
                double time5 = std::chrono::duration_cast<std::chrono::microseconds>(end5 - start5).count() / 1e6;  // 这一次用的时间
                min_time = std::min(min_time, time5);
            }
            auto end4 = std::chrono::high_resolution_clock::now();  // 结束时间
            double time4 = std::chrono::duration_cast<std::chrono::microseconds>(end4 - start4).count() / 1e6 / loop;  // 平均每次的时间
            double hnswlib_recall2 = calculate_recall(hnswlib_ids.get(), hnswlib_dis.get(), ids.get(), dis.get(), nq, k, MetricType::METRIC_L2);  // 召回率
            csv_recall << dataset << k << ef << tri_ef << time4 << min_time << hnswlib_recall2 << std::endl;  // log
            if (hnswlib_recall2 >= 1 - 1e-7 && tri_ef == 0) {
                stop_flag = true;
                break;
            }
        }
        if (stop_flag) {
            break;
        }
    }
}

// 下面注释掉的是作者的旧版本
// int main(int argc, char* argv[]) {
//     argparse::ArgumentParser program("hnswlibtest");
//     program.add_argument("--benchmarks_path").help("benchmarks path").default_value(std::string("../benchmarks"));
//     program.add_argument("--dataset").help("dataset name").default_value(std::string("msong"));
//     program.add_argument("--k").help("knn").default_value(size_t(100)).action([](const std::string& value) -> size_t { return std::stoul(value); });
//     try {
//         program.parse_args(argc, argv);
//     } catch (const std::runtime_error& err) {
//         std::cerr << err.what() << std::endl;
//         std::cerr << program;
//         return 1;
//     }
//     std::string benchmarks_path = program.get<std::string>("benchmarks_path");
//     std::string dataset = program.get<std::string>("dataset");
//     std::string base_path = std::format("{}/{}/origin/{}_base.fvecs", benchmarks_path, dataset, dataset);
//     std::string query_path = std::format("{}/{}/origin/{}_query.fvecs", benchmarks_path, dataset, dataset);

//     using namespace tribase;
//     auto [codes, nb, d] = loadFvecs(base_path);
//     auto [queries, nq, _] = loadFvecs(query_path);
//     size_t k = program.get<size_t>("k");
//     size_t gt_k = 100;

//     size_t nlist = sqrt(nb);

//     std::string groundtruth_path = std::format("{}/{}/result/groundtruth_{}.bin", benchmarks_path, dataset, gt_k);
//     std::unique_ptr<idx_t[]> ground_truth_I = std::make_unique<idx_t[]>(k * nq);
//     std::unique_ptr<float[]> ground_truth_D = std::make_unique<float[]>(k * nq);
//     loadResults(groundtruth_path, ground_truth_I.get(), ground_truth_D.get(), nq, k);

//     Index index(d, nlist, 0, METRIC_L2, OPT_TRIANGLE, 15, 1, 1, false);
//     index.train(nb, codes.get());
//     index.add(nb, codes.get());

//     faiss::IndexFlatL2 quantizer(d);  // the other index
//     faiss::IndexIVFFlat index_faiss(&quantizer, d, nlist);
//     index_faiss.nprobe = nlist;
//     index_faiss.train(nb, codes.get());
//     index_faiss.add(nb, codes.get());

//     std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);
//     std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);

//     auto start = std::chrono::high_resolution_clock::now();
//     index.nprobe = nlist;
//     Stats stats = index.search(nq, queries.get(), k, dis.get(), ids.get());
//     auto end = std::chrono::high_resolution_clock::now();
//     double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6;

//     std::unique_ptr<float[]> faiss_dis = std::make_unique<float[]>(nq * k);
//     std::unique_ptr<idx_t[]> faiss_ids = std::make_unique<idx_t[]>(nq * k);

//     auto start2 = std::chrono::high_resolution_clock::now();
//     index_faiss.nprobe = nlist;
//     index_faiss.search(nq, queries.get(), k, faiss_dis.get(), faiss_ids.get());
//     auto end2 = std::chrono::high_resolution_clock::now();
//     double time2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2).count() / 1e6;

//     std::cout << std::format("Time_our:\t{}\nTime_faiss:\t{}\n", time, time2);
//     double recall = calculate_recall(ids.get(), dis.get(), faiss_ids.get(), faiss_dis.get(), nq, k, MetricType::METRIC_L2);
//     // result_info(ids.get(), dis.get(), ground_truth_I.get(), ground_truth_D.get(), nq, k, MetricType::METRIC_L2);
//     // double faiss_recall = calculate_recall(faiss_ids.get(), faiss_dis.get(), ground_truth_I.get(), ground_truth_D.get(), nq, k, MetricType::METRIC_L2);
//     double faiss_recall = 1;
//     // result_info(faiss_ids.get(), faiss_dis.get(), ground_truth_I.get(), ground_truth_D.get(), nq, k, MetricType::METRIC_L2);
//     std::cout << recall << " " << faiss_recall << std::endl;

//     stats.recall = recall;
//     stats.print();
//     {
//         int dim = d;
//         int max_elements = nb;      // Maximum number of elements, should be known beforehand
//         int M = 16;                 // Tightly connected with internal dimensionality of the data
//                                     // strongly affects the memory consumption
//         int ef_construction = 500;  // Controls index search speed/build speed tradeoff
//         hnswlib::L2Space space(dim);
//         hnswlib::HierarchicalNSW<float>* alg_hnsw = new hnswlib::HierarchicalNSW<float>(&space, max_elements, M, ef_construction);

//         float* data = codes.get();
//         float* query_data = queries.get();
//         alg_hnsw->addPoint(data, 0);
// #pragma omp parallel for
//         for (int i = 1; i < nb; i++) {
//             alg_hnsw->addPoint(data + i * dim, i);
//         }

//         std::vector<size_t> efs;
//         // = {100, 200, 300, 400, 500, 600, 700, 800, 900, 1000};
//         for (size_t ef = k; ef < 30; ef++) {
//             efs.push_back(ef);
//         }
//         for (size_t ef = std::max((size_t)30, k); ef < 100; ef += 10) {
//             efs.push_back(ef);
//         }
//         for (size_t ef = std::max((size_t)100, k); ef < 1000; ef += 100) {
//             efs.push_back(ef);
//         }
//         for (size_t ef : efs) {
//             std::unique_ptr<float[]> hnswlib_dis = std::make_unique<float[]>(nq * k);
//             std::unique_ptr<idx_t[]> hnswlib_ids = std::make_unique<idx_t[]>(nq * k);
//             alg_hnsw->setEf(ef);

//             auto start3 = std::chrono::high_resolution_clock::now();
// #pragma omp parallel for
//             for (int i = 0; i < nq; i++) {
//                 auto ret = alg_hnsw->searchKnn(query_data + i * d, k);
//                 size_t sz = k - 1;
//                 while (!ret.empty()) {
//                     hnswlib_dis[i * k + sz] = ret.top().first;
//                     hnswlib_ids[i * k + sz] = ret.top().second;
//                     ret.pop();
//                 }
//             }
//             auto end3 = std::chrono::high_resolution_clock::now();
//             double time3 = std::chrono::duration_cast<std::chrono::microseconds>(end3 - start3).count() / 1e6;
//             std::cout << std::format("Time_our:\t{}\nTime_faiss:\t{}\nTime_hnswlib:\t{}\n", time, time2, time3);

//             double hnswlib_recall = calculate_recall(hnswlib_ids.get(), hnswlib_dis.get(), faiss_ids.get(), faiss_dis.get(), nq, k, MetricType::METRIC_L2);
//             // std::cout << "ef:" << ef << "\t" << "hnswlib_recall:" << hnswlib_recall << std::endl;
//             std::cout << std::format("ef: {}\thnswlib_recall: {}\n", ef, hnswlib_recall);
//         }
//     }
// }