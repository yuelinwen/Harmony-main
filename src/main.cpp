// ============================================================================
// main.cpp：前作 Tribase 留下的单机小程序（编译出来叫 main），比较不同优化等级和 faiss 的时间。
// Harmony 的入口不是这里，是 query.cpp。
//
// 注意：这里没有设置 index.param，而现在的 Index::search 要靠 param 决定用哪种切法，
// 所以这个程序现在得不到正确的搜索结果，只适合当参考。
// ============================================================================
#include <argparse/argparse.hpp>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include "tribase.h"
#include "utils.h"
using namespace harmony;
// 程序入口。argc、argv：命令行参数
int main(int argc, char* argv[]) {
    // Step 1：定义并解析命令行参数
    argparse::ArgumentParser program("tribase");  // 保存所有命令行参数
    program.add_argument("--base_file").help("base file path").default_value(std::string("../benchmarks/sift10k/origin/sift10k_base.fvecs"));  // 底库向量的文件
    program.add_argument("--query_file").help("query file path").default_value(std::string("../benchmarks/sift10k/origin/sift10k_query.fvecs"));  // query 的文件
    program.add_argument("--nlist").help("number of clusters").default_value(0ul).action([](const std::string& value) -> size_t { return std::stoul(value); });  // 簇的数量，0 表示自动
    program.add_argument("--nprobe").help("number of clusters to search").default_value(1ul).action([](const std::string& value) -> size_t { return std::stoul(value); });  // 每个 query 搜几个簇
    program.add_argument("--k").help("number of nearest neighbors").default_value(100ul).action([](const std::string& value) -> size_t { return std::stoul(value); });  // top-k 里的 k
    program.add_argument("--opt_level").help("optimization level").default_value(OptLevel::OPT_ALL).action([](const std::string& value) -> OptLevel { return str2OptLevel(value); });  // 优化等级
    program.add_argument("--output_file").help("output file path").default_value(std::string("../benchmarks/sift10k/result/result.txt"));  // 结果写到哪里

    try {
        program.parse_args(argc, argv);
    } catch (const std::runtime_error& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    // 读出参数
    [[maybe_unused]] std::string base_file = program.get<std::string>("base_file");  // 底库向量的文件
    [[maybe_unused]] std::string query_file = program.get<std::string>("query_file");  // query 的文件
    [[maybe_unused]] size_t nlist = program.get<size_t>("nlist");  // 簇的数量
    [[maybe_unused]] size_t nprobe = program.get<size_t>("nprobe");  // 每个 query 搜几个簇
    [[maybe_unused]] size_t k = program.get<size_t>("k");  // top-k 里的 k
    [[maybe_unused]] OptLevel opt_level = program.get<OptLevel>("opt_level");  // 优化等级
    [[maybe_unused]] std::string output_file = program.get<std::string>("output_file");  // 结果文件

    // Step 2：读数据
    auto [base, nb, d] = loadFvecs(base_file);  // base：底库向量；nb：向量数；d：维度
    auto [query, nq, _] = loadFvecs(query_file);  // query：query 数据；nq：query 数

    // 没填 nlist：用向量数的平方根，并搜其中 10% 的簇
    if (nlist == 0) {
        nlist = static_cast<size_t>(std::sqrt(nb));
        nprobe = (nlist + 9) / 10;
    }

    // Step 3：训练索引，加入向量
    // Index index(d, nlist, nprobe, MetricType::METRIC_L2, OptLevel::OPT_SUBNN_IP);
    Index index(d, nlist, nprobe, MetricType::METRIC_L2, opt_level);  // Harmony 的索引
    std::unique_ptr<float[]> distances(new float[nq * k]);  // 搜到的距离
    std::unique_ptr<idx_t[]> labels(new idx_t[nq * k]);  // 搜到的编号

    Stopwatch sw;  // 计时器
    index.train(nb, base.get());
    std::cout << "train time: " << sw.elapsedSeconds(true) << "s" << std::endl;
    index.add(nb, base.get());
    std::cout << "add time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    // Step 4：用不同的优化等级各搜一次，比较时间
    index.search(nq, query.get(), k, distances.get(), labels.get());
    std::cout << "search time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    index.opt_level = OptLevel::OPT_TRIANGLE;
    index.search(nq, query.get(), k, distances.get(), labels.get());
    std::cout << "search time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    index.opt_level = OptLevel::OPT_SUBNN_L2;
    index.search(nq, query.get(), k, distances.get(), labels.get());
    std::cout << "search time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    index.opt_level = OptLevel::OPT_SUBNN_IP;
    index.search(nq, query.get(), k, distances.get(), labels.get());
    std::cout << "search time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    // Step 5：把结果写进文件
    writeResultsToFile(labels.get(), distances.get(), nq, k, output_file);
    std::cout << "write time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    // Step 6：用 faiss 做同样的事，当作对比
    faiss::IndexFlatL2 quantizer(d);  // faiss 用来找最近簇中心的索引
    faiss::IndexIVFFlat index2(&quantizer, d, nlist);  // faiss 的 IVF 索引
    index2.nprobe = nprobe;
    std::unique_ptr<idx_t[]> I(new idx_t[k * nq]);  // faiss 搜到的编号
    std::unique_ptr<float[]> D(new float[k * nq]);  // faiss 搜到的距离
    Stopwatch sw2;  // faiss 的计时器
    index2.train(nb, base.get());
    std::cout << "train time: " << sw2.elapsedSeconds(true) << "s" << std::endl;
    index2.add(nb, base.get());
    std::cout << "add time: " << sw2.elapsedSeconds(true) << "s" << std::endl;
    index2.search(nq, query.get(), k, D.get(), I.get());
    std::cout << "search time: " << sw2.elapsedSeconds(true) << "s" << std::endl;
    writeResultsToFile(I.get(), D.get(), nq, k, output_file + ".faiss");
}