// ============================================================================
// query.cpp：整个程序的入口（编译出来的可执行文件叫 query）。看源码从这里开始。
//
// 程序用 mpirun 启动，例如 mpirun -n 9 ./query ...，就是 9 个进程：
//   rank 0     = master：读数据、建索引、把数据发给 worker、收结果、算召回率
//   rank 1 ~ 8 = worker：只负责算距离，把结果发回 master
//
// main() 的步骤（下面代码里用同样的编号）：
//   Step 1   定义命令行参数
//   Step 2   解析命令行参数
//   Step 3   启动 MPI，拿到自己的编号 rank
//   Step 4   读出参数，决定用哪种切法（mode）
//   Step 5   分工：rank 不是 0 的去当 worker，rank 0 继续往下当 master
//   ---------------- 从这里开始只有 master 执行 ----------------
//   Step 6   读出 master 要用的参数，拼出各种文件路径
//   Step 7   读数据集大小，给没填的参数设默认值（nlist、warmup、nprobe）
//   Step 8   决定索引文件的路径
//   Step 9   读 query，检查能不能平均切开
//   Step 10  准备标准答案（groundtruth），后面算召回率要用
//   Step 11  （可选 --run_faiss）只跑 faiss，做对比用
//   Step 12  准备 Harmony 自己的索引：有缓存就加载，没有就训练
//   Step 13  定义 doSearch：发数据 → 搜索 → 收尾 → 统计
//   Step 14  对每个 nprobe 跑一次 doSearch，打印结果并写进 CSV
//   ---------------- master 部分结束 ----------------
//   Step 15  关闭 MPI，程序结束
//
// 常用的词（代码里的编号大多从 0 开始）：
//   worker = 一个进程（一台机器）；team = 几个 worker 组成一队，一个 team 管一部分向量
//   group  = 把所有 query 平分成几组；block = 把一个 group 的 query 再平分成几段
//   例子 2×4：8 个 worker 分成 2 个 team，每个 team 4 个 worker。
//             1000 个 query 分成 2 个 group（各 500 个），每个 group 分成 4 个 block（各 125 个）。
// ============================================================================
#include <faiss/IndexFlat.h>  // faiss 的“暴力比较”索引，这里用来给向量找最近的簇中心
#include <faiss/IndexIVFFlat.h>  // faiss 的 IVF 索引，用来算标准答案和做对比
#include <faiss/index_io.h>  // 读写 faiss 索引文件
#include <mpi.h>  // MPI：多个进程（多台机器）之间收发数据

#include <argparse/argparse.hpp>  // 解析命令行参数的库
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>  // 新: std::iota
#include <random>  // 新: std::mt19937
#include <string>
#include <vector>

#include "adsampling.h"  // 新: --adsampling
#include "cost_plan.h"  // 新: --cost-model
#include "dade_plug.h"  // 新: --dade-stripe。只能在这个 .cpp 里包含，原因见文件开头
#include "load_aware.h"  // 新: --load-aware
#include "measure.h"  // 新: 测量
#include "tribase.h"  // 引入 Harmony 的核心：Index、common、utils
#include "utils.h"  // 工具函数：读数据、计时、算距离、算召回率

using namespace harmony;

using namespace std;
// 比较两个字符串是否相同，不分大小写（例如 "L2" 和 "l2" 算相同）。
// a、b：要比较的两个字符串。
bool str_lower_equal(const std::string& a, const std::string& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),  // 逐个字符比较
                      [](char a, char b) { return std::tolower(a) == std::tolower(b); });  // 先都变成小写再比
}

// worker 的主函数：按切法选一种 worker，然后“初始化 → 搜索”。一个 worker 进程只会执行一次。
//   rank      当前 worker 的编号，从 1 开始
//   cut       是否剪枝（部分距离已经超过阈值就不再算）
//   mode      切法，见 Index::SearchMode
//   blockSend true = 发完一个 block 要等对方收到才继续；false = 发出去就继续算
//   minorCut  true = 在自己那一段维度里再分 4 小段，每小段都检查一次能不能剪
// 新: 多了最后两个参数。adsCfg：用 --adsampling 时是它的设置，否则是 nullptr。dadeCfg：用 --dade-stripe 时是它的设置，否则是 nullptr
int workerMain(int rank, bool cut, Index::SearchMode mode, bool blockSend, bool minorCut, const ads::Config* adsCfg,
               const dadeplug::Config* dadeCfg) {
    if (mode == Index::SearchMode::DIVIDE_IVF) {  // 切法一：只按向量切（每个 worker 拿一部分簇，维度完整）
        BaseWorker worker;
        worker.init(rank);  // 接收自己那部分簇，以及 query
        worker.search(cut);  // 搜索，并把结果发回 master
    } else if (mode == Index::SearchMode::DIVIDE_DIM) {  // 切法二：只按维度切（每个 worker 有全部向量，但只有一段维度）
        Worker node;  // 只按维度切用的 worker
        node.init(rank, blockSend);  // 接收数据
        // node.uniWatch.print("workerMain", false);
        node.search(cut);  // 搜索
        node.postSearch();  // 把剪枝率发给 master
    } else {  // 切法三（默认）：混合切，先按向量分给 team，team 内再按维度切
        dadeplug::Tables dadeTables;  // 新: --dade-stripe 的特征值和误差表
        if (dadeCfg != nullptr) {
            dadeplug::bcastTables(dadeTables);  // 收 master 发来的特征值和误差表
        }
        GroupWorker worker;  // 混合切法用的 worker，重点看这个
        worker.init(rank, blockSend);  // ① 接收自己那部分簇，只留自己那段维度（node.cpp: GroupWorker::init）
        worker.fillChainPos();  // 新: 测量：记下自己在每个 block 里排第几
        // 新: ADSampling 和 DADE：先算好每个 block 要在哪几维判断、r 乘多少
        const size_t blockDim = worker.info.block_dim;
        if (adsCfg != nullptr) {
            const float epsilon0 = adsCfg->epsilon0;
            std::vector<std::vector<ads::Test>> tests;
            for (int pos : worker.chainPos)
                tests.push_back(ads::buildTests(pos * blockDim, blockDim, worker.info.teamSize * blockDim,
                                                adsCfg->deltaD,
                                                [&](int D, int i) { return ads::ratio(D, i, epsilon0); }));
            worker.setTests(std::move(tests));
        } else if (dadeCfg != nullptr) {
            worker.setTests(dadeplug::stripeTests(dadeTables, worker.chainPos, blockDim, dadeCfg->deltaD));
        }
        worker.receiveQuery();  // ② 接收 query（node.cpp: GroupWorker::receiveQuery）
        worker.search(cut, minorCut);  // ③ 搜索（node.cpp: GroupWorker::search）
        // node.postSearch();
    }
    return 0;
}
// 程序入口。argc、argv：命令行参数的个数和内容。master 和 worker 都从这里开始执行。
int main(int argc, char* argv[]) {
    // ===== Step 1：定义命令行参数（名字、默认值、说明）=====
    argparse::ArgumentParser program("harmony");  // program：保存所有命令行参数
    program.add_argument("--benchmarks_path")  // 数据集所在的总目录
        .help("benchmarks path")
        .default_value(std::string("/home/xuqian/Triangle/benchmarks"));
    program.add_argument("--dataset").help("dataset name").default_value(std::string("msong"));  // 数据集名字，例如 sift1m、msong
    program.add_argument("--input_format").help("format of the dataset").default_value(std::string("fvecs"));  // 输入文件格式，默认 fvecs
    program.add_argument("--output_format").help("format of the output").default_value(std::string("bin"));  // 标准答案文件的格式，默认 bin
    program.add_argument("--k")  // 每个 query 要找几个最近邻（top-k），默认 100
        .help("number of nearest neighbors")
        .default_value(100ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--nprobes")  // 每个 query 搜几个簇，可以填多个；0 表示搜全部簇
        .default_value(std::vector<size_t>({0ul}))
        .nargs(0, 100)
        .help("number of clusters to search")
        .scan<'u', size_t>();
    program.add_argument("--opt_levels")  // 优化等级（前作 Tribase 留下的三角不等式剪枝），默认不用
        .default_value(std::vector<std::string>({"OPT_NONE"}))
        .nargs(0, 10)
        .help("optimization levels");
    program.add_argument("--train_only").default_value(false).implicit_value(true).help("train only");  // 只训练索引，不搜索
    program.add_argument("--cache").default_value(false).implicit_value(true).help("use cached index");  // 有现成的索引文件就直接用
    // 新: 测量：建好的索引不存到硬盘（硬盘不够时用）。搜索用的是内存里的索引，结果不变
    program.add_argument("--no_save_index")
        .default_value(false)
        .implicit_value(true)
        .help("do not write a newly built Harmony or Faiss index to disk (search unchanged; --cache then finds "
              "nothing to load next run)");
    // 新: 测量：作者按 10000 个 query 给 worker 留内存，数据大时会不够。这里可以改小；如果不够放，程序会报错停止
    program.add_argument("--presume_nq")
        .default_value(0)
        .scan<'i', int>()
        .help("size worker buffers for this many queries instead of the authors' 10000 (0 = keep 10000); "
              "must be >= the query count");
    program.add_argument("--sub_nprobe_ratio")  // Tribase 留下的参数：簇内子索引的搜索比例
        .default_value(1.0f)
        .help("ratio of the number of subNNs to the number of clusters")
        .action([](const std::string& value) -> float { return std::stof(value); });
    program.add_argument("--metric").default_value("l2").help("metric type");  // 距离类型：l2（欧氏距离）或 ip（内积）
    program.add_argument("--run_faiss").default_value(false).implicit_value(true).help("run faiss");  // 只跑 faiss，做对比
    program.add_argument("--loop").default_value(1ul).action(  // 同一个搜索重复几次，取平均时间
        [](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--nlist").default_value(0ul).action(  // 簇的数量；0 表示用“向量数的平方根”
        [](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--verbose").default_value(false).implicit_value(true).help("verbose");  // 打印更多信息
    program.add_argument("--ratios")  // 搜索比例（Tribase 留下的参数）
        .default_value(std::vector<float>({1.0f}))
        .nargs(0, 100)
        .help("search ratio")
        .scan<'f', float>();
    program.add_argument("--csv").help("csv result file").default_value(std::string(""));  // 结果 CSV 的路径；不填就用默认路径
    program.add_argument("--dataset_info")  // 只输出数据集的大小信息，然后退出
        .help("only output dataset-info to csv file")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--early_stop").help("early stop").default_value(false).implicit_value(true);  // 召回率到 1 就停（实际不起作用，见 Step 14 的说明）
    program.add_argument("--block")  // 每个 group 分成几个 block
        .help("number of blocks")
        .default_value(0ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--warmup_list_size")  // 预热时，每个簇取前几个向量
        .help("how many vectors in a list are used to warmup heap")
        .default_value(0ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--warmup_list")  // 预热时，搜最近的几个簇
        .help("how many lists are used to warmup heap")
        .default_value(10ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--disablePruning").help("set pruning disabled").default_value(false).implicit_value(true);  // 关掉剪枝（默认剪枝是开的）
    program.add_argument("--minorCut").help("set minor pruning enabled").default_value(false).implicit_value(true);  // 打开“段内再检查 4 次”的细剪枝（只对混合切有效）
    program.add_argument("--disableOrderOpt")  // 关掉“错开顺序”的优化（只对 block 切法有效，混合切总是错开）
        .help("disable block search order optimization")
        .default_value(false)
        .implicit_value(true);
    // program.add_argument("--divideIVF")
    //     .help("disable search order optimization")
    //     .default_value(false)
    //     .implicit_value(true);
    // program.add_argument("--period")
    //     .default_value(false)
    //     .implicit_value(true);
    // program.add_argument("--inBalance")
    //     .default_value(false)
    //     .implicit_value(true);
    program.add_argument("--blockSend")  // 用阻塞式发送：发完等对方收到再继续
        .help("use blocking MPI_Send instead of unblocking MPI_Isend with search phase")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--fullWarmUp")  // 直接用标准答案当预热阈值（只用于实验，而且只对 block 切法有效）
        .help("use groundtruth to warmup heap")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--group")  // query 分成几个 group
        .help("The number of groups the nq query vectors need to be divided into.")
        .default_value(1ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--team")  // worker 分成几个 team
        .help(
            "The number of teams the workers need to be divided into. Each team handles an individual part of base "
            "vectors")
        .default_value(1ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--mode")  // 切法：base=只按向量，block=只按维度，group=混合，original=单机，brute=暴力
        .help("The mode of search")
        .default_value(std::string("group"))
        .choices("base", "group", "block", "original", "brute");  // Only these choices are valid
    program.add_argument("--HardInBalance").help("enable hard inBalance").default_value(false).implicit_value(true);  // 故意制造负载不均衡（做实验用，不是优化）
    program.add_argument("--HardInBalanceRatio")  // team 内部的不均衡程度，0 = 完全均衡
        .help("control how inbalanced the search would be, 0.0 is perfectly balanced")
        .default_value(0.0f)
        .scan<'f', float>();

    program.add_argument("--HardInBalanceTeamRatio")  // team 之间的不均衡程度，0 = 完全均衡
        .help("control how inbalanced the search would be, 0.0 is perfectly balanced")
        .default_value(0.0f)
        .scan<'f', float>();
    program.add_argument("--HardInBalanceTeam")  // 做不均衡实验时，把 worker 分成几个 team
        .help("number of Hard InBalance Team")
        .default_value(0ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--brute_force_search_ratio")  // 暴力搜索时只比较前多少比例的向量
        .help("")
        .default_value(1.0f)
        .scan<'f', float>();
    // 新: 测量：方法的名字，每次运行只能选一个。--baseline = 作者原来的搜索，也是默认值。
    // 以后加新方法时，在这里加一个参数，并写进下面的 kVariants
    program.add_argument("--baseline")
        .help("variant: the authors' original Harmony search (hybrid vector + dimension partition); "
              "the default when no variant flag is given")
        .default_value(false)
        .implicit_value(true);
    // ---- 新: ADSampling（adsampling.h） ----
    program.add_argument("--adsampling")
        .help("variant: Harmony with ADSampling's early stop inside every worker's slice")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--ads_eps0")
        .help("--adsampling: epsilon0, larger = safer, prunes less")
        .default_value(2.1f)
        .scan<'f', float>();
    program.add_argument("--ads_delta_d")
        .help("--adsampling: dimensions between two tests")
        .default_value(32ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--ads_seed")
        .help("--adsampling: seed of the random rotation")
        .default_value(0u)
        .scan<'u', unsigned>();
    // ---- 新: DADE stripe（dade_plug.h、order.h） ----
    program.add_argument("--dade-stripe")
        .help("variant: DADE's early stop with striped storage, so every candidate walks the most important PCA "
              "dims first; needs the files from scripts/dade/ and at least 2 workers per team")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--stripe_compact")
        .help("--dade-stripe: forward only the candidates that are not pruned yet")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--dade_ps")
        .help("--dade-stripe: significance, picks E/<ps>.fvecs")
        .default_value(0.1f)
        .scan<'f', float>();
    program.add_argument("--dade_delta_d")
        .help("--dade-stripe: dimensions between two tests")
        .default_value(32ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--dade_dir")
        .help("--dade-stripe: folder with P.fvecs, LMD.fvecs and E/; default <benchmarks_path>/<dataset>/dade")
        .default_value(std::string(""));
    // ---- 新: load-aware（load_aware.h）。baseline、adsampling、dade-stripe 都可以加 ----
    program.add_argument("--load-aware")
        .help("give the lists to the teams so that every team gets the same work, instead of ranges of list ids")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--load_route")
        .help("--load-aware: search a query first in the team that holds its nearest lists")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--load_history")
        .help("--load-aware: file with past queries (fvecs) that show how often each list is probed; default: 1000 "
              "random base vectors. With --HardInBalance only the number of queries is taken from it, and their lists "
              "are drawn again with another seed")
        .default_value(std::string(""));
    program.add_argument("--load_quota")
        .help("--load-aware: a team stores at most this many times its even share of the base vectors")
        .default_value(1.1)
        .scan<'g', double>();
    // ---- 新: cost model（cost_plan.h）。baseline、adsampling、dade-stripe 都可以加 ----
    program.add_argument("--cost-model")
        .help("before the search, estimate the time of every layout and take the fastest; do not give --team, --group "
              "and --block. Raises --presume_nq when the layout needs it")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--cost_plan")
        .help("only print the estimates of --cost-model; the run keeps its own --team, --group and --block")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--cost_plan_sample")
        .help("--cost-model, --cost_plan: how many random queries the master searches for the estimate")
        .default_value(100ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--cost_plan_seed")
        .help("--cost-model, --cost_plan: seed for drawing them")
        .default_value(0u)
        .scan<'u', unsigned>();
    program.add_argument("--cost_plan_alpha")
        .help("--cost-model, --cost_plan: alpha in the paper's cost, which is only printed")
        .default_value(1.0)
        .scan<'g', double>();
    // 新: 测量：CSV 放在哪个文件夹
    program.add_argument("--measurements_dir")
        .help("folder the measurement CSVs are appended to; default <benchmarks_path>/<dataset>/result/measurements")
        .default_value(std::string(""));
    // 新: 测量：检查结果用，不影响搜索
    program.add_argument("--result_diag")
        .help("print a hash of the returned ids and one line per worker")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--result_dump")
        .help("write the returned ids (nq x k int64) to this file")
        .default_value(std::string(""));
    // ===== Step 2：解析命令行参数，写错就打印用法并退出 =====
    try {
        program.parse_args(argc, argv);
    } catch (const std::runtime_error& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    if (int p = program.get<int>("presume_nq"); p != 0) {  // 新: --presume_nq
        if (p < 0) {
            std::cerr << "--presume_nq must be positive" << std::endl;
            return 1;
        }
        presumeNq = p;
        presumeNqOverridden = true;
    }
    // 新: 测量：这次运行用哪个方法
    static const char* kVariants[] = {"baseline", "adsampling", "dade-stripe"};
    std::string variant;
    for (const char* v : kVariants) {
        if (program.get<bool>(v)) {
            if (!variant.empty()) {
                std::cerr << "pick one variant, got --" << variant << " and --" << v << std::endl;
                return 1;
            }
            variant = v;
        }
    }
    if (variant.empty()) {
        variant = "baseline";
    }

    // ---- 新: ADSampling 和 DADE stripe 的设置。每个进程读的参数一样，所以不用再广播 ----
    const bool adsampling = (variant == "adsampling");
    dadeStripe = (variant == "dade-stripe");
    stripeCompact = program.get<bool>("stripe_compact");
    ads::Config adsCfg;
    adsCfg.epsilon0 = program.get<float>("ads_eps0");
    adsCfg.deltaD = program.get<size_t>("ads_delta_d");
    adsCfg.seed = program.get<unsigned>("ads_seed");
    dadeplug::Config dadeCfg;
    dadeCfg.ps = program.get<float>("dade_ps");
    dadeCfg.deltaD = program.get<size_t>("dade_delta_d");
    dadeCfg.dir = program.get<std::string>("dade_dir");
    if (dadeCfg.dir.empty()) {
        dadeCfg.dir = program.get<std::string>("benchmarks_path") + "/" + program.get<std::string>("dataset") + "/dade";
    }
    // 新: 不能一起用的参数，直接报错，免得跑出来的结果和想的不一样
    std::string wrong;
    for (const char* f : {"--ads_eps0", "--ads_delta_d", "--ads_seed"})
        if (!adsampling && program.is_used(f)) wrong = std::string(f) + " only applies to --adsampling";
    for (const char* f : {"--stripe_compact", "--dade_ps", "--dade_delta_d", "--dade_dir"})
        if (!dadeStripe && program.is_used(f)) wrong = std::string(f) + " only applies to --dade-stripe";
    if (adsampling || dadeStripe) {
        if (program.get<std::string>("--mode") != "group") wrong = "--" + variant + " needs --mode group";
        for (const char* f : {"disablePruning", "minorCut", "run_faiss"})
            if (program.get<bool>(f)) wrong = "--" + variant + " cannot be combined with --" + f;
        if (stripeCompact && program.get<bool>("blockSend"))
            wrong = "--stripe_compact always sends without blocking, so it cannot be combined with --blockSend";
        if (adsCfg.deltaD == 0 || !(adsCfg.epsilon0 >= 0.0f)) wrong = "--ads_delta_d must be > 0 and --ads_eps0 >= 0";
        if (dadeCfg.deltaD == 0 || !(dadeCfg.ps > 0.0f && dadeCfg.ps < 1.0f))
            wrong = "--dade_delta_d must be > 0 and --dade_ps in (0, 1)";
    }
    // ---- 新: load-aware 和 cost model 的设置 ----
    loadAware = program.get<bool>("load-aware");
    const bool loadRoute = program.get<bool>("load_route");
    const bool costModel = program.get<bool>("cost-model");
    const bool costPlan = costModel || program.get<bool>("cost_plan");  // 两个都要估算，只有 --cost-model 会换布局
    for (const char* f : {"--load_route", "--load_history", "--load_quota"})
        if (!loadAware && program.is_used(f)) wrong = std::string(f) + " only applies to --load-aware";
    for (const char* f : {"--cost_plan_sample", "--cost_plan_seed", "--cost_plan_alpha"})
        if (!costPlan && program.is_used(f)) wrong = std::string(f) + " only applies to --cost-model and --cost_plan";
    if (loadAware || costPlan) {
        const std::string flag = loadAware ? "--load-aware" : costModel ? "--cost-model" : "--cost_plan";
        // 分簇和选布局都是针对一次搜索做的
        if (program.get<std::string>("--mode") != "group" || program.get<size_t>("loop") != 1 ||
            program.get<std::vector<size_t>>("nprobes").size() != 1 ||
            program.get<std::vector<std::string>>("opt_levels").size() != 1 ||
            program.get<std::vector<float>>("ratios").size() != 1)
            wrong = flag + " needs --mode group, --loop 1 and one value for --nprobes, --opt_levels and --ratios";
        for (const char* f : {"disablePruning", "run_faiss", "fullWarmUp"})
            if (program.get<bool>(f)) wrong = flag + " cannot be combined with --" + f;
    }
    if (loadAware && !(program.get<double>("load_quota") >= 1)) wrong = "--load_quota must be >= 1";
    if (costPlan) {
        if (program.get<bool>("minorCut")) wrong = "--cost-model and --cost_plan cannot be combined with --minorCut";
        if (program.get<size_t>("cost_plan_sample") == 0) wrong = "--cost_plan_sample must be > 0";
        if (!costModel && program.get<size_t>("block") == 0) wrong = "--cost_plan needs --block";
    }
    for (const char* f : {"--team", "--group", "--block"})
        if (costModel && program.is_used(f)) wrong = std::string("--cost-model picks the layout itself: leave out ") + f;
    if (!wrong.empty()) {  // 新: 参数有错就停止
        std::cerr << wrong << std::endl;
        return 1;
    }
    if (stripeCompact) {
        variant = "dade-stripe-compact";  // 新: CSV 里用这个名字，和不带 compact 的分开
    }
    // 新: 打开的功能也写进名字，例如 dade-stripe-compact+cost-model+load-aware+route
    variant += std::string(costModel ? "+cost-model" : "") + (loadAware ? "+load-aware" : "") + (loadRoute ? "+route" : "");

    // ===== Step 3：启动 MPI，拿到自己的编号 =====
    int pro;  // MPI 实际支持的多线程级别
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &pro);  // 启动 MPI，并要求支持多个线程同时收发

    int rank, workerCount;  // rank：自己的编号（0 = master）；workerCount：worker 的数量
    // Get the rank (ID) of the current process
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);  // 查询自己的编号
    MPI_Comm_size(MPI_COMM_WORLD, &workerCount);  // 查询总进程数（包括 master）
    workerCount--;  // 减掉 master，剩下的才是 worker 数
    if (rank == 0) {  // 新: 测量：打印用的是哪个方法
        std::cout << "variant: " << variant << std::endl;
    }

    // ===== Step 4：读出参数，决定用哪种切法 =====
    bool disableOrderOptimize = program.get<bool>("disableOrderOpt");  // 是否关掉“错开顺序”
    bool pruning = !program.get<bool>("disablePruning");  // 是否剪枝（默认 true）
    bool minorCut = program.get<bool>("minorCut");  // 是否做段内细剪枝
    bool run_faiss = program.get<bool>("run_faiss");  // 是否只跑 faiss
    bool hardInBalance = program.get<bool>("HardInBalance");  // 是否故意制造不均衡
    size_t hardInBalanceTeam = program.get<size_t>("HardInBalanceTeam");  // 不均衡实验的 team 数
    float inBalanceRatio = program.get<float>("HardInBalanceRatio");  // team 内部的不均衡程度
    float inBalanceTeamRatio = program.get<float>("HardInBalanceTeamRatio");  // team 之间的不均衡程度
    float brute_force_search_ratio= program.get<float>("brute_force_search_ratio");  // 暴力搜索的比例
    
    // 检查：HardInBalance 和 HardInBalanceTeam 必须一起用，比例不能超过 1
    if ((hardInBalance && hardInBalanceTeam == 0) || (hardInBalanceTeam != 0 && !hardInBalance) ||
        inBalanceRatio > 1.0) {
        cerr << "hardInBalance and hardInBalanceTeam" << endl;
        exit(1);
    }
    bool blockSend = program.get<bool>("blockSend");  // 是否用阻塞式发送
    bool fullWarmUp = program.get<bool>("fullWarmUp");  // 是否用标准答案当预热阈值


    size_t groupCount = program.get<size_t>("group");  // groupCount：query 分成几个 group
    size_t teamCount = program.get<size_t>("team");  // teamCount：worker 分成几个 team
    size_t teamSize = workerCount / teamCount;  // teamSize：每个 team 有几个 worker，也就是维度切成几段
    size_t blockCount = program.get<size_t>("block");  // blockCount：每个 group 分成几个 block


    std::string mode = program.get<std::string>("--mode");  // 切法的名字
    Index::SearchMode searchMode = Index::SearchMode::DIVIDE_GROUP;  // searchMode：切法（枚举值），默认是混合切
    if (mode == "original") {  // 单机版：不用 worker
        searchMode = Index::SearchMode::ORIGINAL;
        if (workerCount > 0) {
            cerr << "worker should be 0" << endl;
            return 1;
        }
    } else if (mode == "block") {  // 只按维度切
        searchMode = Index::SearchMode::DIVIDE_DIM;
    } else if (mode == "base") {  // 只按向量切（论文里的 baseline）
        // groupCount = workerCount;
        searchMode = Index::SearchMode::DIVIDE_IVF;
    } else if (mode == "brute") {  // 暴力搜索：只有 master 在算，不需要 worker
        searchMode = Index::SearchMode::BRUTE_FORCE;
    } else {  // 混合切（默认）
        searchMode = Index::SearchMode::DIVIDE_GROUP;
        if (workerCount % teamCount != 0) {  // worker 必须能平均分到每个 team
            cerr << "worker should divide team count" << endl;
            return 1;
        }
        if (groupCount < teamCount) {  // group 数不能少于 team 数，否则有的 team 没事做
            cerr << "groupCount < teamCount" << endl;
            return 1;
        }
        if (workerCount < 1 && (loadAware || costPlan)) {  // 新: 这两个功能要有 worker
            cerr << "--load-aware and --cost-model need workers" << endl;
            return 1;
        }
        if (dadeStripe && teamSize < 2) {  // 新: 只有 1 个 worker 就没有 stripe
            cerr << "--dade-stripe needs at least 2 workers per team" << endl;
            return 1;
        }
    }

    // ===== Step 5：分工。rank 不是 0 就去当 worker，rank 0 继续当 master =====
    if (rank != 0) {
        if (!run_faiss) {
            if (costPlan) costplan::measureMachines(rank, workerCount);  // 新: 和 master 一起测机器的速度
            if (costModel) MPI_Bcast(&presumeNq, 1, MPI_INT, 0, MPI_COMM_WORLD);  // 新: 选好的布局可能要多留内存
            MPI_Barrier(MPI_COMM_WORLD);  // 等所有进程都到这里，再一起开始（对应 master 的 Step 14.1）
            workerMain(rank, pruning, searchMode, blockSend, minorCut, adsampling ? &adsCfg : nullptr,
                       dadeStripe ? &dadeCfg : nullptr);  // 新: 多传两个设置。worker 的全部工作都在这个函数里
        }
    } else {

        // ---------------- 从这里开始只有 master 执行 ----------------
        // ===== Step 6：读出 master 要用的参数，拼出各种文件路径 =====
        cout << YELLOW << format("Mode: {}", Index::to_string(searchMode)) << RESET << endl;  // 打印当前切法
        // cout << CRAN << "master main, node count: " << workerCount << RESET << endl;

        std::vector<size_t> nprobes = program.get<std::vector<size_t>>("nprobes");  // 要测试的 nprobe 列表
        std::vector<std::string> opt_levels_str = program.get<std::vector<std::string>>("opt_levels");  // 优化等级的名字列表
        std::vector<float> ratios = program.get<std::vector<float>>("ratios");  // 搜索比例列表

        size_t k = program.get<size_t>("k");  // top-k 里的 k

        std::vector<OptLevel> opt_levels;  // 优化等级（枚举值）列表
        for (const auto& opt_level_str : opt_levels_str) {
            opt_levels.push_back(str2OptLevel(opt_level_str));  // 名字转成枚举值
        }
        OptLevel added_opt_levels = OptLevel::OPT_NONE;  // 把所有优化等级合在一起，训练索引时用

        std::string benchmarks_path = program.get<std::string>("benchmarks_path");  // 数据集总目录
        std::string dataset = program.get<std::string>("dataset");  // 数据集名字
        std::string input_format = program.get<std::string>("input_format");  // 输入格式
        std::string output_format = program.get<std::string>("output_format");  // 输出格式
        std::string metric_str = program.get<std::string>("metric");  // 距离类型的名字
        MetricType metric;  // 距离类型（枚举值）
        size_t loop = program.get<size_t>("loop");  // 重复搜索的次数
        size_t nlist = program.get<size_t>("nlist");  // 簇的数量
        bool verbose = program.get<bool>("verbose");  // 是否打印更多信息
        bool early_stop = program.get<bool>("early_stop");  // 是否提前停止

        // std::cout << BLUE << "number of nodes : " << workerCount << RESET << std::endl;
        // 检查：early_stop 只能和 ratios = 1.0 一起用
        if (early_stop && (ratios[0] != 1 || ratios.size() != 1)) {
            throw std::invalid_argument("early_stop is only allowed when ratios is 1.0");
        }

        // 把距离类型的名字转成枚举值
        if (str_lower_equal(metric_str, "l2")) {
            metric = MetricType::METRIC_L2;
        } else if (str_lower_equal(metric_str, "ip")) {
            metric = MetricType::METRIC_IP;
        } else {
            throw std::runtime_error("Invalid metric type");
        }

        bool train_only = program.get<bool>("train_only");  // 是否只训练
        bool cache = program.get<bool>("cache");  // 是否用现成的索引
        bool noSaveIndex = program.get<bool>("no_save_index");  // 新: --no_save_index
        if (noSaveIndex && train_only) {
            std::cerr << "--no_save_index with --train_only would build an index and throw it away" << std::endl;
            return 1;
        }
        float sub_nprobe_ratio = program.get<float>("sub_nprobe_ratio");  // 子索引的搜索比例

        // std::string inBalanceString = inBalance ? "InBalance" : "";
        std::string inBalanceString = hardInBalance ? "Hard" : "";  // 做不均衡实验时，给结果名字加上 "Hard"
        std::string base_path = std::format("{}/{}/origin/{}_base.{}", benchmarks_path, dataset, dataset, input_format);  // 底库向量（base）文件的路径
        std::string query_path =  // query 文件的路径
            std::format("{}/{}/origin/{}_query.{}", benchmarks_path, dataset, dataset, input_format);
        std::string groundtruth_path =  // 标准答案文件的路径
            std::format("{}/{}/result/groundtruth_{}.{}", benchmarks_path, dataset, k, output_format);
        // std::format("{}/{}/result/groundtruth_{}{}.{}", benchmarks_path, dataset, k, inBalanceString, output_format);
        // 新: 测量：CSV 放在哪里，默认和 log.csv 在同一个 result 文件夹
        std::string measurementsDir = program.get<std::string>("measurements_dir");
        if (measurementsDir.empty()) {
            measurementsDir = std::format("{}/{}/result/measurements", benchmarks_path, dataset);
        }
        std::string log_path;  // 结果 CSV 的路径
        std::string log_path_simple;  // 简版结果 CSV 的路径（后面没有用到）
        std::string tmp_csv_path = program.get<std::string>("csv");  // 用户自己指定的 CSV 路径
        if (tmp_csv_path.length()) {
            log_path = tmp_csv_path;
        } else {
            if (!run_faiss) {
                log_path = std::format("{}/{}/result/log.csv", benchmarks_path, dataset);
                log_path_simple = std::format("{}/{}/result/log_simple.csv", benchmarks_path, dataset);
            } else {
                // log_path = std::format("{}/{}/result/log_faiss.csv", benchmarks_path, dataset);
                log_path = std::format("{}/{}/result/log_faiss{}.csv", benchmarks_path, dataset, inBalanceString);
            }
        }

        // if (run_faiss && train_only) {
        //     throw std::invalid_argument("run_faiss && train_only is not allowed, run_faiss will not train at all.");
        // }

        // initialize base set
        // ===== Step 7：读数据集大小，给没填的参数设默认值 =====
        size_t nb, d;  // nb：底库向量的数量；d：维度
        std::unique_ptr<float[]> base = nullptr;  // base：底库向量的数据，需要时才真正读进来
        std::tie(nb, d) = loadXvecsInfo(base_path);  // 只读文件头，得到 nb 和 d

        // only output dataset-info to csv file
        // 如果只想看数据集信息：写进 CSV 后直接退出
        if (program.get<bool>("dataset_info")) {
            auto [nq, _] = loadXvecsInfo(query_path);  // nq：query 的数量
            std::ofstream ofs;  // 输出文件
            ofs.open(tmp_csv_path.data());
            if (!ofs.is_open()) {
                std::cerr << "Failed to open file: " << tmp_csv_path << std::endl;
                return 0;
            }
            ofs << "nb, nq, d" << std::endl;
            ofs << std::format("{}, {}, {}", nb, nq, d) << std::endl;
            return 0;
        }

        // 没填 nlist：用向量数的平方根（例如 100 万个向量 → 1000 个簇）
        if (nlist == 0) {
            nlist = static_cast<size_t>(std::sqrt(nb));
        }
        size_t warmUpSearchList = program.get<size_t>("warmup_list");  // 预热时搜几个簇
        size_t warmUpSearchListSize = program.get<size_t>("warmup_list_size");  // 预热时每个簇取几个向量
        // 没填每个簇取几个：默认取 k 个
        if (warmUpSearchList > 0 && warmUpSearchListSize == 0) {
            cout << RED << "set warmupSearchListSize to k" << RESET << endl;
            warmUpSearchListSize = k;
        }
        // size_t warmUpSearchListSize;
        // if(!program.present("--warmup_list_size")) {
        //     warmUpSearchListSize = k;
        // } else {
        //     warmUpSearchListSize = program.get<size_t>("--warmup_list_size");
        // }
        // size_t warmUpSearchNb;
        // if(program.present("--warmup")) {
        //     warmUpSearchNb = program.get<size_t>("warmup");
        // } else {
        //     size_t bigger = max(k, nlist);
        //     if(bigger % nlist == 0) {
        //         warmUpSearchNb = bigger;
        //     } else {
        //         warmUpSearchNb = (bigger / nlist + 1) * nlist;
        //     }
        // }
        // nprobe 填 0 表示搜全部簇
        if (nprobes.back() == 0) {
            nprobes.back() = nlist;
        }

        size_t sub_nlist = std::sqrt(nb / nlist);  // 子索引的簇数（Tribase 留下的）
        size_t sub_nprobe = std::max(static_cast<size_t>(sub_nlist * sub_nprobe_ratio), 1ul);  // 子索引要搜几个簇（Tribase 留下的）
        if (verbose) {
            std::cout << std::format("sub_nlist: {} sub_nprobe: {}", sub_nlist, sub_nprobe) << std::endl;
        }

        // 把所有优化等级合并成一个（按位或）
        for (const OptLevel& opt_level : opt_levels) {
            added_opt_levels = static_cast<OptLevel>(static_cast<int>(added_opt_levels) | static_cast<int>(opt_level));
        }
        if (verbose) {
            std::cout << std::format("Added optimization levels: {}", static_cast<int>(added_opt_levels)) << std::endl;
        }

        // ===== Step 8：决定索引文件的路径 =====
        // get_index_path：找一个能用的 Harmony 索引文件。
        // 索引文件名里有优化等级 i；只要 i 包含我们需要的全部优化（target），这个文件就能用。
        auto get_index_path = [&]() {
            int target = static_cast<int>(added_opt_levels);  // target：我们需要的优化等级
            for (int i = 0; i < 8; i++) {
                // target is a subset of i
                if ((target & i) == target) {
                    std::string index_path = std::format("{}/{}/index/index_nlist_{}_opt_{}_subNprobeRatio_{}.index",  // 要检查的索引文件
                                                         benchmarks_path, dataset, nlist, i, sub_nprobe_ratio);
                    if (std::filesystem::exists(index_path)) {
                        return index_path;
                    }
                }
            }
            return std::format("{}/{}/index/index_nlist_{}_opt_{}_subNprobeRatio_{}.index", benchmarks_path, dataset,  // 一个都没找到：返回“新文件应该叫什么”
                               nlist, target, sub_nprobe_ratio);
        };

        // get_faiss_index_path：faiss 索引文件的路径
        auto get_faiss_index_path = [&]() {
            return std::format("{}/{}/index/faiss_index_nlist_{}.index", benchmarks_path, dataset, nlist);
        };

        std::string index_path = get_index_path();  // Harmony 索引的路径
        std::string faiss_index_path = get_faiss_index_path();  // faiss 索引的路径
        prepareDirectory(faiss_index_path);  // 目录不存在就先建好

        // ===== Step 9：读 query，检查能不能平均切开 =====
        // init query set
        auto [query, nq, _] = loadXvecs(query_path);  // query：query 的数据；nq：query 的数量

        cout << YELLOW << std::format("[dim:{}, nb:{}, nq:{}, k:{}, worker:{}]", d, nb, nq, k, workerCount) << RESET
             << endl;

        // 维度要能被 teamSize 整除，query 要能被 group × block 整除
        if (blockCount > 0) {
            if (d % teamSize != 0) {
                cerr << RED << "Error: d % worker must be 0" << RESET << endl;
                return 1;
            }
            if (nq % (groupCount * blockCount) != 0) {
                cerr << RED << "Error: nq % block must be 0" << RESET << endl;
                return 1;
            }
            // if(divideIVF) {
            //     cerr << RED << "divideIVF and block cannot be provided together" << RESET <<endl;
            //     return 1;
            // }
        }

        // 跑 faiss 时不应该有 worker
        if (workerCount > 0 && (run_faiss)) {
            cerr << RED << "Error: worker should be 0 under faiss" << RESET << endl;
            return 1;
        }

        // ===== Step 10：准备标准答案（每个 query 真正的 k 个最近邻）=====
        // init groundtruth
        std::unique_ptr<idx_t[]> ground_truth_I = std::make_unique<idx_t[]>(k * nq);  // 标准答案的向量编号，nq 行 k 列
        std::unique_ptr<float[]> ground_truth_D = std::make_unique<float[]>(k * nq);  // 标准答案的距离，nq 行 k 列

        // 读以前记录的 faiss 时间，用来算“比 faiss 快多少”
        // init faiss_time file
        std::string faiss_time_path =
            std::format("{}/{}/result/faiss_result_nlist_{}.txt", benchmarks_path, dataset, nlist);
        // std::format("{}/{}/result/faiss_result_nlist_{}{}.txt", benchmarks_path, dataset, nlist, inBalanceString);
        std::vector<double> faiss_time(nprobes.size(), 0.0);  // 每个 nprobe 对应的 faiss 时间
        std::ifstream faiss_time_input(faiss_time_path);  // 打开 faiss 时间的文件
        if (faiss_time_input.is_open()) {
            size_t nprobe;  // 文件里这一行的 nprobe
            double time;  // 文件里这一行的时间
            float recall, r2;  // 文件里这一行的召回率和 r2（只读出来，不用）
            while (faiss_time_input >> nprobe >> time >> recall >> r2) {
                auto it = std::find(nprobes.begin(), nprobes.end(), nprobe);  // 在我们要测的 nprobe 里找有没有这个值
                if (it != nprobes.end()) {
                    faiss_time[std::distance(nprobes.begin(), it)] = time;  // 找到了就记下时间
                }
            }
        } else {
            if (verbose) {
                std::cout << std::format("Faiss time file {} does not exist", faiss_time_path) << std::endl;
            }
        }

        faiss::IndexFlatL2 quantizer(d);  // quantizer：faiss 用来找最近簇中心的小索引
        std::unique_ptr<faiss::IndexIVFFlat> index_faiss = std::make_unique<faiss::IndexIVFFlat>(&quantizer, d, nlist);  // index_faiss：faiss 的 IVF 索引

        // train_load_faiss：准备 faiss 索引。文件已存在就加载；不存在就训练、加入向量、再保存。
        // train faiss and add base set to index_faiss
        // write to index file
        auto train_load_faiss = [&]() {
            if (!std::filesystem::exists(faiss_index_path)) {
                // if (true) {
                Stopwatch warch_faiss;  // 计时器
                if (verbose) {
                    std::cout << std::format("Training Faiss index") << std::endl;
                }
                if (base == nullptr) {
                    std::tie(base, nb, d) = loadXvecs(base_path);  // 这时才真正读入底库向量
                }
                warch_faiss.reset();
                index_faiss->train(nb, base.get());  // 训练：把向量聚成 nlist 个簇
                if (verbose) {
                    double faiss_train_elapsed = warch_faiss.elapsedSeconds(true);  // faiss 训练用的时间
                    std::cout << std::format("train: {:.2f}s", faiss_train_elapsed) << std::endl;
                    std::cout << std::format("Adding vectors to Faiss index") << std::endl;
                }
                index_faiss->add(nb, base.get());  // 把所有向量放进各自的簇
                if (verbose) {
                    double faiss_add_elapsed = warch_faiss.elapsedSeconds(true);  // faiss 加入向量用的时间
                    std::cout << std::format("add: {:.2f}s", faiss_add_elapsed) << std::endl;
                }
                if (!noSaveIndex) {  // 新: --no_save_index 时不存
                    faiss::write_index(index_faiss.get(), faiss_index_path.c_str());  // 保存到文件
                } else {
                    std::cout << "Faiss index not saved (--no_save_index)" << std::endl;
                }
            } else {
                if (verbose) {
                    std::cout << std::format("Load faiss index from {}", faiss_index_path) << std::endl;
                }
                index_faiss.reset(dynamic_cast<faiss::IndexIVFFlat*>(faiss::read_index(faiss_index_path.c_str())));  // 直接加载
            }
        };

        // 10.1 标准答案文件不存在：用 faiss 搜全部簇，算一份并保存
        // init groundtruth
        if (!std::filesystem::exists(groundtruth_path)) {
            double faiss_groundtruth_time = 0.0;  // 算标准答案用的时间
            if (verbose) {
                std::cout << std::format("Groundtruth file {} does not exist", groundtruth_path) << std::endl;
            }

            train_load_faiss();

            if (verbose) {
                std::cout << std::format("Searching Faiss index") << std::endl;
            }
            index_faiss->nprobe = nlist;  // 搜全部簇，所以结果就是精确答案
            Stopwatch stopwatch;  // 计时器
            // init ground_truth
            index_faiss->search(nq, query.get(), k, ground_truth_D.get(), ground_truth_I.get());
            faiss_groundtruth_time = stopwatch.elapsedSeconds();
            writeResultsToFile(ground_truth_I.get(), ground_truth_D.get(), nq, k, groundtruth_path);
            if (verbose) {
                std::cout << std::format("Groundtruth file {} created using {} s", groundtruth_path,
                                         faiss_groundtruth_time)
                          << std::endl;
            }
            if (nprobes.back() == nlist) {
                faiss_time.back() = faiss_groundtruth_time;
            }
        // 10.2 标准答案文件已存在：直接加载
        } else {
            if (verbose) {
                std::cout << std::format("Loading groundtruth file {}", groundtruth_path) << std::endl;
            }
            loadResults(groundtruth_path, ground_truth_I.get(), ground_truth_D.get(), nq, k);
            if (verbose) {
                std::cout << std::format("Groundtruth file loaded") << std::endl;
            }
        }

        // ===== Step 11：（可选）只跑 faiss，把时间和召回率写进文件，然后退出 =====
        // run_faiss train log_faiss.csv
        if (run_faiss) {
            if (verbose) {
                std::cout << std::format("Running Faiss") << std::endl;
            }
            if (!index_faiss->is_trained) {
                train_load_faiss();
            }
            std::ofstream faiss_time_output(faiss_time_path);  // 记录 faiss 时间的文件
            if (!faiss_time_output.is_open()) {
                std::cerr << std::format("Fail to open {}\n", faiss_time_path);
            } else {
                if (verbose) {
                    std::cout << std::format("Output faiss time to {}\n", faiss_time_path);
                }
            }
            std::unique_ptr<float[]> tmp_faiss_dis = std::make_unique<float[]>(k * nq);  // faiss 搜到的距离
            std::unique_ptr<idx_t[]> tmp_faiss_labels = std::make_unique<idx_t[]>(k * nq);  // faiss 搜到的编号
            CsvWriter faiss_time_output_writer(log_path, {"dataset", "nlist", "nprobe", "time", "recall", "r2"}, true,  // 写 CSV 的工具
                                               false);
            for (size_t i = 0; i < nprobes.size(); i++) {
                index_faiss->nprobe = nprobes[i];
                if (loop > 1) {  // 要重复测时，先跑一次热身，不计时
                    index_faiss->search(nq, query.get(), k, tmp_faiss_dis.get(), tmp_faiss_labels.get());
                }
                Stopwatch stopwatch;  // 计时器
                for (size_t j = 0; j < loop; j++) {
                    index_faiss->search(nq, query.get(), k, tmp_faiss_dis.get(), tmp_faiss_labels.get());
                }
                // 新: 测量：作者下面的 faiss_time 把算 recall 和 r2 的时间也算进去了，这里在搜索完马上读时间
                double faiss_search_time = stopwatch.elapsedSeconds() / loop;
                float recall = calculate_recall(tmp_faiss_labels.get(), tmp_faiss_dis.get(), ground_truth_I.get(),  // 召回率：找对了多少
                                                ground_truth_D.get(), nq, k, metric);
                float r2 = calculate_r2(tmp_faiss_labels.get(), tmp_faiss_dis.get(), ground_truth_I.get(),  // r2：距离总和比标准答案大多少
                                        ground_truth_D.get(), nq, k, metric);
                faiss_time[i] = stopwatch.elapsedSeconds() / loop;  // 平均每次的时间
                std::cout << std::format("Faiss nprobe: {} time: {} recall: {} r2: {}", nprobes[i], faiss_time[i],
                                         recall, r2)
                          << std::endl;
                // 新: 测量：只算搜索时间的 Faiss QPS
                std::cout << std::format("HFAISS nprobe={} qps={:.3f} time_s={:.6f} recall={:.6f}", nprobes[i],
                                         nq / faiss_search_time, faiss_search_time, recall)
                          << std::endl;
                faiss_time_output << std::format("{} {} {} {}", nprobes[i], faiss_time[i], recall, r2) << std::endl;
                faiss_time_output.flush();
                faiss_time_output_writer << dataset << nlist << nprobes[i] << faiss_time[i] << recall << r2
                                         << std::endl;
            }
            MPI_Finalize();
            return 0;
        }

        // ===== Step 12：准备 Harmony 自己的索引 =====
        Index index;  // index：Harmony 的索引，master 手里有完整的数据
        // 12.1 有索引文件，而且用户加了 --cache：直接加载
        if (std::filesystem::exists(index_path) && cache) {
            if (verbose) {
                std::cout << std::format("Loading index from {}", index_path) << std::endl;
            }
            index.load_index(index_path);
            if (verbose) {
                std::cout << std::format("Index loaded") << std::endl;
            }
        // 12.2 否则重新训练
        } else {
            // Index train, save index file
            std::tie(base, nb, d) = loadXvecs(base_path);
            nlist = static_cast<size_t>(std::sqrt(nb));  // 注意：重新训练时簇数固定用平方根，会盖掉 --nlist 填的值
            index = Index(d, nlist, 0, metric, added_opt_levels, OPT_ALL, sub_nlist, sub_nprobe, verbose);
            index.train(nb, base.get());  // 训练：k-means 聚类，得到簇中心
            // if (block_version) {
            //     index.add_simple(nb, base.get());
            // } else
            index.add(nb, base.get());  // 把每个向量放进离它最近的簇

            if (verbose) {
                std::cout << std::format("Index trained") << std::endl;
            }
            if (!noSaveIndex) {  // 新: --no_save_index 时不存
                index.save_index(index_path);  // 保存索引
                if (verbose) {
                    std::cout << std::format("Index saved to {}", index_path) << std::endl;
                }
            } else {
                std::cout << "Index not saved (--no_save_index)" << std::endl;
            }
        }

        if (train_only) {
            return 0;
        }

        // ---- 新: load-aware：估计每个簇的工作量（load_aware.h 的 Step 1） ----
        // 在旋转之前做。旋转不改变距离，所以最近的簇还是那些
        loadaware::Balancer balancer;
        if (loadAware) {
            balancer.quota = program.get<double>("load_quota");
            for (size_t l = 0; l < nlist; l++) balancer.size.push_back((double)index.lists[l].get_list_size());
            const std::string file = program.get<std::string>("load_history");
            size_t n = std::min((size_t)1000, nb), dims = d;
            std::unique_ptr<float[]> past;  // 过去的 query
            if (!file.empty()) {
                std::tie(past, n, dims) = loadXvecs(file);
                if (dims != d) {
                    cerr << "--load_history: " << dims << " dims instead of " << d << endl;
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            } else {  // 没有文件：随机抽 n 个底库向量
                past = std::make_unique<float[]>(n * d);
                std::vector<size_t> all(nb), chosen;  // chosen 是从小到大的
                std::iota(all.begin(), all.end(), 0);
                std::mt19937 gen(7);
                std::sample(all.begin(), all.end(), std::back_inserter(chosen), n, gen);
                size_t l = 0, first = 0;  // 现在看到第 l 个簇，它的第一个向量在全部向量里排第 first
                for (size_t i = 0; i < n; i++) {
                    while (chosen[i] >= first + index.lists[l].get_list_size()) first += index.lists[l++].get_list_size();
                    std::copy_n(index.lists[l].get_candidate_codes(chosen[i] - first), d, past.get() + i * d);
                }
            }
            // --HardInBalance 直接随机决定搜哪些簇，所以"过去的 query"也要这样决定，只是种子不同
            Index::Param pastParam;
            pastParam.hardInBalance = hardInBalance && !file.empty();
            pastParam.hardInBalanceTeam = hardInBalanceTeam;
            pastParam.hardInBalanceRatio = inBalanceRatio;
            pastParam.hardInBalanceTeamRatio = inBalanceTeamRatio;
            pastParam.hardInBalanceSeed = 43;
            index.nprobe = nprobes[0];
            balancer.start(index.countProbes(n, past.get(), &pastParam, workerCount));
            index.loadRoute = loadRoute;
            cout << format("load_aware: work per list from {} {}, nprobe {}", n,
                           file.empty() ? "random base vectors" : "past queries", nprobes[0])
                 << endl;
        }

        // ---- 新: ADSampling 和 DADE stripe：搜索前，把底库向量、簇中心、query 都旋转一次 ----
        // 在索引存盘之后做，所以硬盘上的索引不变，其他方法还能用。
        // 旋转底库是一次性的准备，不算进搜索时间；旋转 query 算进每次搜索（两篇论文的代码都这样算）
        double queryRotateSec = 0;    // 旋转全部 query 用了几秒
        dadeplug::Tables dadeTables;  // DADE 的特征值和误差表，第一次搜索前发给 worker
        bool dadeSent = false;
        if (adsampling || dadeStripe) {
            std::vector<float> P;  // 旋转矩阵
            if (adsampling) {
                P = ads::randomOrthogonal(d, adsCfg.seed);
            } else {
                if (!costModel && d % teamSize != 0) {  // 误差表是按全部 d 维算的，不能像 Harmony 那样丢掉最后几维
                    std::cerr << "--dade-stripe: d=" << d << " must be divisible by the team size " << teamSize
                              << std::endl;
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                try {
                    P = dadeplug::loadFiles(dadeCfg, d, dadeTables);
                } catch (const std::exception& e) {
                    std::cerr << "--dade-stripe: error: " << e.what() << std::endl;
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
            Stopwatch rotateWatch;
            index.rotate(P);
            double baseRotateSec = rotateWatch.elapsedSeconds();
            rotateWatch.reset();
            ads::rotateRows(query.get(), nq, d, P);
            queryRotateSec = rotateWatch.elapsedSeconds();
            cout << std::format("{}: rotated base in {:.3f}s, {} queries in {:.6f}s (added to every search)", variant,
                                baseRotateSec, nq, queryRotateSec)
                 << endl;
        }

        // ---- 新: cost model：估算每种布局的时间（cost_plan.h）。返回最快的布局 ----
        costplan::Machines machines;
        if (costPlan) machines = costplan::measureMachines(rank, workerCount);  // worker 这时也在测
        auto estimateLayouts = [&]() -> costplan::Layout {
            costplan::Request req;
            req.nq = nq;
            req.k = k;
            req.queries = query.get();
            req.workerCount = workerCount;
            req.choose = costModel;
            if (!costModel) {  // --cost_plan：这次搜索用的布局，打印时标出来
                req.teamCount = teamCount;
                req.groupCount = groupCount;
                req.blockCount = blockCount;
            }
            req.warmUpSearchList = warmUpSearchList;
            req.warmUpSearchListSize = warmUpSearchListSize;
            req.sample = program.get<size_t>("cost_plan_sample");
            req.seed = program.get<unsigned>("cost_plan_seed");
            req.alpha = program.get<double>("cost_plan_alpha");
            req.stripe = dadeStripe;
            req.compact = stripeCompact;
            req.blockSend = blockSend;
            req.machines = machines;
            if (loadAware) req.partition = [&](size_t teams) { return balancer.plan(teams); };
            req.route = loadRoute;
            // 每个 team 有 B 个 worker 时的判断点，和 workerMain 里算的一样
            if (adsampling) {
                req.tests = [&](size_t B) {
                    std::vector<std::vector<ads::Test>> tests;
                    for (size_t s = 0; s < B; s++)
                        tests.push_back(ads::buildTests(s * (d / B), d / B, d, adsCfg.deltaD, [&](int D, int i) {
                            return ads::ratio(D, i, adsCfg.epsilon0);
                        }));
                    return tests;
                };
            } else if (dadeStripe) {
                req.tests = [&](size_t B) {
                    std::vector<int> positions(B);
                    std::iota(positions.begin(), positions.end(), 0);
                    return dadeplug::stripeTests(dadeTables, positions, d / B, dadeCfg.deltaD);
                };
            }
            Index::Param param;
            param.hardInBalance = hardInBalance;
            param.hardInBalanceTeam = hardInBalanceTeam;
            param.hardInBalanceRatio = inBalanceRatio;
            param.hardInBalanceTeamRatio = inBalanceTeamRatio;
            return index.costPlan(req, &param);
        };

        // ===== Step 13：定义 doSearch，完成一次完整的搜索并返回统计结果 =====
        //   nprobe           每个 query 搜几个簇
        //   opt_level        优化等级
        //   ratio            搜索比例
        //   early_stop_flag  是否提前停止（这里是副本）
        //   f_time           faiss 的时间，用来对比
        //   distances/labels 输出：每个 query 的 k 个距离和编号
        //   param            这次搜索的设置
        auto doSearch = [&](auto nprobe, auto opt_level, auto ratio, auto early_stop_flag, auto f_time,
                            float* distances, idx_t* labels, Index::Param* param) -> Stats {
            auto path = std::format("{}/{}/index/index_nlist_{}_{}.index", benchmarks_path, dataset, nlist,  // 分发数据时顺便写的文件的路径
                                    index.to_string(param->mode));
            // if(!std::filesystem::exists(path)) {
            //     index.save_index(path, param->mode);
            // }
            Stopwatch stopwatch;  // 计时器
            Stats stats;  // 统计结果
            double search_time;  // 搜索时间（秒）
            // 暴力搜索：每个 query 和每个向量都算一次距离，不用索引
            if (param->mode == Index::SearchMode::BRUTE_FORCE) {
                cout << "start brute force" << endl;
                std::tie(base, nb, d) = loadXvecs(base_path);

                stopwatch.reset();
                init_result(metric, nq * k, distances, labels);  // 把结果清空成“无穷远”
#pragma omp parallel for
                for (int q = 0; q < nq; ++q) {
                    float* simi = distances + q * k;    // 当前 query 的 k 个距离（一个堆，[0] 是最大的）
                    idx_t* idxi = labels + q * k;       // 当前 query 的 k 个编号
                    //For each query, calculate distance to all base vectors
                    float* candidate = base.get();  // 当前要比较的底库向量
                    for (int i = 0; i < nb * brute_force_search_ratio; ++i) {
                        float* queries = query.get() + q * d;  // 当前 query 的数据
                        float dis = calculatedEuclideanDistance(queries, candidate, d);  // 完整距离
                        if (dis < simi[0]) {  // 比堆里最差的好，就换进去
                            heap_replace_top<METRIC_L2>(k, simi, idxi, dis, i);
                        }
                        candidate += d;  // 换到下一个向量
                    }
                    sort_result(metric, k, simi, idxi);  // 按距离从小到大排好
                }
                search_time = stopwatch.elapsedSeconds();

            // 正常搜索（单机版或分布式）
            } else {
                // 13.1 把数据发给所有 worker（不计入搜索时间），见 Index::preSearch
                index.preSearch(nb, workerCount, blockCount, warmUpSearchList, warmUpSearchListSize, param, path);
                if (loop > 1) {  // 要重复测时，先跑一次热身
                    index.search(nq, query.get(), k, distances, labels, ratio);
                }
                stopwatch.reset();  // 从这里开始计时
                for (size_t j = 0; j < loop; j++) {
                    // 13.2 搜索：发 query、等 worker 算、收结果，见 Index::search
                    stats = index.search(nq, query.get(), k, distances, labels, ratio);
                }
                search_time = stopwatch.elapsedSeconds() / loop;  // 平均每次的时间
                // 13.3 收尾：收集各 worker 的剪枝率（只有“只按维度切”才有）
                // 新: 混合切时，收每个 worker 的测量数字
                index.postSearch();
                search_time += queryRotateSec;  // 新: ADSampling 和 DADE 旋转 query 的时间；其他方法是 0
            }

            // 13.4 算召回率，并把所有信息填进 stats
            float recall =
                calculate_recall(labels, distances, ground_truth_I.get(), ground_truth_D.get(), nq, k, metric);
            // float recall_loose =
            //     calculate_recall_loose(labels, distances, ground_truth_I.get(), ground_truth_D.get(), nq, k, metric);
            float r2 = calculate_r2(labels, distances, ground_truth_I.get(), ground_truth_D.get(), nq, k, metric);  // r2：距离总和比标准答案大多少，越接近 0 越好
            stats.simi_ratio = ratio;
            stats.nlist = nlist;
            stats.nprobe = nprobe;
            stats.query_time = search_time;
            // 新: 测量：打印汇总（HSTATS、HPRUNE），并写进 CSV
            printRunStats(index.lastWorkerStats, nq, search_time, recall);
            writeMeasurements(index.lastWorkerStats, index.stalenessSum, index.stalenessMax, index.stalenessCount,
                              index.noBoundCount, variant, teamCount, teamSize, groupCount, blockCount, nprobe, k, nq,
                              d, search_time, recall, measurementsDir);
            if (loadAware) printLoad(index.lastWorkerStats, teamCount, teamSize);
            if (program.get<bool>("result_diag")) {
                printf("HRESULT ids_hash=%016llx\n", hashLabels(labels, nq, k));
                printWorkerStats(index.lastWorkerStats);
            }
            if (std::string dump = program.get<std::string>("result_dump"); !dump.empty()) {
                std::ofstream out(dump, std::ios::binary);
                out.write(reinterpret_cast<const char*>(labels), nq * k * sizeof(idx_t));
            }
            index.lastWorkerStats.clear();
            stats.faiss_query_time = f_time;
            stats.opt_level = opt_level;
            stats.recall = recall;
            // stats.recall_loose = recall_loose;
            stats.r2 = r2;
            stats.block = blockCount;
            stats.worker = workerCount;
            stats.disableOrderOptimize = disableOrderOptimize;
            // stats.divideIVF = divideIVF;
            stats.pruning = pruning;
            // stats.nodeList = node_list;
            stats.nb = nb;
            stats.nq = nq;
            stats.d = d;
            stats.mode = Index::to_string(param->mode);
            stats.group = groupCount;
            stats.team = teamCount;
            stats.blockSend = blockSend;
            stats.inBalanceRatio = param->hardInBalanceRatio;
            stats.inBalanceRatioTeam = param->hardInBalanceTeamRatio;
            stats.k = k;
            stats.brute_ratio = brute_force_search_ratio;

            if (recall == 1) {
                early_stop_flag = true;  // 注意：改的是副本，外面 Step 14 的 early_stop_flag 不会变
            }
            return stats;
        };
        // ===== Step 14：对每个 nprobe 跑一次 doSearch，打印并保存结果 =====
        // 注意：worker 只搜索一次就结束，所以分布式模式下每次运行只能填一个 nprobe，--loop 也只能是 1。
        // search with different nprobe ,Opt level ,ratio
        for (size_t i = 0; i < nprobes.size(); i++) {
            size_t nprobe = nprobes[i];  // 这一次的 nprobe
            double f_time = faiss_time[i];  // 对应的 faiss 时间
            index.nprobe = nprobe;
            bool early_stop_flag = false;  // 是否提前停止；因为 doSearch 只改副本，它一直是 false
            for (const OptLevel& opt_level : opt_levels) {
                index.opt_level = opt_level;
                for (float ratio : ratios) {
                    std::unique_ptr<float[]> distancesB = std::make_unique<float[]>(nq * k);  // 搜索结果的距离
                    std::unique_ptr<idx_t[]> labelsB = std::make_unique<idx_t[]>(nq * k);  // 搜索结果的编号
                    std::unique_ptr<float[]> distances = std::make_unique<float[]>(nq * k);  // 单机版对比用的距离（对比代码已注释掉）
                    std::unique_ptr<idx_t[]> labels = std::make_unique<idx_t[]>(nq * k);  // 单机版对比用的编号（对比代码已注释掉）

                    // Index::Param oriParam;
                    // oriParam.mode = Index::SearchMode::ORIGINAL;
                    // Stats oriStat = doSearch(nprobe, opt_level, ratio, early_stop_flag, f_time, distances.get(),
                    // labels.get(), &oriParam);

                    // std::cout << YELLOW;
                    // oriStat.print();
                    // std::cout << RESET;

                    // ---- 新: cost model：在 barrier 之前决定布局，因为 worker 过了 barrier 就开始收数据 ----
                    if (costPlan) {
                        const costplan::Layout best = estimateLayouts();
                        if (costModel) {
                            if (best.teamCount == 0) {
                                cerr << "--cost-model: no layout fits the dims and the queries" << endl;
                                MPI_Abort(MPI_COMM_WORLD, 1);
                            }
                            teamCount = best.teamCount;
                            teamSize = workerCount / teamCount;
                            groupCount = best.groupCount;
                            blockCount = best.blockCount;
                            cout << format("cost_model: this run uses --team {} --group {} --block {}", teamCount,
                                           groupCount, blockCount);
                            if (best.presumeNq > (size_t)presumeNq) {
                                cout << format(", buffers for {} queries instead of {}", best.presumeNq, presumeNq);
                                presumeNq = (int)best.presumeNq;
                            }
                            cout << endl;
                            MPI_Bcast(&presumeNq, 1, MPI_INT, 0, MPI_COMM_WORLD);
                        }
                    }

                    // ---- 新: load-aware：按选好的 team 数分簇（load_aware.h 的 Step 2） ----
                    if (loadAware) {
                        index.listTeam = balancer.plan(teamCount);
                        const auto load = loadaware::perTeam(index.listTeam, balancer.load, teamCount);
                        const auto stored = loadaware::perTeam(index.listTeam, balancer.size, teamCount);
                        // 分完以后每个 team 的工作量差多少，存的向量差多少（最多的 ÷ 平均）
                        cout << format("HLOADPLAN teams={} imbalance={:.4f} peak={:.4f} storage_peak={:.4f} quota={:.2f}",
                                       teamCount, loadaware::imbalance(load), loadaware::peak(load),
                                       loadaware::peak(stored), balancer.quota)
                             << endl;
                    }

                    // 14.1 等所有 worker 都准备好（对应 Step 5 里 worker 的 Barrier）
                    MPI_Barrier(MPI_COMM_WORLD);
                    if (dadeStripe && !dadeSent) {  // 新: worker 过了这个 barrier 就在等这两张表
                        dadeplug::bcastTables(dadeTables);
                        dadeSent = true;
                    }

                    // 14.2 把所有设置填进 param
                    Index::Param param;  // param：这次搜索的设置
                    param.orderOptimize = !disableOrderOptimize;
                    param.mode = searchMode;
                    param.pruning = pruning;
                    param.fullWarmUp = fullWarmUp;
                    param.groupCount = groupCount;
                    param.teamCount = teamCount;
                    param.teamSize = teamSize;
                    param.hardInBalance = hardInBalance;
                    param.hardInBalanceTeam = hardInBalanceTeam;
                    param.hardInBalanceRatio = inBalanceRatio;
                    param.hardInBalanceTeamRatio = inBalanceTeamRatio;
                    auto heapTops = std::make_unique<float[]>(nq);  // 每个 query 的阈值（只有 fullWarmUp 才用）
                    // fullWarmUp：直接用标准答案里第 k 近的距离当阈值（最理想的阈值）
                    if (param.fullWarmUp) {
                        cout << YELLOW << "Full Warm Up!" << RESET << endl;
                        param.heapTops = heapTops.get();
                        for (int q = 0; q < nq; q++) {
                            param.heapTops[q] = ground_truth_D[q * k + k - 1];
                            // printVector(ground_truth_D.get() + q * k, k, MAG);
                        }
                        // printVector(param.heapTops, nq, BLUE);
                    }

                    // if (param.mode != Index::SearchMode::ORIGINAL) {
                    // 14.3 真正开始搜索
                    Stats stat = doSearch(nprobe, opt_level, ratio, early_stop_flag, f_time, distancesB.get(),
                                          labelsB.get(), &param);
                    // stat.blockVersionSpeedUpWithOriginal = 100.0 * oriStat.query_time / stat.query_time;
                    // cout << MAG << format("Speed up ratio compared to original version : {:.2f}",
                    // stat.blockVersionSpeedUpWithOriginal) << RESET << endl;

                    // 14.4 统计每个簇被搜了几次，算标准差，看 query 分布得均不均匀
                    if(param.mode != Index::SearchMode::BRUTE_FORCE && param.mode != Index::SearchMode::ORIGINAL) {
                        auto ivfCalculatedCount = vector<int>(nlist, 0);  // 每个簇被搜的次数
                        for (int i = 0; i < nprobe * nq; i++) {
                            ivfCalculatedCount[index.listidqueries[i]]++;
                        }
                        double average = (double)nprobe * nq / nlist;  // 平均每个簇被搜的次数
                        double variance = 0;  // 先存方差，开方后变成标准差
                        for (int i = 0; i < nlist; i++) {
                            variance += (ivfCalculatedCount[i] - average) * (ivfCalculatedCount[i] - average);
                        }
                        variance /= nlist;
                        variance = sqrt(variance);
                        stat.variance = variance;
                        // printVector(ivfCalculatedCount, BLUE, format("variance {} average{}",variance, average));

                        // cout << MAG << format("Speed up ratio compared to faiss : {:.2f}",
                        // stat.blockVersionSpeedUpWithOriginal) << RESET << endl; stat.original_time = oriStat.query_time;
                        stat.original_time = stat.faiss_query_time;  // 对比用的时间就是 faiss 的时间
                        stat.trainTime = index.trainTime;  // 训练时间
                        stat.addTime = index.addTime;  // 加入向量的时间
                        stat.preSearchTime = index.preSearchTime;  // 分发数据的时间
                    }
                    // 14.5 打印结果，并追加到 CSV
                    stat.print();
                    // stat.myToCsv(log_path, true, dataset);
                    stat.myToCsv(log_path, true, dataset + inBalanceString);
                    // }
                    // for(int i = 0; i < nq; i++) {
                    // if(diffVector(labels.get() + i * k, labelsB.get() + i * k, k)) {
                    // // if(true) {
                    //     std::cout << "Q" << i << " " << std::endl;
                    //     printVector(distances.get() + i * k, k, BLUE);
                    //     printVector(distancesB.get() + i * k, k, BLUE);
                    //     printVector(labels.get() + i * k, k, GREEN);
                    //     printVector(labelsB.get() + i * k, k, GREEN);
                    // }
                    // }
                    // std::cout << RESET;
                    // }
                }
            }
            if (early_stop_flag) {
                break;
            }
        }
    }

    // ===== Step 15：关闭 MPI，程序结束（master 和 worker 都会执行）=====
    MPI_Finalize();
    cout << CRAN << "return worker:" << rank << RESET << endl;
    return 0;
}