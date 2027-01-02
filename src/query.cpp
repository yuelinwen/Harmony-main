#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#include <mpi.h>

#include <argparse/argparse.hpp>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "adsampling.h"
#include "cost_plan.h"
#include "dade_plug.h"  // 只能在这个 .cpp 里包含，原因见文件开头
#include "load_aware.h"
#include "measure.h"
#include "tribase.h"
#include "utils.h"

using namespace harmony;

using namespace std;
bool str_lower_equal(const std::string& a, const std::string& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](char a, char b) { return std::tolower(a) == std::tolower(b); });
}

// adsCfg：用 --adsampling 时是它的设置，否则是 nullptr。dadeCfg：用 --dade-stripe 时是它的设置，否则是 nullptr
int workerMain(int rank, bool cut, Index::SearchMode mode, bool blockSend, bool minorCut, const ads::Config* adsCfg,
               const dadeplug::Config* dadeCfg) {
    if (mode == Index::SearchMode::DIVIDE_IVF) {
        BaseWorker worker;
        worker.init(rank);
        worker.search(cut);
    } else if (mode == Index::SearchMode::DIVIDE_DIM) {
        Worker node;
        node.init(rank, blockSend);
        // node.uniWatch.print("workerMain", false);
        node.search(cut);
        node.postSearch();
    } else {
        dadeplug::Tables dadeTables;
        if (dadeCfg != nullptr) {
            dadeplug::bcastTables(dadeTables);  // 收 master 发来的特征值和误差表
        }
        GroupWorker worker;
        worker.init(rank, blockSend);
        worker.fillChainPos();  // 测量：记下自己在每个 block 里排第几
        // ADSampling 和 DADE：先算好每个 block 要在哪几维判断、r 乘多少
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
        worker.receiveQuery();
        worker.search(cut, minorCut);
        // node.postSearch();
    }
    return 0;
}
int main(int argc, char* argv[]) {
    argparse::ArgumentParser program("harmony");
    program.add_argument("--benchmarks_path")
        .help("benchmarks path")
        .default_value(std::string("/home/xuqian/Triangle/benchmarks"));
    program.add_argument("--dataset").help("dataset name").default_value(std::string("msong"));
    program.add_argument("--input_format").help("format of the dataset").default_value(std::string("fvecs"));
    program.add_argument("--output_format").help("format of the output").default_value(std::string("bin"));
    program.add_argument("--k")
        .help("number of nearest neighbors")
        .default_value(100ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--nprobes")
        .default_value(std::vector<size_t>({0ul}))
        .nargs(0, 100)
        .help("number of clusters to search")
        .scan<'u', size_t>();
    program.add_argument("--opt_levels")
        .default_value(std::vector<std::string>({"OPT_NONE"}))
        .nargs(0, 10)
        .help("optimization levels");
    program.add_argument("--train_only").default_value(false).implicit_value(true).help("train only");
    program.add_argument("--cache").default_value(false).implicit_value(true).help("use cached index");
    // 测量：建好的索引不存到硬盘（硬盘不够时用）。搜索用的是内存里的索引，结果不变
    program.add_argument("--no_save_index")
        .default_value(false)
        .implicit_value(true)
        .help("do not write a newly built Harmony or Faiss index to disk (search unchanged; --cache then finds "
              "nothing to load next run)");
    // 测量：作者按 10000 个 query 给 worker 留内存，数据大时会不够。这里可以改小；如果不够放，程序会报错停止
    program.add_argument("--presume_nq")
        .default_value(0)
        .scan<'i', int>()
        .help("size worker buffers for this many queries instead of the authors' 10000 (0 = keep 10000); "
              "must be >= the query count");
    program.add_argument("--sub_nprobe_ratio")
        .default_value(1.0f)
        .help("ratio of the number of subNNs to the number of clusters")
        .action([](const std::string& value) -> float { return std::stof(value); });
    program.add_argument("--metric").default_value("l2").help("metric type");
    program.add_argument("--run_faiss").default_value(false).implicit_value(true).help("run faiss");
    program.add_argument("--loop").default_value(1ul).action(
        [](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--nlist").default_value(0ul).action(
        [](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--verbose").default_value(false).implicit_value(true).help("verbose");
    program.add_argument("--ratios")
        .default_value(std::vector<float>({1.0f}))
        .nargs(0, 100)
        .help("search ratio")
        .scan<'f', float>();
    program.add_argument("--csv").help("csv result file").default_value(std::string(""));
    program.add_argument("--dataset_info")
        .help("only output dataset-info to csv file")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--early_stop").help("early stop").default_value(false).implicit_value(true);
    program.add_argument("--block")
        .help("number of blocks")
        .default_value(0ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--warmup_list_size")
        .help("how many vectors in a list are used to warmup heap")
        .default_value(0ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--warmup_list")
        .help("how many lists are used to warmup heap")
        .default_value(10ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--disablePruning").help("set pruning disabled").default_value(false).implicit_value(true);
    program.add_argument("--minorCut").help("set minor pruning enabled").default_value(false).implicit_value(true);
    program.add_argument("--disableOrderOpt")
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
    program.add_argument("--blockSend")
        .help("use blocking MPI_Send instead of unblocking MPI_Isend with search phase")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--fullWarmUp")
        .help("use groundtruth to warmup heap")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--group")
        .help("The number of groups the nq query vectors need to be divided into.")
        .default_value(1ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--team")
        .help(
            "The number of teams the workers need to be divided into. Each team handles an individual part of base "
            "vectors")
        .default_value(1ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--mode")
        .help("The mode of search")
        .default_value(std::string("group"))
        .choices("base", "group", "block", "original", "brute");  // Only these choices are valid
    program.add_argument("--HardInBalance").help("enable hard inBalance").default_value(false).implicit_value(true);
    program.add_argument("--HardInBalanceRatio")
        .help("control how inbalanced the search would be, 0.0 is perfectly balanced")
        .default_value(0.0f)
        .scan<'f', float>();

    program.add_argument("--HardInBalanceTeamRatio")
        .help("control how inbalanced the search would be, 0.0 is perfectly balanced")
        .default_value(0.0f)
        .scan<'f', float>();
    program.add_argument("--HardInBalanceTeam")
        .help("number of Hard InBalance Team")
        .default_value(0ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--brute_force_search_ratio")
        .help("")
        .default_value(1.0f)
        .scan<'f', float>();
    // 测量：方法的名字，每次运行只能选一个。--baseline = 作者原来的搜索，也是默认值。
    // 以后加新方法时，在这里加一个参数，并写进下面的 kVariants
    program.add_argument("--baseline")
        .help("variant: the authors' original Harmony search (hybrid vector + dimension partition); "
              "the default when no variant flag is given")
        .default_value(false)
        .implicit_value(true);
    // ---- ADSampling（adsampling.h） ----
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
    // ---- DADE stripe（dade_plug.h、order.h） ----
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
    // ---- load-aware（load_aware.h）。baseline、adsampling、dade-stripe 都可以加 ----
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
    // ---- cost model（cost_plan.h）。baseline、adsampling、dade-stripe 都可以加 ----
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
    program.add_argument("--measurements_dir")
        .help("folder the measurement CSVs are appended to; default <benchmarks_path>/<dataset>/result/measurements")
        .default_value(std::string(""));
    // 测量：检查结果用，不影响搜索
    program.add_argument("--result_diag")
        .help("print a hash of the returned ids and one line per worker")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--result_dump")
        .help("write the returned ids (nq x k int64) to this file")
        .default_value(std::string(""));
    try {
        program.parse_args(argc, argv);
    } catch (const std::runtime_error& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    if (int p = program.get<int>("presume_nq"); p != 0) {
        if (p < 0) {
            std::cerr << "--presume_nq must be positive" << std::endl;
            return 1;
        }
        presumeNq = p;
        presumeNqOverridden = true;
    }
    // 测量：这次运行用哪个方法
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

    // ---- ADSampling 和 DADE stripe 的设置。每个进程读的参数一样，所以不用再广播 ----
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
    // 不能一起用的参数，直接报错，免得跑出来的结果和想的不一样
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
    // ---- load-aware 和 cost model 的设置 ----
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
    if (!wrong.empty()) {
        std::cerr << wrong << std::endl;
        return 1;
    }
    if (stripeCompact) {
        variant = "dade-stripe-compact";  // CSV 里用这个名字，和不带 compact 的分开
    }
    // 打开的功能也写进名字，例如 dade-stripe-compact+cost-model+load-aware+route
    variant += std::string(costModel ? "+cost-model" : "") + (loadAware ? "+load-aware" : "") + (loadRoute ? "+route" : "");

    int pro;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &pro);

    int rank, workerCount;
    // Get the rank (ID) of the current process
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &workerCount);
    workerCount--;
    if (rank == 0) {
        std::cout << "variant: " << variant << std::endl;
    }

    bool disableOrderOptimize = program.get<bool>("disableOrderOpt");
    bool pruning = !program.get<bool>("disablePruning");
    bool minorCut = program.get<bool>("minorCut");
    bool run_faiss = program.get<bool>("run_faiss");
    bool hardInBalance = program.get<bool>("HardInBalance");
    size_t hardInBalanceTeam = program.get<size_t>("HardInBalanceTeam");
    float inBalanceRatio = program.get<float>("HardInBalanceRatio");
    float inBalanceTeamRatio = program.get<float>("HardInBalanceTeamRatio");
    float brute_force_search_ratio= program.get<float>("brute_force_search_ratio");
    
    if ((hardInBalance && hardInBalanceTeam == 0) || (hardInBalanceTeam != 0 && !hardInBalance) ||
        inBalanceRatio > 1.0) {
        cerr << "hardInBalance and hardInBalanceTeam" << endl;
        exit(1);
    }
    bool blockSend = program.get<bool>("blockSend");
    bool fullWarmUp = program.get<bool>("fullWarmUp");


    size_t groupCount = program.get<size_t>("group");
    size_t teamCount = program.get<size_t>("team");
    size_t teamSize = workerCount / teamCount;
    size_t blockCount = program.get<size_t>("block");


    std::string mode = program.get<std::string>("--mode");
    Index::SearchMode searchMode = Index::SearchMode::DIVIDE_GROUP;
    if (mode == "original") {
        searchMode = Index::SearchMode::ORIGINAL;
        if (workerCount > 0) {
            cerr << "worker should be 0" << endl;
            return 1;
        }
    } else if (mode == "block") {
        searchMode = Index::SearchMode::DIVIDE_DIM;
    } else if (mode == "base") {
        // groupCount = workerCount;
        searchMode = Index::SearchMode::DIVIDE_IVF;
    } else if (mode == "brute") {
        searchMode = Index::SearchMode::BRUTE_FORCE;
    } else {
        searchMode = Index::SearchMode::DIVIDE_GROUP;
        if (workerCount % teamCount != 0) {
            cerr << "worker should divide team count" << endl;
            return 1;
        }
        if (groupCount < teamCount) {
            cerr << "groupCount < teamCount" << endl;
            return 1;
        }
        if (workerCount < 1 && (loadAware || costPlan)) {
            cerr << "--load-aware and --cost-model need workers" << endl;
            return 1;
        }
        if (dadeStripe && teamSize < 2) {
            cerr << "--dade-stripe needs at least 2 workers per team" << endl;
            return 1;
        }
    }

    if (rank != 0) {
        if (!run_faiss) {
            if (costPlan) costplan::measureMachines(rank, workerCount);  // 和 master 一起测机器的速度
            if (costModel) MPI_Bcast(&presumeNq, 1, MPI_INT, 0, MPI_COMM_WORLD);  // 选好的布局可能要多留内存
            MPI_Barrier(MPI_COMM_WORLD);
            workerMain(rank, pruning, searchMode, blockSend, minorCut, adsampling ? &adsCfg : nullptr,
                       dadeStripe ? &dadeCfg : nullptr);
        }
    } else {

        cout << YELLOW << format("Mode: {}", Index::to_string(searchMode)) << RESET << endl;
        // cout << CRAN << "master main, node count: " << workerCount << RESET << endl;

        std::vector<size_t> nprobes = program.get<std::vector<size_t>>("nprobes");
        std::vector<std::string> opt_levels_str = program.get<std::vector<std::string>>("opt_levels");
        std::vector<float> ratios = program.get<std::vector<float>>("ratios");

        size_t k = program.get<size_t>("k");

        std::vector<OptLevel> opt_levels;
        for (const auto& opt_level_str : opt_levels_str) {
            opt_levels.push_back(str2OptLevel(opt_level_str));
        }
        OptLevel added_opt_levels = OptLevel::OPT_NONE;

        std::string benchmarks_path = program.get<std::string>("benchmarks_path");
        std::string dataset = program.get<std::string>("dataset");
        std::string input_format = program.get<std::string>("input_format");
        std::string output_format = program.get<std::string>("output_format");
        std::string metric_str = program.get<std::string>("metric");
        MetricType metric;
        size_t loop = program.get<size_t>("loop");
        size_t nlist = program.get<size_t>("nlist");
        bool verbose = program.get<bool>("verbose");
        bool early_stop = program.get<bool>("early_stop");

        // std::cout << BLUE << "number of nodes : " << workerCount << RESET << std::endl;
        if (early_stop && (ratios[0] != 1 || ratios.size() != 1)) {
            throw std::invalid_argument("early_stop is only allowed when ratios is 1.0");
        }

        if (str_lower_equal(metric_str, "l2")) {
            metric = MetricType::METRIC_L2;
        } else if (str_lower_equal(metric_str, "ip")) {
            metric = MetricType::METRIC_IP;
        } else {
            throw std::runtime_error("Invalid metric type");
        }

        bool train_only = program.get<bool>("train_only");
        bool cache = program.get<bool>("cache");
        bool noSaveIndex = program.get<bool>("no_save_index");
        if (noSaveIndex && train_only) {
            std::cerr << "--no_save_index with --train_only would build an index and throw it away" << std::endl;
            return 1;
        }
        float sub_nprobe_ratio = program.get<float>("sub_nprobe_ratio");

        // std::string inBalanceString = inBalance ? "InBalance" : "";
        std::string inBalanceString = hardInBalance ? "Hard" : "";
        std::string base_path = std::format("{}/{}/origin/{}_base.{}", benchmarks_path, dataset, dataset, input_format);
        std::string query_path =
            std::format("{}/{}/origin/{}_query.{}", benchmarks_path, dataset, dataset, input_format);
        std::string groundtruth_path =
            std::format("{}/{}/result/groundtruth_{}.{}", benchmarks_path, dataset, k, output_format);
        // std::format("{}/{}/result/groundtruth_{}{}.{}", benchmarks_path, dataset, k, inBalanceString, output_format);
        // 测量：CSV 放在哪里，默认和 log.csv 在同一个 result 文件夹
        std::string measurementsDir = program.get<std::string>("measurements_dir");
        if (measurementsDir.empty()) {
            measurementsDir = std::format("{}/{}/result/measurements", benchmarks_path, dataset);
        }
        std::string log_path;
        std::string log_path_simple;
        std::string tmp_csv_path = program.get<std::string>("csv");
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
        size_t nb, d;
        std::unique_ptr<float[]> base = nullptr;
        std::tie(nb, d) = loadXvecsInfo(base_path);

        // only output dataset-info to csv file
        if (program.get<bool>("dataset_info")) {
            auto [nq, _] = loadXvecsInfo(query_path);
            std::ofstream ofs;
            ofs.open(tmp_csv_path.data());
            if (!ofs.is_open()) {
                std::cerr << "Failed to open file: " << tmp_csv_path << std::endl;
                return 0;
            }
            ofs << "nb, nq, d" << std::endl;
            ofs << std::format("{}, {}, {}", nb, nq, d) << std::endl;
            return 0;
        }

        if (nlist == 0) {
            nlist = static_cast<size_t>(std::sqrt(nb));
        }
        size_t warmUpSearchList = program.get<size_t>("warmup_list");
        size_t warmUpSearchListSize = program.get<size_t>("warmup_list_size");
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
        if (nprobes.back() == 0) {
            nprobes.back() = nlist;
        }

        size_t sub_nlist = std::sqrt(nb / nlist);
        size_t sub_nprobe = std::max(static_cast<size_t>(sub_nlist * sub_nprobe_ratio), 1ul);
        if (verbose) {
            std::cout << std::format("sub_nlist: {} sub_nprobe: {}", sub_nlist, sub_nprobe) << std::endl;
        }

        for (const OptLevel& opt_level : opt_levels) {
            added_opt_levels = static_cast<OptLevel>(static_cast<int>(added_opt_levels) | static_cast<int>(opt_level));
        }
        if (verbose) {
            std::cout << std::format("Added optimization levels: {}", static_cast<int>(added_opt_levels)) << std::endl;
        }

        auto get_index_path = [&]() {
            int target = static_cast<int>(added_opt_levels);
            for (int i = 0; i < 8; i++) {
                // target is a subset of i
                if ((target & i) == target) {
                    std::string index_path = std::format("{}/{}/index/index_nlist_{}_opt_{}_subNprobeRatio_{}.index",
                                                         benchmarks_path, dataset, nlist, i, sub_nprobe_ratio);
                    if (std::filesystem::exists(index_path)) {
                        return index_path;
                    }
                }
            }
            return std::format("{}/{}/index/index_nlist_{}_opt_{}_subNprobeRatio_{}.index", benchmarks_path, dataset,
                               nlist, target, sub_nprobe_ratio);
        };

        auto get_faiss_index_path = [&]() {
            return std::format("{}/{}/index/faiss_index_nlist_{}.index", benchmarks_path, dataset, nlist);
        };

        std::string index_path = get_index_path();
        std::string faiss_index_path = get_faiss_index_path();
        prepareDirectory(faiss_index_path);

        // init query set
        auto [query, nq, _] = loadXvecs(query_path);

        cout << YELLOW << std::format("[dim:{}, nb:{}, nq:{}, k:{}, worker:{}]", d, nb, nq, k, workerCount) << RESET
             << endl;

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

        if (workerCount > 0 && (run_faiss)) {
            cerr << RED << "Error: worker should be 0 under faiss" << RESET << endl;
            return 1;
        }

        // init groundtruth
        std::unique_ptr<idx_t[]> ground_truth_I = std::make_unique<idx_t[]>(k * nq);
        std::unique_ptr<float[]> ground_truth_D = std::make_unique<float[]>(k * nq);

        // init faiss_time file
        std::string faiss_time_path =
            std::format("{}/{}/result/faiss_result_nlist_{}.txt", benchmarks_path, dataset, nlist);
        // std::format("{}/{}/result/faiss_result_nlist_{}{}.txt", benchmarks_path, dataset, nlist, inBalanceString);
        std::vector<double> faiss_time(nprobes.size(), 0.0);
        std::ifstream faiss_time_input(faiss_time_path);
        if (faiss_time_input.is_open()) {
            size_t nprobe;
            double time;
            float recall, r2;
            while (faiss_time_input >> nprobe >> time >> recall >> r2) {
                auto it = std::find(nprobes.begin(), nprobes.end(), nprobe);
                if (it != nprobes.end()) {
                    faiss_time[std::distance(nprobes.begin(), it)] = time;
                }
            }
        } else {
            if (verbose) {
                std::cout << std::format("Faiss time file {} does not exist", faiss_time_path) << std::endl;
            }
        }

        faiss::IndexFlatL2 quantizer(d);
        std::unique_ptr<faiss::IndexIVFFlat> index_faiss = std::make_unique<faiss::IndexIVFFlat>(&quantizer, d, nlist);

        // train faiss and add base set to index_faiss
        // write to index file
        auto train_load_faiss = [&]() {
            if (!std::filesystem::exists(faiss_index_path)) {
                // if (true) {
                Stopwatch warch_faiss;
                if (verbose) {
                    std::cout << std::format("Training Faiss index") << std::endl;
                }
                if (base == nullptr) {
                    std::tie(base, nb, d) = loadXvecs(base_path);
                }
                warch_faiss.reset();
                index_faiss->train(nb, base.get());
                if (verbose) {
                    double faiss_train_elapsed = warch_faiss.elapsedSeconds(true);
                    std::cout << std::format("train: {:.2f}s", faiss_train_elapsed) << std::endl;
                    std::cout << std::format("Adding vectors to Faiss index") << std::endl;
                }
                index_faiss->add(nb, base.get());
                if (verbose) {
                    double faiss_add_elapsed = warch_faiss.elapsedSeconds(true);
                    std::cout << std::format("add: {:.2f}s", faiss_add_elapsed) << std::endl;
                }
                if (!noSaveIndex) {
                    faiss::write_index(index_faiss.get(), faiss_index_path.c_str());
                } else {
                    std::cout << "Faiss index not saved (--no_save_index)" << std::endl;
                }
            } else {
                if (verbose) {
                    std::cout << std::format("Load faiss index from {}", faiss_index_path) << std::endl;
                }
                index_faiss.reset(dynamic_cast<faiss::IndexIVFFlat*>(faiss::read_index(faiss_index_path.c_str())));
            }
        };

        // init groundtruth
        if (!std::filesystem::exists(groundtruth_path)) {
            double faiss_groundtruth_time = 0.0;
            if (verbose) {
                std::cout << std::format("Groundtruth file {} does not exist", groundtruth_path) << std::endl;
            }

            train_load_faiss();

            if (verbose) {
                std::cout << std::format("Searching Faiss index") << std::endl;
            }
            index_faiss->nprobe = nlist;
            Stopwatch stopwatch;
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
        } else {
            if (verbose) {
                std::cout << std::format("Loading groundtruth file {}", groundtruth_path) << std::endl;
            }
            loadResults(groundtruth_path, ground_truth_I.get(), ground_truth_D.get(), nq, k);
            if (verbose) {
                std::cout << std::format("Groundtruth file loaded") << std::endl;
            }
        }

        // run_faiss train log_faiss.csv
        if (run_faiss) {
            if (verbose) {
                std::cout << std::format("Running Faiss") << std::endl;
            }
            if (!index_faiss->is_trained) {
                train_load_faiss();
            }
            std::ofstream faiss_time_output(faiss_time_path);
            if (!faiss_time_output.is_open()) {
                std::cerr << std::format("Fail to open {}\n", faiss_time_path);
            } else {
                if (verbose) {
                    std::cout << std::format("Output faiss time to {}\n", faiss_time_path);
                }
            }
            std::unique_ptr<float[]> tmp_faiss_dis = std::make_unique<float[]>(k * nq);
            std::unique_ptr<idx_t[]> tmp_faiss_labels = std::make_unique<idx_t[]>(k * nq);
            CsvWriter faiss_time_output_writer(log_path, {"dataset", "nlist", "nprobe", "time", "recall", "r2"}, true,
                                               false);
            for (size_t i = 0; i < nprobes.size(); i++) {
                index_faiss->nprobe = nprobes[i];
                if (loop > 1) {
                    index_faiss->search(nq, query.get(), k, tmp_faiss_dis.get(), tmp_faiss_labels.get());
                }
                Stopwatch stopwatch;
                for (size_t j = 0; j < loop; j++) {
                    index_faiss->search(nq, query.get(), k, tmp_faiss_dis.get(), tmp_faiss_labels.get());
                }
                // 测量：作者下面的 faiss_time 把算 recall 和 r2 的时间也算进去了，这里在搜索完马上读时间
                double faiss_search_time = stopwatch.elapsedSeconds() / loop;
                float recall = calculate_recall(tmp_faiss_labels.get(), tmp_faiss_dis.get(), ground_truth_I.get(),
                                                ground_truth_D.get(), nq, k, metric);
                float r2 = calculate_r2(tmp_faiss_labels.get(), tmp_faiss_dis.get(), ground_truth_I.get(),
                                        ground_truth_D.get(), nq, k, metric);
                faiss_time[i] = stopwatch.elapsedSeconds() / loop;
                std::cout << std::format("Faiss nprobe: {} time: {} recall: {} r2: {}", nprobes[i], faiss_time[i],
                                         recall, r2)
                          << std::endl;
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

        Index index;
        if (std::filesystem::exists(index_path) && cache) {
            if (verbose) {
                std::cout << std::format("Loading index from {}", index_path) << std::endl;
            }
            index.load_index(index_path);
            if (verbose) {
                std::cout << std::format("Index loaded") << std::endl;
            }
        } else {
            // Index train, save index file
            std::tie(base, nb, d) = loadXvecs(base_path);
            nlist = static_cast<size_t>(std::sqrt(nb));
            index = Index(d, nlist, 0, metric, added_opt_levels, OPT_ALL, sub_nlist, sub_nprobe, verbose);
            index.train(nb, base.get());
            // if (block_version) {
            //     index.add_simple(nb, base.get());
            // } else
            index.add(nb, base.get());

            if (verbose) {
                std::cout << std::format("Index trained") << std::endl;
            }
            if (!noSaveIndex) {
                index.save_index(index_path);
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

        // ---- load-aware：估计每个簇的工作量（load_aware.h 的 Step 1） ----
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

        // ---- ADSampling 和 DADE stripe：搜索前，把底库向量、簇中心、query 都旋转一次 ----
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

        // ---- cost model：估算每种布局的时间（cost_plan.h）。返回最快的布局 ----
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

        auto doSearch = [&](auto nprobe, auto opt_level, auto ratio, auto early_stop_flag, auto f_time,
                            float* distances, idx_t* labels, Index::Param* param) -> Stats {
            auto path = std::format("{}/{}/index/index_nlist_{}_{}.index", benchmarks_path, dataset, nlist,
                                    index.to_string(param->mode));
            // if(!std::filesystem::exists(path)) {
            //     index.save_index(path, param->mode);
            // }
            Stopwatch stopwatch;
            Stats stats;
            double search_time;
            if (param->mode == Index::SearchMode::BRUTE_FORCE) {
                cout << "start brute force" << endl;
                std::tie(base, nb, d) = loadXvecs(base_path);

                stopwatch.reset();
                init_result(metric, nq * k, distances, labels);
#pragma omp parallel for
                for (int q = 0; q < nq; ++q) {
                    float* simi = distances + q * k;  
                    idx_t* idxi = labels + q * k;     
                    //For each query, calculate distance to all base vectors
                    float* candidate = base.get();
                    for (int i = 0; i < nb * brute_force_search_ratio; ++i) {
                        float* queries = query.get() + q * d;
                        float dis = calculatedEuclideanDistance(queries, candidate, d);
                        if (dis < simi[0]) {
                            heap_replace_top<METRIC_L2>(k, simi, idxi, dis, i);
                        }
                        candidate += d;
                    }
                    sort_result(metric, k, simi, idxi);
                }
                search_time = stopwatch.elapsedSeconds();

            } else {
                index.preSearch(nb, workerCount, blockCount, warmUpSearchList, warmUpSearchListSize, param, path);
                if (loop > 1) {
                    index.search(nq, query.get(), k, distances, labels, ratio);
                }
                stopwatch.reset();
                for (size_t j = 0; j < loop; j++) {
                    stats = index.search(nq, query.get(), k, distances, labels, ratio);
                }
                search_time = stopwatch.elapsedSeconds() / loop;
                index.postSearch();
                search_time += queryRotateSec;  // ADSampling 和 DADE 旋转 query 的时间；其他方法是 0
            }

            float recall =
                calculate_recall(labels, distances, ground_truth_I.get(), ground_truth_D.get(), nq, k, metric);
            // float recall_loose =
            //     calculate_recall_loose(labels, distances, ground_truth_I.get(), ground_truth_D.get(), nq, k, metric);
            float r2 = calculate_r2(labels, distances, ground_truth_I.get(), ground_truth_D.get(), nq, k, metric);
            stats.simi_ratio = ratio;
            stats.nlist = nlist;
            stats.nprobe = nprobe;
            stats.query_time = search_time;
            // 测量：打印汇总（HSTATS、HPRUNE），并写进 CSV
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
                early_stop_flag = true;
            }
            return stats;
        };
        // search with different nprobe ,Opt level ,ratio
        for (size_t i = 0; i < nprobes.size(); i++) {
            size_t nprobe = nprobes[i];
            double f_time = faiss_time[i];
            index.nprobe = nprobe;
            bool early_stop_flag = false;
            for (const OptLevel& opt_level : opt_levels) {
                index.opt_level = opt_level;
                for (float ratio : ratios) {
                    std::unique_ptr<float[]> distancesB = std::make_unique<float[]>(nq * k);
                    std::unique_ptr<idx_t[]> labelsB = std::make_unique<idx_t[]>(nq * k);
                    std::unique_ptr<float[]> distances = std::make_unique<float[]>(nq * k);
                    std::unique_ptr<idx_t[]> labels = std::make_unique<idx_t[]>(nq * k);

                    // Index::Param oriParam;
                    // oriParam.mode = Index::SearchMode::ORIGINAL;
                    // Stats oriStat = doSearch(nprobe, opt_level, ratio, early_stop_flag, f_time, distances.get(),
                    // labels.get(), &oriParam);

                    // std::cout << YELLOW;
                    // oriStat.print();
                    // std::cout << RESET;

                    // ---- cost model：在 barrier 之前决定布局，因为 worker 过了 barrier 就开始收数据 ----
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

                    // ---- load-aware：按选好的 team 数分簇（load_aware.h 的 Step 2） ----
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

                    MPI_Barrier(MPI_COMM_WORLD);
                    if (dadeStripe && !dadeSent) {  // worker 过了这个 barrier 就在等这两张表
                        dadeplug::bcastTables(dadeTables);
                        dadeSent = true;
                    }

                    Index::Param param;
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
                    auto heapTops = std::make_unique<float[]>(nq);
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
                    Stats stat = doSearch(nprobe, opt_level, ratio, early_stop_flag, f_time, distancesB.get(),
                                          labelsB.get(), &param);
                    // stat.blockVersionSpeedUpWithOriginal = 100.0 * oriStat.query_time / stat.query_time;
                    // cout << MAG << format("Speed up ratio compared to original version : {:.2f}",
                    // stat.blockVersionSpeedUpWithOriginal) << RESET << endl;

                    if(param.mode != Index::SearchMode::BRUTE_FORCE && param.mode != Index::SearchMode::ORIGINAL) {
                        auto ivfCalculatedCount = vector<int>(nlist, 0);
                        for (int i = 0; i < nprobe * nq; i++) {
                            ivfCalculatedCount[index.listidqueries[i]]++;
                        }
                        double average = (double)nprobe * nq / nlist;
                        double variance = 0;
                        for (int i = 0; i < nlist; i++) {
                            variance += (ivfCalculatedCount[i] - average) * (ivfCalculatedCount[i] - average);
                        }
                        variance /= nlist;
                        variance = sqrt(variance);
                        stat.variance = variance;
                        // printVector(ivfCalculatedCount, BLUE, format("variance {} average{}",variance, average));

                        // cout << MAG << format("Speed up ratio compared to faiss : {:.2f}",
                        // stat.blockVersionSpeedUpWithOriginal) << RESET << endl; stat.original_time = oriStat.query_time;
                        stat.original_time = stat.faiss_query_time;
                        stat.trainTime = index.trainTime;
                        stat.addTime = index.addTime;
                        stat.preSearchTime = index.preSearchTime;
                    }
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

    MPI_Finalize();
    cout << CRAN << "return worker:" << rank << RESET << endl;
    return 0;
}