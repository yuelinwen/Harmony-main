#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#include <mpi.h>

#include <argparse/argparse.hpp>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ads_check.h"
#include "adsampling.h"
#include "dade_check.h"  // --dade; compiles vendor/dade.h, so this file only
#include "measure.h"
#include "tribase.h"
#include "utils.h"

using namespace harmony;

using namespace std;
bool str_lower_equal(const std::string& a, const std::string& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](char a, char b) { return std::tolower(a) == std::tolower(b); });
}

int workerMain(int rank, bool cut, Index::SearchMode mode, bool blockSend, bool minorCut,
               const ads::Config* adsCfg, const dadeplug::Config* dadeCfg) {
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
        GroupWorker worker;
        // --dade: the master broadcasts its tables right after the barrier both
        // sides passed, before preSearch sends anything init() waits for.
        dadeplug::Tables dadeTables;
        if (dadeCfg != nullptr) {
            dadeplug::bcastTables(dadeTables, rank);
        }
        worker.init(rank, blockSend);
        worker.fillChainPos();  // harness: needs blockSearchOrder, so after init
        if (adsCfg != nullptr) {
            worker.setAdsampling(*adsCfg);  // --adsampling: needs info and chainPos
        }
        if (dadeCfg != nullptr) {
            if (dadeTables.blockDim != worker.info.block_dim || dadeTables.T != worker.info.teamSize) {
                std::cerr << "--dade: tables built for another layout" << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            std::vector<int> chainOfBlock;
            auto tests = dadeplug::workerTests(dadeTables, worker.blockSearchOrder, worker.chainPos, dadeCfg->deltaD,
                                               chainOfBlock);
            if (dadeCfg->check) {
                dadeplug::workerChecks(worker, dadeTables, tests, chainOfBlock, dadeCfg->deltaD);
            }
            worker.setDade(std::move(tests), dadeTables.chainDims, dadeCfg->check);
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
    // Added for the experiments, not part of the authors' code: skip writing
    // the index that was just built. The search uses the in-memory index
    // either way, so results are unchanged; it only saves disk (an index is
    // about as large as the base set, e.g. 7.7 GB for Tiny5M).
    program.add_argument("--no_save_index")
        .default_value(false)
        .implicit_value(true)
        .help("do not write a newly built Harmony or Faiss index to disk (search unchanged; --cache then finds "
              "nothing to load next run)");
    // Workers allocate (and zero) their distance buffers for presumeNq = 10000
    // queries whatever the real query count, so large nb * nprobe runs out of
    // memory (GloVe 2.2M, nprobe >= ~240 on 29 GB). This lowers the constant;
    // a guard aborts if a block would not fit. Search logic is unchanged.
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
    // ---- run variant (added for the experiments, not part of the authors' code) ----
    // Exactly one variant runs per launch. --baseline is the authors' original
    // Harmony search (hybrid vector + dimension partition), unchanged. New
    // variants get their own flag here and an entry in kVariants below.
    program.add_argument("--baseline")
        .help("variant: the authors' original Harmony search (hybrid vector + dimension partition); "
              "the default when no variant flag is given")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--adsampling")
        .help("variant: Harmony with ADSampling (IVF+) as the per-worker distance comparison; group mode only")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--adsampling-single")
        .help("variant: like --adsampling, but each worker looks only at the first quarter (d1) of its slice, "
              "scales it up to estimate the slice and decides on that; group mode only")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--ads_eps0")
        .help("--adsampling: epsilon0 of the hypothesis test")
        .default_value(2.1f)
        .scan<'f', float>();
    program.add_argument("--ads_delta_d")
        .help("--adsampling: dimensions between two tests (delta_d)")
        .default_value(32ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--ads_seed")
        .help("--adsampling: seed of the random orthogonal rotation")
        .default_value(0u)
        .scan<'u', unsigned>();
    program.add_argument("--ads_cap")
        .help("--adsampling: cap the test scale at 1, i.e. r * min(ratio, 1); same verdicts, possibly earlier")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--ads_check")
        .help("--adsampling: run the correctness checks (prints CHECK lines; never use for timed runs)")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--dade")
        .help("variant: Harmony with DADE (PCA rotation + empirical hypothesis test, Deng et al. VLDB'25) as the "
              "per-worker distance comparison; group mode only; needs scripts/dade/ outputs")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--dade-vector")
        .help("variant: --dade in the vector layout only (team size 1, i.e. --team = number of workers): every "
              "worker holds whole vectors, so DADE walks all dims in its own order; refused in other layouts")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--dade-cross")
        .help("variant: --dade with the PCA dims interleaved across a team's slices (worker r holds PCA dims "
              "r-1, r-1+T, r-1+2T, ...) so every chain starts on high-variance dims; team size >= 2. Harmony "
              "change, not in DADE")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--dade_ps")
        .help("--dade: significance level Ps; selects E/<Ps>.fvecs written by getEpsilon.py")
        .default_value(0.1f)
        .scan<'f', float>();
    program.add_argument("--dade_delta_d")
        .help("--dade: dimensions between two tests (delta_d)")
        .default_value(32ul)
        .action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--dade_dir")
        .help("--dade: folder with P.fvecs, LMD.fvecs, E/ and pairs.i32 from scripts/dade/; default "
              "<benchmarks_path>/<dataset>/dade")
        .default_value(std::string(""));
    program.add_argument("--dade_check")
        .help("--dade: run the correctness checks (prints CHECK lines; never use for timed runs)")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--measurements_dir")
        .help("folder the measurement CSVs are appended to (added for the experiments); default "
              "~/expirementresult/<YYYYMMDDHHMM Montreal>-<variant>/measurements")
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
    // Resolved on every rank from the same argv, so no broadcast is needed.
    static const char* kVariants[] = {"baseline", "adsampling", "adsampling-single", "dade", "dade-vector",
                                      "dade-cross"};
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
    // --adsampling settings, and the combinations it refuses.
    const bool adsampling = (variant == "adsampling" || variant == "adsampling-single");
    ads::Config adsCfg;
    adsCfg.epsilon0 = program.get<float>("ads_eps0");
    adsCfg.deltaD = program.get<size_t>("ads_delta_d");
    adsCfg.seed = program.get<unsigned>("ads_seed");
    adsCfg.cap = program.get<bool>("ads_cap");
    adsCfg.check = program.get<bool>("ads_check");
    adsCfg.single = (variant == "adsampling-single");
    if (adsCfg.single) {
        for (const char* f : {"--ads_eps0", "--ads_delta_d", "--ads_cap"}) {
            if (program.is_used(f)) {
                std::cerr << f << " does not apply to --adsampling-single (it makes one look at d1, no test)"
                          << std::endl;
                return 1;
            }
        }
    }
    if (!adsampling) {
        for (const char* f : {"--ads_eps0", "--ads_delta_d", "--ads_seed", "--ads_cap", "--ads_check"}) {
            if (program.is_used(f)) {
                std::cerr << f << " only applies to --adsampling" << std::endl;
                return 1;
            }
        }
    } else {
        if (program.get<std::string>("--mode") != "group") {
            std::cerr << "--adsampling needs --mode group: only the group search runs the per-worker DCO" << std::endl;
            return 1;
        }
        if (program.get<bool>("minorCut")) {
            std::cerr << "--adsampling and --minorCut both test inside a slice; pick one" << std::endl;
            return 1;
        }
        if (adsCfg.deltaD == 0 || !(adsCfg.epsilon0 >= 0.0f)) {
            std::cerr << "--ads_delta_d must be > 0 and --ads_eps0 >= 0" << std::endl;
            return 1;
        }
    }
    // --dade / --dade-vector / --dade-cross settings, and the combinations they refuse.
    const bool dade = (variant == "dade" || variant == "dade-vector" || variant == "dade-cross");
    dadeplug::Config dadeCfg;
    dadeCfg.ps = program.get<float>("dade_ps");
    dadeCfg.deltaD = program.get<size_t>("dade_delta_d");
    dadeCfg.dir = program.get<std::string>("dade_dir");
    dadeCfg.check = program.get<bool>("dade_check");
    dadeCfg.variant = variant;
    dadeCfg.cross = (variant == "dade-cross");
    if (!dade) {
        for (const char* f : {"--dade_ps", "--dade_delta_d", "--dade_dir", "--dade_check"}) {
            if (program.is_used(f)) {
                std::cerr << f << " only applies to --dade, --dade-vector and --dade-cross" << std::endl;
                return 1;
            }
        }
    } else {
        if (program.get<std::string>("--mode") != "group") {
            std::cerr << "--" << variant << " needs --mode group: only the group search runs the per-worker DCO"
                      << std::endl;
            return 1;
        }
        if (program.get<bool>("minorCut")) {
            std::cerr << "--" << variant << " and --minorCut both test inside a slice; pick one" << std::endl;
            return 1;
        }
        if (program.get<bool>("run_faiss")) {
            std::cerr << "--" << variant << " is a Harmony variant; it does not apply to --run_faiss" << std::endl;
            return 1;
        }
        if (dadeCfg.deltaD == 0 || !(dadeCfg.ps > 0.0f && dadeCfg.ps < 1.0f)) {
            std::cerr << "--dade_delta_d must be > 0 and --dade_ps in (0, 1)" << std::endl;
            return 1;
        }
    }
    std::string measurementsDir = program.get<std::string>("measurements_dir");
    if (measurementsDir.empty()) {
        // One folder per launch, named <time>-<variant>, e.g. 202611282357-baseline.
        // Only rank 0 writes there.
        // Montreal time without touching the process TZ.
        const std::chrono::zoned_time now{"America/Toronto",
                                          std::chrono::floor<std::chrono::minutes>(std::chrono::system_clock::now())};
        const std::string stamp = std::format("{:%Y%m%d%H%M}", now);
        const char* home = getenv("HOME");
        measurementsDir = std::string(home ? home : ".") + "/expirementresult/" + stamp + "-" + variant +
                          "/measurements";
    }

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
    }
    // --dade-vector / --dade-cross: each is meant for one kind of layout.
    if (variant == "dade-vector" && teamSize != 1) {
        cerr << "--dade-vector needs the vector layout, team size 1 (--team = number of workers, e.g. --team 4 "
                "--group 4); got team size "
             << teamSize << endl;
        return 1;
    }
    if (variant == "dade-cross" && teamSize < 2) {
        cerr << "--dade-cross interleaves dims across a team's slices and needs team size >= 2; with team size 1 "
                "use --dade-vector"
             << endl;
        return 1;
    }

    if (rank != 0) {
        if (!run_faiss) {
            MPI_Barrier(MPI_COMM_WORLD);
            workerMain(rank, pruning, searchMode, blockSend, minorCut, adsampling ? &adsCfg : nullptr,
                       dade ? &dadeCfg : nullptr);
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
                float recall = calculate_recall(tmp_faiss_labels.get(), tmp_faiss_dis.get(), ground_truth_I.get(),
                                                ground_truth_D.get(), nq, k, metric);
                float r2 = calculate_r2(tmp_faiss_labels.get(), tmp_faiss_dis.get(), ground_truth_I.get(),
                                        ground_truth_D.get(), nq, k, metric);
                faiss_time[i] = stopwatch.elapsedSeconds() / loop;
                std::cout << std::format("Faiss nprobe: {} time: {} recall: {} r2: {}", nprobes[i], faiss_time[i],
                                         recall, r2)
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

        // --adsampling: one random orthogonal rotation of base vectors,
        // centroids and queries, after the index is built or loaded and saved
        // (the cache on disk stays unrotated) and before any search, so the
        // warm-up and the slices sent to the workers are all rotated. The
        // query rotation is timed and charged to every search, as
        // ADSampling-main charges rotation_time per query.
        double adsQueryRotateSec = 0;
        unsigned long long adsQueryChecksum = 0;
        int adsRotations = 0;
        std::filesystem::file_time_type adsCacheTime{};
        bool adsCacheExists = false;
        if (adsampling) {
            ads::RotateSnapshot snap;
            if (adsCfg.check) {
                if (!adsCfg.single) ads::checkRatio(d, adsCfg.epsilon0);
                snap = ads::snapshotBeforeRotate(index, query.get(), nq);
                adsCacheExists = std::filesystem::exists(index_path);
                if (adsCacheExists) adsCacheTime = std::filesystem::last_write_time(index_path);
            }
            Stopwatch rotWatch;
            std::vector<float> P = ads::randomOrthogonal(d, adsCfg.seed);
            index.rotate(P);
            double baseRotateSec = rotWatch.elapsedSeconds();
            rotWatch.reset();
            ads::rotateRows(query.get(), nq, d, P);
            adsQueryRotateSec = rotWatch.elapsedSeconds();
            adsRotations++;
            cout << std::format("adsampling: rotated base+centroids in {:.3f}s, {} queries in {:.6f}s (charged to "
                                "every search); {} seed {}",
                                baseRotateSec, nq, adsQueryRotateSec,
                                adsCfg.single ? std::string("single (d1 = first quarter of each slice)")
                                              : std::format("eps0 {} delta_d {} cap {}", adsCfg.epsilon0,
                                                            adsCfg.deltaD, adsCfg.cap),
                                adsCfg.seed)
                 << endl;
            if (adsCfg.check) {
                ads::checkRotate(index, query.get(), snap, P);
                adsQueryChecksum = ads::checksum(query.get(), nq * d);
            }
        }

        // --dade: PCA rotation of base vectors, centroids and queries with
        // P.fvecs from scripts/dade/pca.py, done like --adsampling's (after the
        // index is built or loaded, in memory only, query rotation charged to
        // every search). Then the per-chain eigenvalue / epsilon tables the
        // workers build their tests from, broadcast after the barrier below.
        // PCA and epsilon are DADE's offline preprocessing (scripts/dade/),
        // not charged to the search; neither is building the tables here.
        dadeplug::Tables dadeTables;
        bool dadeSent = false;
        double dadeQueryRotateSec = 0;
        unsigned long long dadeQueryChecksum = 0;
        int dadeRotations = 0;
        std::filesystem::file_time_type dadeCacheTime{};
        bool dadeCacheExists = false;
        if (dade) {
            std::string dir =
                dadeCfg.dir.empty() ? std::format("{}/{}/dade", benchmarks_path, dataset) : dadeCfg.dir;
            dadeplug::Fvecs P = dadeplug::readFvecs(dir + "/P.fvecs");
            dadeplug::Fvecs L = dadeplug::readFvecs(dir + "/LMD.fvecs");
            dadeplug::Fvecs E = dadeplug::readFvecs(dadeplug::epsilonFile(dir, dadeCfg.ps));
            std::vector<int32_t> pairs = dadeplug::readPairs(dir + "/pairs.i32");
            if (dadeCfg.check) {
                dadeplug::checkFiles(P, L, E, pairs, d, nb, dir, dadeCfg.ps);
                dadeplug::infoOrder(L.data);
            }
            if (P.rows != d || P.dim != d || L.dim != d || E.dim != d) {
                std::cerr << "--dade: " << dir << " was not made for this dataset (d=" << d << ")" << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            // --dade-cross: rotate with P's columns (and read LMD) in the interleaved
            // order, so physical dim j of every rotated vector is PCA dim perm[j].
            // --dade / --dade-vector: perm is the identity and P, LMD are used as read.
            std::vector<size_t> perm(d);
            for (size_t j = 0; j < d; j++) perm[j] = j;
            if (dadeCfg.cross) perm = dadeplug::crossPerm(d, teamSize);
            const std::vector<float> Prot = dadeCfg.cross ? dadeplug::permuteColumns(P.data, d, perm) : P.data;
            const std::vector<float> Lrot = dadeCfg.cross ? dadeplug::permuteVec(L.data, perm) : L.data;
            if (dadeCfg.check && dadeCfg.cross) dadeplug::checkCross(P.data, Prot, L.data, Lrot, perm, d, teamSize);
            ads::RotateSnapshot snap;
            if (dadeCfg.check) {
                snap = ads::snapshotBeforeRotate(index, query.get(), nq);
                dadeCacheExists = std::filesystem::exists(index_path);
                if (dadeCacheExists) dadeCacheTime = std::filesystem::last_write_time(index_path);
            }
            Stopwatch rotWatch;
            index.rotate(Prot);
            double baseRotateSec = rotWatch.elapsedSeconds();
            rotWatch.reset();
            ads::rotateRows(query.get(), nq, d, Prot);
            dadeQueryRotateSec = rotWatch.elapsedSeconds();
            dadeRotations++;
            if (dadeCfg.check) {
                ads::checkRotate(index, query.get(), snap, Prot, "dade");
                dadeQueryChecksum = ads::checksum(query.get(), nq * d);
                dadeplug::checkLambda(index, Lrot);
            }

            Stopwatch tabWatch;
            SearchOrder order(teamSize, blockCount, true);  // the block order every worker builds in init()
            dadeTables.T = teamSize;
            dadeTables.blockDim = d / teamSize;
            dadeTables.chainDims = teamSize * (d / teamSize);
            dadeTables.chains = dadeplug::distinctChains(order);
            std::vector<const float*> byId = dadeplug::rowsById(index, nb);
            size_t ns = pairs.size() / 2;
            std::vector<const float*> x0(ns), x1(ns);
            for (size_t i = 0; i < ns; i++) {
                x0[i] = byId[pairs[i]];
                x1[i] = byId[pairs[ns + i]];
                if (x0[i] == nullptr || x1[i] == nullptr) {
                    std::cerr << "--dade: pair id not in the index" << std::endl;
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
            for (const auto& chain : dadeTables.chains) {
                std::vector<size_t> walk = dadeplug::walkDims(chain, dadeTables.blockDim);
                std::vector<float> lmd(walk.size());
                for (size_t j = 0; j < walk.size(); j++) lmd[j] = Lrot[walk[j]];
                dadeTables.lmdWalk.push_back(lmd);
                // the E file is for DADE's own order: the natural chain over all d dims, not interleaved
                if (dadeplug::isNatural(chain) && dadeTables.chainDims == d && !dadeCfg.cross) {
                    dadeTables.epsWalk.push_back(E.data);  // DADE's own order: getEpsilon.py's E file
                    dadeTables.epsFromFile.push_back(1);
                } else {
                    std::vector<float> cdf = dadeplug::vendorCdf(lmd);
                    dadeTables.epsWalk.push_back(dadeplug::epsilonForWalk(x0, x1, walk, cdf, (double)dadeCfg.ps));
                    dadeTables.epsFromFile.push_back(0);
                }
            }
            double tabSec = tabWatch.elapsedSeconds();
            std::string heads;
            for (size_t c = 0; c < dadeTables.chains.size(); c++)
                heads += std::format("{}{:.1f}%", c ? "/" : "", 100 * dadeplug::headShare(dadeTables.lmdWalk[c],
                                                                                         dadeCfg.deltaD));
            cout << std::format("dade: variant {}{}; PCA-rotated base+centroids in {:.3f}s, {} queries in {:.6f}s "
                                "(charged to every search); ps {:.2f} delta_d {}; tables for {} chains in {:.3f}s "
                                "(eigenvalue mass at the first test {}); {}",
                                dadeCfg.variant, dadeCfg.cross ? " (PCA dims interleaved across slices)" : "",
                                baseRotateSec, nq, dadeQueryRotateSec, dadeCfg.ps, dadeCfg.deltaD,
                                dadeTables.chains.size(), tabSec, heads, dir)
                 << endl;
            if (dadeCfg.check) {
                dadeplug::checkWalk(dadeTables, order, d);
                dadeplug::infoHead(dadeTables, dadeCfg.deltaD);
                if (dadeCfg.variant == "dade-vector") dadeplug::checkVectorLayout(dadeTables, d);
                if (dadeTables.chainDims == d) {
                    // getEpsilon.py's loop on DADE's own order (PCA dims 0..d-1) must give
                    // the E file. With --dade-cross PCA dim i sits at physical dim inv[i],
                    // so this also checks that the rows were permuted as perm says.
                    std::vector<size_t> walk(d);
                    for (size_t j = 0; j < d; j++) walk[perm[j]] = j;
                    size_t zero = 0;
                    std::vector<float> ported = dadeplug::epsilonForWalk(x0, x1, walk, dadeplug::vendorCdf(L.data),
                                                                         (double)dadeCfg.ps, &zero);
                    dadeplug::checkEpsPrefix(ported, E.data, zero);
                }
                dadeplug::checkHeldOut(dadeTables, byId, dadeCfg.ps, dadeCfg.deltaD);
            }
        }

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
                if (adsampling && adsCfg.check) {
                    // ads.logic.rotate_once: the queries every search sees are
                    // the ones rotated once above, never rotated again.
                    bool same = ads::checksum(query.get(), nq * d) == adsQueryChecksum;
                    ads::checkLine("ads.logic.rotate_once", adsRotations == 1 && same,
                                   std::format("rotations {}, query buffer unchanged since rotation: {}",
                                               adsRotations, same));
                }
                if (dade && dadeCfg.check) {
                    bool same = ads::checksum(query.get(), nq * d) == dadeQueryChecksum;
                    ads::checkLine("dade.logic.rotate_once", dadeRotations == 1 && same,
                                   std::format("rotations {}, query buffer unchanged since rotation: {}",
                                               dadeRotations, same));
                }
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
                if (dade) {
                    search_time += dadeQueryRotateSec;  // query rotation, charged as DADE-main charges rotation_time
                    if (dadeCfg.check) {
                        dadeplug::checkDco(index, query.get(), nq, k, distances, dadeTables, blockCount,
                                           dadeCfg.deltaD);
                        ads::checkResult(index, query.get(), nq, k, distances, labels, teamSize, "dade");
                        bool cacheKept = !dadeCacheExists ||
                                         std::filesystem::last_write_time(index_path) == dadeCacheTime;
                        ads::checkLine("dade.logic.cache", cacheKept,
                                       std::format("index cache on disk untouched by the rotation: {}", cacheKept));
                    }
                }
                if (adsampling) {
                    search_time += adsQueryRotateSec;  // query rotation, charged as in ADSampling-main
                    if (adsCfg.check) {
                        if (adsCfg.single) {
                            ads::checkDcoSingle(index, query.get(), nq, k, distances, teamSize, blockCount);
                            ads::checkResultSingle(index, query.get(), nq, k, distances, labels, teamSize);
                        } else {
                            ads::checkDco(index, query.get(), nq, k, distances, teamSize, blockCount, adsCfg);
                            ads::checkResult(index, query.get(), nq, k, distances, labels, teamSize);
                        }
                        bool cacheKept = !adsCacheExists ||
                                         std::filesystem::last_write_time(index_path) == adsCacheTime;
                        ads::checkLine("ads.logic.cache", cacheKept,
                                       std::format("index cache on disk untouched by the rotation: {}", cacheKept));
                    }
                }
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
            // harness: one HSTATS/HPRUNE summary on stdout, and the five
            // measurement CSVs appended under --measurements_dir
            printRunStats(index.lastWorkerStats, nq, search_time, recall);
            writeMeasurements(index.lastWorkerStats, index.stalenessSum, index.stalenessMax,
                              index.stalenessCount, index.noBoundCount, variant, teamCount,
                              teamSize, nprobe, k, nq, d, search_time, recall, measurementsDir);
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

                    MPI_Barrier(MPI_COMM_WORLD);
                    if (dade && !dadeSent) {  // --dade: workers wait for this right after their barrier
                        dadeplug::bcastTables(dadeTables, 0);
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