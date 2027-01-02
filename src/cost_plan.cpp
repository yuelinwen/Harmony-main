// 新: 整个文件都是新加的。cost model 的计算部分，说明见 cost_plan.h。次序：
//   measureMachines   测机器的速度（每个进程都参加）
//   playSchedule      按真实的次序把搜索演一遍，得到总时间
//   Index::costPlan   Step 1-6：对每种布局估算时间，选最快的
#include "cost_plan.h"

#include <mpi.h>
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <format>
#include <iostream>
#include <numeric>
#include <random>
#include <string>

#include "Index.h"
#include "heap.hpp"
#include "load_aware.h"
#include "order.h"
#include "utils.h"

namespace harmony {
namespace costplan {

// ---------- 测机器的速度 ----------

double Machines::secondsFor(double m) const {
    if (bytes.empty()) return 0;
    if (m <= bytes.front()) return seconds.front();
    size_t i = 1;
    while (i + 1 < bytes.size() && m > bytes[i]) i++;  // 比测过的最大还大：按最后两个大小的斜率往下算
    return seconds[i - 1] + (m - bytes[i - 1]) * (seconds[i] - seconds[i - 1]) / (bytes[i] - bytes[i - 1]);
}

// 直接向系统要内存，不用 malloc。
// 原因：malloc 释放过 16 MB 的大块以后会改变做法，后面收到的簇用完也不还给系统，每个 worker 会多占很多内存
struct Pages {
    char* data = nullptr;
    size_t size;
    explicit Pages(size_t size) : size(size) {
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::cerr << "--cost_plan: no memory for the speed tests" << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        data = static_cast<char*>(p);
    }
    Pages(const Pages&) = delete;
    ~Pages() { munmap(data, size); }
};

static double threadSeconds() {
    timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

// 这台机器每秒算几维。用搜索时同一个距离函数，只用来比较机器之间的快慢
static double scanSpeed() {
    constexpr size_t kDims = 120, kVectors = ((size_t)256 << 20) / sizeof(float) / kDims;
    Pages pages(kVectors * kDims * sizeof(float));
    float* x = reinterpret_cast<float*>(pages.data);
#pragma omp parallel for
    for (size_t i = 0; i < kVectors * kDims; i++) x[i] = (float)(i * 2654435761u % 1024) / 1024;
    std::vector<double> speed;
    float sum = 0;
    for (int pass = 0; pass < 9; pass++) {
        double spent = 0;
#pragma omp parallel reduction(+ : sum, spent)
        {
            spent -= threadSeconds();
#pragma omp for nowait
            for (size_t v = 1; v < kVectors; v++) sum += calculatedEuclideanDistance(x, x + v * kDims, kDims);
            spent += threadSeconds();
        }
        speed.push_back((double)(kVectors * kDims) / (spent / omp_get_max_threads()));
    }
    volatile float keep = sum;
    (void)keep;
    std::sort(speed.begin(), speed.end());
    return speed[speed.size() / 2];
}

Machines measureMachines(int rank, int workerCount) {
    Machines net;
    MPI_Comm workers;
    MPI_Comm_split(MPI_COMM_WORLD, rank == 0 ? MPI_UNDEFINED : 0, rank, &workers);
    {  // 所有 worker 同时算（和搜索时一样），然后 master 单独算（和下面估算时一样）
        double perDim = 0, all = 0;  // 算一维要几秒：自己的，所有 worker 加起来的
        int threads = rank == 0 ? 0 : omp_get_max_threads();
        if (rank != 0) {
            MPI_Barrier(workers);
            perDim = 1 / scanSpeed();
        }
        MPI_Reduce(&perDim, &all, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&threads, &net.workerThreads, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) net.workerSpeed = workerCount / all / scanSpeed();
    }
    if (workerCount < 2) {
        if (rank != 0) MPI_Comm_free(&workers);
        return net;
    }
    const std::vector<size_t> sizes = {4096, 65536, 1 << 20, 16 << 20};
    Pages out(sizes.back()), in(sizes.back());
    if (rank != 0) {
        std::mt19937_64 gen(rank);
        for (size_t i = 0; i < out.size; i += 8) *reinterpret_cast<uint64_t*>(out.data + i) = gen();
    }
    for (size_t size : sizes) {
        const int rounds = (int)std::clamp((size_t)(64 << 20) / size, (size_t)5, (size_t)500);
        double mine = 0, slowest = 0;
        if (rank != 0) {  // 围成一圈，同时发给下一个、收上一个的，和搜索时一样大家都在发
            const int next = rank % workerCount, prev = (rank + workerCount - 2) % workerCount;  // 在 workers 里的编号，从 0 开始
            for (int r = -1; r < rounds; r++) {  // 第 -1 次用来建立连接，不计时
                if (r == 0) {
                    MPI_Barrier(workers);
                    mine = -MPI_Wtime();
                }
                MPI_Sendrecv(out.data, (int)size, MPI_BYTE, next, 0, in.data, (int)size, MPI_BYTE, prev, 0, workers,
                             MPI_STATUS_IGNORE);
            }
            mine = (mine + MPI_Wtime()) / rounds;
        }
        MPI_Reduce(&mine, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        net.bytes.push_back((double)size);
        net.seconds.push_back(slowest);
    }
    if (rank != 0) MPI_Comm_free(&workers);
    return net;
}

namespace {

// 一种布局和它的估算结果
struct Plan {
    size_t A = 0, B = 0, groups = 0, blocks = 0;  // team 数、每个 team 的 worker 数、group 数、每个 group 的 block 数
    double dims = 0;  // 抽到的 query 一共算了几维
    std::vector<double> alive;  // 算完每一段以后，还剩几个向量没被剪掉
    double dimsPerSecond = 0;  // master 每秒算几维
    double megabytes = 0;  // 所有 worker 之间一共传多少 MB
    size_t largestChain = 0;  // 最大的一个 block 要比较几个向量（stripe 时是其中一个 stripe）
    double comp = 0, comm = 0, imbalance = 0, paper = 0;  // 论文的公式，见 cost_plan.h
    double wait = 0, cost = 0;                            // 我们的公式
    double idle = 0;  // 平均每个 worker 没在计算的时间，对应日志里的 comm_time
};

// 排第 s 的 worker 对一个向量做的事，和 node.cpp 一样。返回 true = 剪掉
struct Step {
    const std::vector<std::vector<ads::Test>>& tests;
    size_t sliceDims;
    bool operator()(float& run, const float* query, const float* codes, size_t s, float r, size_t& dims) const {
        if (!tests.empty())
            return ads::scanSlice(run, query, codes, tests[s], sliceDims, r, dims, calculatedEuclideanDistance);
        run += calculatedEuclideanDistance(query, codes, sliceDims);
        dims += sliceDims;
        return run > r;
    }
};

// 抽到的 query 的统计，按"第几个搜的 team"（和 block）分开：算了几维，每一段之后还剩几个向量
struct Cell {
    double candidates = 0;
    std::vector<double> dims, out;
    // perTeam[team][第几个抽到的 query][第几段] = 算了几维。一个 query 在不同 team 的向量数可能差很多
    std::vector<std::vector<std::vector<double>>> perTeam;

    // 一个 block 有 n 个 query，平均分给所有线程，要等最慢的线程。
    // 返回：最慢的线程 ÷ 平均的线程。做法：从抽到的 query 里随机凑出 200 个 block，取平均
    double slowestThread(size_t team, size_t s, size_t n, size_t threads, std::mt19937& gen) const {
        const std::vector<std::vector<double>>& each = perTeam[team];
        if (each.size() < 2 || threads < 2) return 1;
        double slowest = 0, sum = 0;
        for (int draw = 0; draw < 200; draw++) {
            double most = 0;
            for (size_t t = 0; t < threads; t++) {
                double piece = 0;
                for (size_t i = 0; i < n / threads + (t < n % threads ? 1 : 0); i++) piece += each[gen() % each.size()][s];
                most = std::max(most, piece);
                sum += piece;
            }
            slowest += most;
        }
        return sum > 0 ? slowest * (double)threads / sum : 1;
    }
};

// ---------- 把搜索演一遍，算出等待时间 ----------

// 一种布局里所有 worker 要做的事。team、worker、group、block 在这里都从 0 开始数
struct Schedule {
    size_t A, B, G, V;  // team 数、每个 team 的 worker 数、group 数、每个 group 的 block 数
    SearchOrder teams, blocks;  // group 按什么次序经过 team，block 按什么次序经过 worker
    bool arrivedFirst;  // compact：已经传到的 block 先算，自己排第 1 的 block 后算
    bool blockSend;                       // 发完才能算下一个
    std::vector<double> seconds, bytes;  // seconds：每件事要算几秒；bytes：算完后要传多少
    // team a、group g、block j、排第 s 的 worker，在 seconds 和 bytes 里的位置
    size_t at(size_t a, size_t g, size_t j, size_t s) const { return ((a * G + g) * V + j) * B + s; }
};

struct Timeline {
    double end = 0;  // 最后一个 worker 做完的时间
    std::vector<double> busy, done;  // 每个 worker：一共算了几秒、什么时候做完
};

// 每次循环：Step 1 让能开始算的 worker 都开始；Step 2 把时间推进到下一件事结束（算完一个 block 或传完一个消息）
Timeline playSchedule(const Schedule& p, const Machines& net) {
    constexpr double kEager = 65536;  // 不超过 64 KB 的消息，不用等对方也能传（Open MPI 的 btl_tcp_eager_limit）
    constexpr double kNever = std::numeric_limits<double>::infinity(), kTiny = 1e-12;
    struct Message {
        size_t from, to, key;
        double left;  // 还要传几秒（网络空着的时候）
        bool eager;
    };
    struct Worker {
        size_t round = 0, left = 0;  // round：第几轮；left：这个 group 还剩几个 block
        long last = -1;  // 上一个算的 block。Harmony 从它后面接着找
        std::vector<char> todo;           // 哪些 block 还没算
        bool inGroup = false, finished = false, holds = false;  // holds：--blockSend，在等消息发完
        double until = kNever;  // 算到什么时候；kNever = 现在没在算
        size_t g = 0, j = 0, s = 0;  // 正在算的 group、block，和自己排第几
        size_t sending = 0;  // 还没发完的消息数
    };
    const size_t W = p.A * p.B;
    std::vector<size_t> position(p.V * p.B);  // 每个 block 里，每个 worker 排第几
    for (size_t j = 0; j < p.V; j++)
        for (size_t s = 0; s < p.B; s++) position[j * p.B + p.blocks.searchedWorkerOrder[j][s] - 1] = s;
    std::vector<size_t> open(p.A * p.G, p.V);  // 每个 team 的每个 group 还有几个 block 没算完
    std::vector<char> here(p.A * p.G * p.V * p.B, 0);  // 这个 block 传到排第 s 的 worker 了没有
    std::vector<Worker> workers(W);
    std::vector<Message> messages;
    Timeline t;
    t.busy.assign(W, 0);
    t.done.assign(W, 0);
    double now = 0;

    auto groupReady = [&](size_t a, size_t g) {  // 前一个 team 搜完这个 group 了没有
        const auto& chain = p.teams.searchedWorkerOrder[g];
        const size_t i = std::find(chain.begin(), chain.end(), (idx_t)a + 1) - chain.begin();
        return i == 0 || open[(chain[i - 1] - 1) * p.G + g] == 0;
    };
    // worker 接下来算哪个 block，-1 = 没有能算的
    auto nextBlock = [&](const Worker& w, size_t a, size_t i) -> long {
        long first = -1, later = -1, own = -1;
        for (size_t j = 0; j < p.V; j++) {
            if (!w.todo[j]) continue;
            const size_t s = position[j * p.B + i];
            if (s > 0 && !here[p.at(a, w.g, j, s)]) continue;
            if (s == 0 && own < 0) own = (long)j;
            if (s == 0 && p.arrivedFirst) continue;
            if (first < 0) first = (long)j;
            if (later < 0 && (long)j > w.last) later = (long)j;
        }
        if (p.arrivedFirst) return first >= 0 ? first : own;
        return later >= 0 ? later : first;
    };

    size_t finished = 0;
    while (true) {
        for (size_t n = 0; n < W; n++) {  // Step 1：能开始算的都开始
            Worker& w = workers[n];
            const size_t a = n / p.B, i = n % p.B;
            if (w.finished || w.until != kNever) continue;
            if (w.holds && w.sending > 0) continue;
            w.holds = false;
            if (w.inGroup && w.left == 0 && w.sending == 0) {
                w.inGroup = false;
                w.round++;
            }
            if (!w.inGroup) {
                if (w.round == p.G) {
                    w.finished = true;
                    t.done[n] = now;
                    finished++;
                    continue;
                }
                const size_t g = p.teams.workerSearchOrder[a + 1][w.round];
                if (!groupReady(a, g)) continue;
                w.inGroup = true;
                w.g = g;
                w.left = p.V;
                w.last = -1;
                w.todo.assign(p.V, 1);
            }
            const long j = w.left > 0 ? nextBlock(w, a, i) : -1;
            if (j < 0) continue;
            w.j = (size_t)j;
            w.s = position[w.j * p.B + i];
            w.todo[w.j] = 0;
            w.left--;
            w.last = j;
            const double seconds = p.seconds[p.at(a, w.g, w.j, w.s)];
            w.until = now + seconds;
            t.busy[n] += seconds;
        }
        if (finished == W) break;

        // Step 2：推进到下一件事结束。同时传几个消息时，它们平分网速
        std::vector<size_t> out(W, 0), in(W, 0);
        // 大消息只有在两边都没在计算时才往前传
        auto moves = [&](const Message& m) {
            return m.eager || (workers[m.from].until == kNever && workers[m.to].until == kNever);
        };
        for (const Message& m : messages)
            if (moves(m)) out[m.from]++, in[m.to]++;
        double step = kNever;
        for (const Worker& w : workers) step = std::min(step, w.until - now);
        for (const Message& m : messages)
            if (moves(m)) step = std::min(step, m.left * (double)std::max(out[m.from], in[m.to]));
        if (step == kNever) break;  // 不会发生：没人在算时，所有消息都会往前传
        for (Message& m : messages)
            if (moves(m)) m.left -= step / (double)std::max(out[m.from], in[m.to]);
        now += step;
        std::erase_if(messages, [&](const Message& m) {
            if (m.left > kTiny) return false;
            here[m.key] = 1;
            workers[m.from].sending--;
            return true;
        });
        for (size_t n = 0; n < W; n++) {
            Worker& w = workers[n];
            if (w.until > now + kTiny) continue;
            const size_t a = n / p.B;
            w.until = kNever;
            if (w.s + 1 == p.B) {
                open[a * p.G + w.g]--;
                continue;
            }
            const double bytes = p.bytes[p.at(a, w.g, w.j, w.s)];
            messages.push_back({n, a * p.B + p.blocks.searchedWorkerOrder[w.j][w.s + 1] - 1,
                                p.at(a, w.g, w.j, w.s + 1), net.secondsFor(bytes), bytes <= kEager});
            w.sending++;
            w.holds = p.blockSend;
        }
    }
    t.end = now;
    return t;
}

}  // namespace
}  // namespace costplan

costplan::Layout Index::costPlan(const costplan::Request& req, Param* param) {
    using namespace costplan;
    Stopwatch total;
    const size_t W = req.workerCount, nq = req.nq, k = req.k;

    // 这些数 preSearch 会再设一次
    this->param = param;
    this->workerCount = W;
    this->warmUpSearchList = req.warmUpSearchList;
    this->warmUpSearchListSize = req.warmUpSearchListSize;
    findNearNprobeOfCentroidIds(nq, req.queries);  // 每个 query 搜哪些簇。正式搜索时会再找一次

    // ---------- Step 1：随机抽 query，算出它们一开始的阈值 ----------
    std::vector<size_t> all(nq), ids;
    std::iota(all.begin(), all.end(), 0);
    std::mt19937 gen(req.seed);
    std::sample(all.begin(), all.end(), std::back_inserter(ids), req.sample, gen);
    const size_t S = ids.size();
    std::vector<float> query(S * d), warm(S);
    std::vector<idx_t> probed(S * nprobe);
    for (size_t i = 0; i < S; i++) {
        std::copy_n(req.queries + ids[i] * d, d, query.data() + i * d);
        std::copy_n(listidqueries.get() + ids[i] * nprobe, nprobe, probed.data() + i * nprobe);
    }
    {
        std::vector<float> dis(S * k);
        std::vector<idx_t> idx(S * k);
        init_result(METRIC_L2, S * k, dis.data(), idx.data());
        warmUpSearch(S, query.data(), k, dis.data(), idx.data(), probed.data());
        for (size_t i = 0; i < S; i++) warm[i] = dis[i * k];
    }
    double sampled = 0, candidates = 0;  // 要比较几个向量：抽到的 query，全部 query
    for (size_t i = 0; i < S * nprobe; i++) sampled += lists[probed[i]].get_list_size();
    for (size_t i = 0; i < nq * nprobe; i++) candidates += lists[listidqueries[i]].get_list_size();

    // ---------- Step 2：准备测速用的簇：从抽到的 query 要搜的簇里随机选，最多 512 MB ----------
    std::vector<size_t> stored;
    std::vector<idx_t> storedAt(nlist, -1);  // 这个簇的第一个向量放在第几个位置
    std::vector<size_t> readBy(nlist, 0);  // 由哪个抽到的 query 来算这个簇
    size_t storedVectors = 0;
    {
        std::vector<idx_t> distinct = probed;
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        std::shuffle(distinct.begin(), distinct.end(), gen);
        for (idx_t l : distinct) {
            const size_t L = lists[l].get_list_size();
            if (storedVectors > 0 && (storedVectors + L) * d * sizeof(float) > ((size_t)512 << 20)) break;
            storedAt[l] = (idx_t)storedVectors;
            stored.push_back(l);
            storedVectors += L;
        }
        std::vector<size_t> met(nlist, 0);
        for (size_t x = 0; x < S * nprobe; x++)  // 搜这个簇的每个 query，被选中的机会一样
            if (gen() % ++met[probed[x]] == 0) readBy[probed[x]] = x / nprobe;
    }

    // ---------- Step 3：对每种布局估算。A = team 数 ----------
    std::vector<Plan> plans;
    std::vector<Schedule> schedules;
    for (size_t A = 1; A <= W; A++) {
        if (W % A != 0) continue;
        Plan p;
        p.A = A;
        p.B = W / A;
        const bool current = A == req.teamCount;
        p.groups = current ? req.groupCount : A;  // 一般的设法：group 数 = team 数，block 数 = worker 数
        p.blocks = current ? req.blockCount : p.B;
        if (req.stripe && p.B < 2) continue;  // 只有 1 个 worker 就没有 stripe
        if (d % p.B != 0 || p.blocks == 0 || nq % (p.groups * p.blocks) != 0) {  // 维度或 query 不能平均分
            std::cout << std::format("cost_plan: {}x{} left out ({} dims and {} queries do not fit it)", A, p.B, d, nq)
                      << std::endl;
            continue;
        }
        if (A > (size_t)omp_get_max_threads()) {  // master 每个 team 要用一个线程收结果，不够时搜索会卡住
            std::cout << std::format("cost_plan: {}x{} left out (the master needs {} threads)", A, p.B, A) << std::endl;
            continue;
        }
        const size_t B = p.B, sliceDims = d / B, groupSize = nq / p.groups, blockSize = groupSize / p.blocks;
        const std::vector<std::vector<ads::Test>> tests =
            req.tests ? req.tests(B) : std::vector<std::vector<ads::Test>>();
        const Step step{tests, sliceDims};
        const SearchOrder teamOrder(A, p.groups, true), sliceOrder(B, p.blocks, true);
        const std::vector<int> listTeam = req.partition ? req.partition(A) : loadaware::contiguous(nlist, A);
        auto teamOf = [&](size_t list) { return (size_t)listTeam[list] - 1; };
        std::vector<size_t> place(nq);  // 每个 query 排在第几行
        std::iota(place.begin(), place.end(), 0);
        if (req.route) {
            std::vector<size_t> firstTeam;
            for (const auto& chain : teamOrder.searchedWorkerOrder) firstTeam.push_back((size_t)chain[0]);
            const std::vector<size_t> row = loadaware::route(listidqueries.get(), nq, nprobe, listTeam, firstTeam);
            for (size_t i = 0; i < nq; i++) place[row[i]] = i;
        }
        auto groupOf = [&](size_t q) { return std::min(place[q] / groupSize, p.groups - 1); };
        auto blockOf = [&](size_t q) { return std::min((place[q] % groupSize) / blockSize, p.blocks - 1); };
        // 排第 s 的 worker 算的是第几段维度
        auto sliceAt = [&](size_t q, size_t s) -> size_t {
            if (req.stripe) return s;
            return (size_t)sliceOrder.searchedWorkerOrder[blockOf(q)][s] - 1;
        };

        // ---------- Step 3.1：剪掉多少。抽到的 query 一个 team 一个 team 地搜 ----------
        // 越后面的 team 阈值越小，所以按"第几个搜的 team"分开统计。
        // 原来的 Harmony 每个 block 从不同的维度开始，所以还要按 block 分开
        const size_t starts = req.stripe ? 1 : p.blocks;
        auto startOf = [&](size_t q) {
            return req.stripe ? 0 : blockOf(q);
        };
        std::vector<Cell> cells(A * starts, Cell{0, std::vector<double>(B, 0), std::vector<double>(B, 0),
                                                     std::vector<std::vector<std::vector<double>>>(A)});
        p.alive.assign(B, 0);
        double dimsAll = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : dimsAll)
        for (size_t i = 0; i < S; i++) {
            const float* q = query.data() + i * d;
            std::vector<float> top(k, std::numeric_limits<float>::max());
            std::vector<idx_t> topIds(k, -1);
            std::vector<size_t> slice(B);
            for (size_t s = 0; s < B; s++) slice[s] = sliceAt(ids[i], s) * sliceDims;
            float r = warm[i];
            for (size_t turn = 0; turn < A; turn++) {
                const idx_t team = teamOrder.searchedWorkerOrder[groupOf(ids[i])][turn];
                std::vector<size_t> dims(B, 0), alive(B, 0);
                size_t seen = 0;
                for (size_t n = 0; n < nprobe; n++) {
                    const size_t l = probed[i * nprobe + n], L = lists[l].get_list_size();
                    if (teamOf(l) != (size_t)team - 1) continue;
                    const float* codes = lists[l].get_candidate_codes();
                    seen += L;
                    for (size_t v = 0; v < L; v++) {
                        float run = 0;
                        size_t s = 0;
                        while (s < B && !step(run, q + slice[s], codes + v * d + slice[s], s, r, dims[s])) alive[s++]++;
                        if (s == B && run < top[0]) heap_replace_top<METRIC_L2>(k, top.data(), topIds.data(), run, 0);
                    }
                }
                r = top[0];  // master 发给下一个 team 的阈值。还没找够 k 个时，没有阈值
                Cell& cell = cells[turn * starts + startOf(ids[i])];
#pragma omp critical(costplan)
                {
                    cell.candidates += (double)seen;
                    cell.perTeam[team - 1].emplace_back(dims.begin(), dims.end());
                    for (size_t s = 0; s < B; s++) {
                        cell.dims[s] += (double)dims[s];
                        cell.out[s] += (double)alive[s];
                        p.alive[s] += (double)alive[s];
                    }
                }
                for (size_t x : dims) dimsAll += (double)x;
            }
        }
        p.dims = dimsAll;

        // ---------- Step 3.2：计算多快。像 worker 一样把维度切成段存放，一段一段地算 ----------
        {
            std::vector<std::unique_ptr<float[]>> codes(B);
            for (size_t s = 0; s < B; s++) {
                codes[s] = std::make_unique_for_overwrite<float[]>(storedVectors * sliceDims);
#pragma omp parallel for schedule(dynamic)
                for (size_t j = 0; j < stored.size(); j++) {
                    const float* from = lists[stored[j]].get_candidate_codes() + s * sliceDims;
                    float* to = codes[s].get() + (size_t)storedAt[stored[j]] * sliceDims;
                    for (size_t v = 0; v < lists[stored[j]].get_list_size(); v++)
                        std::copy_n(from + v * d, sliceDims, to + v * sliceDims);
                }
            }
            // 每个 query：要比较哪些向量（vec），哪些还没被剪掉（pos），距离之和（run）。
            // 每个簇只给一个 query 算。因为 worker 上两次读同一个簇之间隔了很多别的簇，缓存里早就没有了，这里也不能读两次
            std::vector<std::vector<uint32_t>> vec(S), pos(S);
            std::vector<std::vector<float>> run(S);
            std::vector<size_t> count(S);
            for (size_t l : stored) {
                const size_t i = readBy[l];
                for (size_t v = 0; v < lists[l].get_list_size(); v++) vec[i].push_back((uint32_t)(storedAt[l] + v));
            }
            for (size_t i = 0; i < S; i++) {
                pos[i].resize(vec[i].size());
                run[i].resize(vec[i].size());
            }
            // 量的是每个线程真正在算的时间（spent）。query 很少，启动线程的时间可能比计算还长，不能算进去
            std::vector<double> speed;
            for (int pass = 0; pass < 5; pass++) {
                float sum = 0;  // 先把所有数据读一遍，这样每次测的时候缓存里都没有上次留下的
                for (size_t s = 0; s < B; s++) {
#pragma omp parallel for reduction(+ : sum)
                    for (size_t x = 0; x < storedVectors * sliceDims; x += 16) sum += codes[s][x];
                }
                volatile float keep = sum;
                (void)keep;
                for (size_t i = 0; i < S; i++) {
                    count[i] = vec[i].size();
                    std::iota(pos[i].begin(), pos[i].end(), 0);
                    std::fill(run[i].begin(), run[i].end(), 0.0f);
                }
                double done = 0, spent = 0;
                for (size_t s = 0; s < B; s++) {
#pragma omp parallel for schedule(dynamic) reduction(+ : done, spent)
                    for (size_t i = 0; i < S; i++) {
                        spent -= threadSeconds();
                        const size_t slice = sliceAt(ids[i], s);
                        const float *q = query.data() + i * d + slice * sliceDims, *c = codes[slice].get();
                        size_t dims = 0;
                        if (req.compact) {  // compact：只有没被剪掉的向量
                            size_t out = 0;
                            for (size_t j = 0; j < count[i]; j++) {
                                float x = run[i][j];
                                const uint32_t at = pos[i][j];
                                if (step(x, q, c + (size_t)vec[i][at] * sliceDims, s, warm[i], dims)) continue;
                                pos[i][out] = at;
                                run[i][out++] = x;
                            }
                            count[i] = out;
                        } else {  // 不是 compact：每个向量都有一个位置，剪掉的是 -1
                            for (size_t j = 0; j < vec[i].size(); j++) {
                                float x = run[i][j];
                                if (x < 0) continue;
                                run[i][j] = step(x, q, c + (size_t)vec[i][j] * sliceDims, s, warm[i], dims) ? -1.0f : x;
                            }
                        }
                        done += (double)dims;
                        spent += threadSeconds();
                    }
                }
                speed.push_back(done / (spent / omp_get_max_threads()));
            }
            std::sort(speed.begin(), speed.end());
            p.dimsPerSecond = speed[speed.size() / 2];
        }

        // ---------- Step 3.3：算出每个 worker 每件事要算几维、传多少 ----------
        // 一件事 = 一个 query block 和一个 team 的簇（stripe 时是其中一个 stripe）。要经过 B 个 worker，传 B - 1 次
        const SearchOrder blockOrder = makeBlockOrder(B, p.blocks);
        const size_t stripes = req.stripe ? B : 1, V = stripes * p.blocks;
        Schedule plan{A, B, p.groups, V, teamOrder, blockOrder, req.compact, req.blockSend && !req.compact, {}, {}};
        plan.seconds.assign(A * p.groups * V * B, 0);
        plan.bytes.assign(A * p.groups * V * B, 0);
        std::vector<double> perChain(A * p.groups * p.blocks, 0);  // 要比较几个向量，这个数对全部 query 都是准的
        for (size_t x = 0; x < nq * nprobe; x++) {
            const size_t q = x / nprobe, l = listidqueries[x];
            perChain[(teamOf(l) * p.groups + groupOf(q)) * p.blocks + blockOf(q)] += (double)lists[l].get_list_size() / stripes;
        }
        p.largestChain = (size_t)std::ceil(*std::max_element(perChain.begin(), perChain.end()));
        if (req.stripe) p.largestChain += blockSize * nprobe;  // 同一个簇的 stripe，向量数最多差 1
        Cell every{0, std::vector<double>(B, 0), std::vector<double>(B, 0),
                   std::vector<std::vector<std::vector<double>>>(A)};
        for (const Cell& c : cells) {
            every.candidates += c.candidates;
            for (size_t s = 0; s < B; s++) every.dims[s] += c.dims[s], every.out[s] += c.out[s];
            for (size_t a = 0; a < A; a++)
                every.perTeam[a].insert(every.perTeam[a].end(), c.perTeam[a].begin(), c.perTeam[a].end());
        }
        auto cellAt = [&](size_t turn, size_t start) -> const Cell& {
            const Cell& c = cells[turn * starts + start];
            return c.candidates > 0 ? c : every;  // 没有抽到这种情况的 query，就用全部的平均
        };
        for (size_t g = 0; g < p.groups; g++) {
            const auto& turns = teamOrder.searchedWorkerOrder[g];
            for (size_t turn = 0; turn < A; turn++) {
                const size_t a = turns[turn] - 1;
                // 平均每个向量算几维，再乘最慢的线程的倍数
                std::vector<double> pace(starts * B);
                for (size_t start = 0; start < starts; start++) {
                    const Cell& c = cellAt(turn, start);
                    for (size_t s = 0; s < B; s++)
                        pace[start * B + s] =
                            c.dims[s] / c.candidates *
                            c.slowestThread(a, s, blockSize, (size_t)req.machines.workerThreads, gen);
                }
                for (size_t j = 0; j < V; j++) {
                    const double n = perChain[(a * p.groups + g) * p.blocks + j % p.blocks];
                    const size_t start = req.stripe ? 0 : j;
                    const Cell& c = cellAt(turn, start);
                    for (size_t s = 0; s < B; s++) {
                        plan.seconds[plan.at(a, g, j, s)] = n * pace[start * B + s];
                        if (s + 1 == B) continue;
                        double words = n;
                        if (req.compact) words = std::min(words, (double)blockSize + 2 * n * c.out[s] / c.candidates);
                        plan.bytes[plan.at(a, g, j, s)] = words * 4;
                        p.megabytes += words * 4 / 1e6;
                        p.comm += req.machines.secondsFor(words * 4) / W;
                    }
                }
            }
        }
        plans.push_back(p);
        schedules.push_back(std::move(plan));
    }

    // ---------- Step 4：换算成秒，把每种布局演一遍 ----------
    // 所有布局用同一个速度（取平均）：同样算一维，快慢的差别主要是测量误差
    double perDim = 0;
    for (const Plan& p : plans) perDim += 1 / p.dimsPerSecond / plans.size() / req.machines.workerSpeed;
    for (size_t i = 0; i < plans.size(); i++) {
        Plan& p = plans[i];
        for (double& x : schedules[i].seconds) x *= perDim;  // 前面存的是维数，这里变成秒
        const Timeline t = playSchedule(schedules[i], req.machines);
        for (double x : t.busy) p.comp += x / W;
        for (double x : t.busy) p.imbalance += (x - p.comp) * (x - p.comp) / W;
        p.imbalance = std::sqrt(p.imbalance);
        p.paper = p.comp + p.comm + req.alpha * p.imbalance;
        for (size_t w = 0; w < W; w++) p.idle += (t.done[w] - t.busy[w]) / W;
        p.cost = t.end;
        p.wait = std::max(0.0, p.cost - p.comp - p.comm);  // 小消息可以边算边传，这时会小于 0
    }

    // ---------- Step 5：打印每种布局的估算，选最快的 ----------
    std::string net;
    for (size_t i = 0; i < req.machines.bytes.size(); i++)
        net += std::format("{}{:.0f} KB: {:.0f}", i ? ", " : "", req.machines.bytes[i] / 1024,
                           req.machines.bytes[i] / req.machines.seconds[i] / 1e6);
    std::cout << std::format("cost_plan: {} of {} queries sampled (seed {}), {:.0f} candidates per query; speed measured "
                             "on {} vectors; a worker computes {:.2f} times as fast as the master, {:.2f} billion "
                             "dims/s, and has {} threads; "
                             "MB/s per worker with all sending, by message size: {}",
                             S, nq, req.seed, candidates / nq, storedVectors, req.machines.workerSpeed,
                             plans.empty() ? 0 : 1e-9 / perDim, req.machines.workerThreads, net.empty() ? "-" : net)
              << std::endl;
    const Plan *best = nullptr, *bestPaper = nullptr;
    for (const Plan& p : plans) {
        if (best == nullptr || p.cost < best->cost) best = &p;
        if (bestPaper == nullptr || p.paper < bestPaper->paper) bestPaper = &p;
    }
    for (const Plan& p : plans) {
        std::string alive;
        for (size_t s = 0; s < p.B; s++) alive += std::format("{}{:.5f}", s ? "/" : "", p.alive[s] / sampled);
        std::cout << std::format("HCOST layout={}x{} group={} block={} cost={:.4f} comp={:.4f} comm={:.4f} wait={:.4f} "
                                 "idle={:.4f} paper={:.4f} imbalance={:.4f} alpha={} dims_per_cand={:.2f} "
                                 "gdims_per_s={:.3f} fwd_mb={:.2f} alive={}{}",
                                 p.A, p.B, p.groups, p.blocks, p.cost, p.comp, p.comm, p.wait, p.idle, p.paper,
                                 p.imbalance, req.alpha,
                                 p.dims / sampled, p.dimsPerSecond / 1e9, p.megabytes, alive,
                                 (req.choose ? &p == best : p.A == req.teamCount) ? " (this run)" : "")
                  << std::endl;
    }
    if (best == nullptr) return {};
    std::cout << std::format("cost_plan: cheapest {}x{}, by the paper's cost {}x{}; this run {} {}x{}; estimate took "
                             "{:.2f}s",
                             best->A, best->B, bestPaper->A, bestPaper->B, req.choose ? "takes" : "keeps",
                             req.choose ? best->A : req.teamCount, req.choose ? best->B : W / req.teamCount,
                             total.elapsedSeconds())
              << std::endl;

    Layout layout{best->A, best->groups, best->blocks, 0};
    // ---------- Step 6：最快的布局要留多少内存 ----------
    // worker 会检查三样东西放不放得下：全部 query、它们的 top-k（stripe 时每个 stripe 一份）、一个 block 的距离
    const size_t results = (req.stripe ? std::max(nq, best->B * (nq / best->groups)) : nq) * k;
    layout.presumeNq = std::max(nq, (results + presumeK - 1) / presumeK);
    size_t nb = 0;
    for (size_t l = 0; l < nlist; l++) nb += lists[l].get_list_size();
    const size_t share = (best->largestChain * nlist + nb * nprobe - 1) / (nb * nprobe);
    const size_t chains = best->blocks * (req.stripe ? best->B : 1) * best->groups;
    layout.presumeNq = std::max(layout.presumeNq, (share * chains + 1) / 2);
    return layout;
}

}  // namespace harmony
