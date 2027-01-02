#pragma once
// 新: 整个文件都是新加的。cost model：搜索前估算每种布局要多少时间，选最快的（论文 4.2.1 节）。作者的代码没有实现这部分。
//
// 布局 A x B = A 个 team，每个 team B 个 worker。例如 8 个 worker 有 1x8、2x4、4x2、8x1 四种。
//   --cost-model   搜索用估算最快的布局，不用再写 --team / --group / --block
//   --cost_plan    只打印每种布局的估算，搜索仍用命令行给的布局（用来检查估得准不准）
//
// 论文的公式（只打印出来做对比，不用它选）：
//   paper = comp + comm + alpha × I
//     comp   平均每个 worker 计算几秒
//     comm   平均每个 worker 把结果传给下一个 worker 要几秒
//     I      每个 worker 计算时间的标准差，表示忙得均不均匀
//   论文把所有 block 加起来；我们再除以 worker 数，这样就是"一个 worker 几秒"，哪种布局更快不受影响。
//
// 我们用来选布局的公式，比论文多了等待时间（论文没有）：
//   cost = comp + comm + wait
//     wait   worker 没事可做的时间：block 还没传到、前一个 team 还没搜完这个 group、或者自己已经做完了。
//            忙得不均匀也会变成等待，所以不再加 alpha × I
//   wait 不能直接用公式算，要按真实的次序把整个搜索"演"一遍（cost_plan.cpp 的 playSchedule）。
//   其中最重要的一条规则：Open MPI 没有专门的线程负责传数据，所以大消息（超过 64 KB）只有在
//   发送方和接收方都没在计算时才会往前传。
//
// 需要的数字都在搜索前现场得到，不用以前的实验结果：
//   要比较几个向量   每个 query 搜哪 nprobe 个簇是知道的，直接数
//   剪掉多少         随机抽 --cost_plan_sample 个 query，在 master 上真的搜一遍，阈值、剪枝方法、次序都和正式搜索一样。
//                    （论文的公式没有算剪枝）
//   计算多快         用抽到的 query 在 master 上计时，再乘 worker 和 master 的速度之比；
//                    一个 block 要等最慢的线程，这也从抽到的 query 里估
//   传输多快         所有 worker 同时互相发随机数据，测几种消息大小
// 没有算进去的：把 query 发给 worker，和把 top-k 发回 master。

#include <cstddef>
#include <functional>
#include <vector>

#include "adsampling.h"

namespace harmony {
namespace costplan {

// 机器的速度，搜索前测一次
struct Machines {
    // 所有 worker 同时收发时，传 bytes[i] 大小的消息要 seconds[i] 秒。只有 1 个 worker 时是空的（不用传）
    std::vector<double> bytes, seconds;
    double secondsFor(double messageBytes) const;  // 传任意大小的消息要几秒，在测过的大小之间按比例算
    double workerSpeed = 1;                        // 平均一个 worker 的计算速度，master 是 1
    int workerThreads = 1;                         // 一个 worker 有几个线程
};

// 测机器的速度。每个进程都要调用一次，结果只在 master 上有用
Machines measureMachines(int rank, int workerCount);

// 估算需要知道的事，由 query.cpp 填好
struct Request {
    size_t nq = 0, k = 0;
    const float* queries = nullptr;
    size_t workerCount = 0;
    size_t teamCount = 0, groupCount = 0, blockCount = 0;  // --cost_plan：命令行给的布局。--cost-model 时是 0
    bool choose = false;                                   // --cost-model：搜索用估算最快的布局
    size_t warmUpSearchList = 0, warmUpSearchListSize = 0;
    size_t sample = 100;     // --cost_plan_sample：抽几个 query
    unsigned seed = 0;       // --cost_plan_seed：抽 query 的随机种子
    double alpha = 1.0;      // --cost_plan_alpha：论文公式里的 alpha
    bool stripe = false;     // --dade-stripe：每个向量都从第 1 段维度算起
    bool compact = false;    // --stripe_compact：只传没被剪掉的向量
    bool blockSend = false;  // --blockSend：发完一个 block 才能算下一个
    // tests(B)[s]：维度切成 B 段时，排第 s 的 worker 的判断点（adsampling.h）。
    // 没有设 = 原来的 Harmony，每段算完才和阈值比一次
    std::function<std::vector<std::vector<ads::Test>>(size_t)> tests;
    // --load-aware：partition(A) = 有 A 个 team 时，每个簇属于哪个 team。没有设 = 作者按编号分
    std::function<std::vector<int>(size_t)> partition;
    bool route = false;  // --load_route
    Machines machines;
};

// 估算的结果：最快的布局
struct Layout {
    size_t teamCount = 0, groupCount = 0, blockCount = 0;  // 都是 0 = 没有一种布局能用
    size_t presumeNq = 0;                                  // 这种布局至少要按几个 query 留内存（--presume_nq）
};

}  // namespace costplan
}  // namespace harmony
