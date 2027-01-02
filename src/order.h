// ============================================================================
// order.h：决定“谁先算哪个 block”，以及“算完发给谁”。
//
// 同一个类用在两个地方：
//   1. team 内部：workerCount = 每个 team 的 worker 数，blockCount = block 数 → 每个 worker 先算哪个 block
//   2. team 之间：workerCount = team 数，blockCount = group 数 → 每个 team 先算哪个 group
//
// 例子：4 个 worker、4 个 block（worker 从 1 开始，block 从 0 开始）
//   worker 1：0 → 1 → 2 → 3
//   worker 2：3 → 0 → 1 → 2
//   worker 3：2 → 3 → 0 → 1
//   worker 4：1 → 2 → 3 → 0
// 每一步大家算的 block 都不同，所以没有人要排队等同一个 block。
// ============================================================================
#ifndef ORDER_H
#define ORDER_H
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <vector>

#include "utils.h"

namespace harmony {

// SearchOrder：保存所有 worker 的次序表和收发关系。
// A class that represents the search order for a certain number of workers and a certain number of blocks
class SearchOrder {

public:

    // workerSearchOrder[i][s] = worker i 的第 s 步算哪个 block（s 从 0 开始）
    // workerSearchOrder[i] represents a vector of block indices
    // Each worker has a list of blocks to process in a specific sequence
    std::vector<std::vector<idx_t>> workerSearchOrder;    // The order of blocks each worker processes sequentially
    
    // searchedWorkerOrder[b] = block b 依次经过哪些 worker。上面的例子里 block 3 是 [2, 3, 4, 1]
    // searchedWorkerOrder stores the sequence of workers processing each block
    std::vector<std::vector<idx_t>> searchedWorkerOrder;  // The order of workers that process each block sequentially

    // sendNextWorker[i][b] = worker i 算完 block b 后发给谁；0 表示自己是最后一个，结果发给 master
    // sendNextWorker[i][j] indicates the next worker to which block j is sent by worker i
    std::vector<std::vector<idx_t>> sendNextWorker;
    
    // recvPrevWorker[i][b] = worker i 从谁那里收 block b；0 表示自己是第一个，不用等
    // recvPrevWorker[i][j] indicates the previous worker from which block j is received by worker i
    std::vector<std::vector<idx_t>> recvPrevWorker;

    size_t workerCount;  // Total number of workers  // worker 的数量（或 team 的数量）
    size_t blockCount;   // Total number of blocks  // block 的数量（或 group 的数量）

    SearchOrder() {}  // 空的构造函数，先占位，之后再赋值

    // 构造函数：直接把四张表都算好。
    //   workerCount   worker 的数量
    //   blockCount    block 的数量
    //   orderOptimize 是否用“错开顺序”（两个用到它的地方都传 true）
    // worker rank starts at 1, block ID starts at 0
    // orderOptimize enables optimization about search order
    SearchOrder(size_t workerCount, size_t blockCount, bool orderOptimize)
        : workerCount(workerCount), blockCount(blockCount) {
        
        // ----- Step 1：准备次序表。多开一格，这样下标可以直接用从 1 开始的 worker 编号 -----
        // Initialize workerSearchOrder with an extra index for easier 1-based indexing
        workerSearchOrder = std::vector<std::vector<idx_t>>(workerCount + 1);
        for (size_t i = 1; i <= workerCount; i++) {
            workerSearchOrder[i] = std::vector<idx_t>(blockCount);
        }

        // ----- Step 2：算出每个 worker 的次序 -----
        // Compute the block processing order for each worker
        if (orderOptimize) {
            size_t gap = (blockCount + workerCount - 1) / workerCount;  // Calculate gap for order optimization  // gap：相邻两个 worker 错开几个 block = blockCount ÷ workerCount，向上取整
            for (size_t i = 1; i <= workerCount; i++) {  // i：worker 编号
                for (size_t block = 0; block < blockCount; block++) {  // block：block 编号
                    size_t order = (block + (gap * (i - 1))) % blockCount;  // Compute the optimized order  // 次序公式：结果 0 = 第 1 步算，1 = 第 2 步算……
                    workerSearchOrder[i][order] = block;  // Assign block to worker's order  // 把 block 放到它的次序上
                }
            }
        } else {
            // 不优化时：每个 worker 只比前一个错开 1 个 block
            // Assign block processing order without optimization
            for (size_t i = 1; i <= workerCount; i++) {
                for (size_t order = i - 1; order < i - 1 + blockCount; order++) {
                    workerSearchOrder[i][order % blockCount] = order - (i - 1);  // Cycle through block IDs
                }
            }
        }

        // ----- Step 3：反过来看，每个 block 依次经过哪些 worker -----
        // Initialize searchedWorkerOrder, representing the sequence of workers for each block
        searchedWorkerOrder = std::vector<std::vector<idx_t>>(blockCount);
        for (size_t i = 0; i < blockCount; i++) {
            searchedWorkerOrder[i] = std::vector<idx_t>();  // Start with an empty vector for each block
        }

        // Populate searchedWorkerOrder based on workerSearchOrder
        for (size_t order = 0; order < blockCount; order++) {  // 按步数从早到晚
            for (size_t rank = 1; rank <= workerCount; rank++) {  // rank：worker 编号
                size_t block = workerSearchOrder[rank][order];  // Get the block ID in the current order  // 这个 worker 在这一步算的 block
                searchedWorkerOrder[block].push_back(rank);  // Add the rank to the block's worker sequence  // 记下：这个 block 又经过了一个 worker
            }
        }

        // ----- Step 4：由经过的顺序，得到“发给谁、从谁收” -----
        // Initialize sendNextWorker and recvPrevWorker for communication between workers
        sendNextWorker = std::vector<std::vector<idx_t>>(workerCount + 1);
        recvPrevWorker = std::vector<std::vector<idx_t>>(workerCount + 1);
        for (size_t i = 1; i <= workerCount; i++) {
            sendNextWorker[i] = std::vector<idx_t>(blockCount, 0);  // Default all to 0
            recvPrevWorker[i] = std::vector<idx_t>(blockCount, 0);  // Default all to 0
        }

        // Determine communication links between workers for each block
        for (size_t block = 0; block < blockCount; block++) {
            for (size_t rankOrder = 0; rankOrder < workerCount - 1; rankOrder++) {  // 看相邻的两个 worker
                size_t senderRank = searchedWorkerOrder[block][rankOrder];  // Worker sending the block  // 前一个 worker：发送方
                size_t recvRank = searchedWorkerOrder[block][rankOrder + 1];  // Worker receiving the block  // 后一个 worker：接收方
                sendNextWorker[senderRank][block] = recvRank;  // Assign the next worker
                recvPrevWorker[recvRank][block] = senderRank;  // Assign the previous worker
            }
        }
    }

    // 查表：worker workerRank 应该从谁那里收 block blockId；返回 0 = 不用收，直接算
    // Retrieve the worker rank from which a block is received
    size_t getRecvPrevWorker(size_t workerRank, size_t blockId) {
        return recvPrevWorker[workerRank][blockId];
    }

    // 查表：worker workerRank 算完 block blockId 后发给谁；返回 0 = 不用再传，把结果发给 master
    // Retrieve the worker rank to which a block should be sent
    size_t getSendNextWorker(size_t workerRank, size_t blockId) {
        return sendNextWorker[workerRank][blockId];
    }

    // 打印四张表，调试用
    // Print the search order and communication information
    void print() {
        std::cout << "Order in which each worker processes blocks" << std::endl;
        for (size_t i = 1; i <= workerCount; i++) {
            printVector(workerSearchOrder[i], BLUE);  // Print block sequence for each worker
        }

        std::cout << "Order in which each block is processed by workers" << std::endl;
        for (size_t i = 0; i < blockCount; i++) {
            printVector(searchedWorkerOrder[i], GREEN);  // Print worker sequence for each block
        }

        std::cout << "For each worker, the worker to send the block to next" << std::endl;
        for (size_t rank = 1; rank <= workerCount; rank++) {
            printVector(sendNextWorker[rank], BLUE);  // Print next worker for each block
        }

        std::cout << "For each worker, the sender from which a block is received" << std::endl;
        for (size_t rank = 1; rank <= workerCount; rank++) {
            printVector(recvPrevWorker[rank], BLUE);  // Print previous worker for each block
        }
    }
};

// ---- 新: --dade-stripe 怎么存放数据（作者的 Harmony 没有） ----
//
// 问题：PCA 旋转后，最前面的维度最重要，先算它们才剪得快。但是 Harmony 里 worker 存的维度是固定的，
// 而每个 block 从不同的 worker 开始，所以很多 block 先算到不重要的维度，剪不掉。
//
// 办法：计算的次序不变，改数据放在哪。设每个 team 有 T 个 worker：
//   1. 每个簇的向量轮流分进 T 个 stripe：第 v 个向量放进 stripe v % T
//   2. 算某个 stripe 时，排第 1 的 worker 存第 1 段 PCA 维度，排第 2 的存第 2 段……
// 例：T = 2（从 1 开始数）
//               worker 1 存       worker 2 存       计算次序
//   stripe 1    第 1 段维度       第 2 段维度       worker 1 → worker 2
//   stripe 2    第 2 段维度       第 1 段维度       worker 2 → worker 1
// 这样每个向量都先算最重要的维度，每个 worker 也都轮到一次排第 1，负载一样。内存和 Harmony 一样多。
//
// 每个 stripe 都要和每个 query block 算一次，所以一个 group 里有 T × B 件事（B = --block）。
// 代码里仍然用 blockId 来编号：blockId = stripe × B + query block（从 0 开始）。
inline bool dadeStripe = false;     // --dade-stripe
inline bool stripeCompact = false;  // --stripe_compact：只传没被剪掉的向量，见 node.cpp 的 searchGroupCompact

// 新: 一个有 L 个向量的簇分成 T 个 stripe：stripe c 有几个向量，从第几个位置开始存（同一个 stripe 的存在一起）
inline size_t stripeSize(size_t L, size_t T, size_t c) { return L / T + (c < L % T ? 1 : 0); }
inline size_t stripeBegin(size_t L, size_t T, size_t c) { return c * (L / T) + std::min(c, L % T); }

// 新: 一个 team 里每个 block 按什么次序经过 worker。
// 用的都是作者的 SearchOrder；stripe 时只是 block 数变成 T × B，这样同一个 stripe 的 B 个 block 次序相同
inline SearchOrder makeBlockOrder(size_t teamSize, size_t queryBlocks) {
    return SearchOrder(teamSize, dadeStripe ? teamSize * queryBlocks : queryBlocks, true);
}

}  // namespace harmony
#endif
