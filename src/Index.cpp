// ============================================================================
// Index.cpp：Index 类的实现，包括建索引，以及 master 这一边的搜索。
//
// 建索引（由 query.cpp 的 Step 12 调用）：
//   train()  k-means 聚类，得到 nlist 个簇中心
//   add()    把每个向量放进离它最近的簇
//
// 混合切（Harmony 的主要方法）里 master 的步骤，和 node.cpp 里 worker 的 Step W1~W5 对应：
//   Step M1  preSearch()            把向量分发给每个 worker           → worker 的 W1
//   Step M2  search_group_master()  给每个 query 找最近的 nprobe 个簇
//   Step M3                         广播 query 和要搜的簇             → worker 的 W2
//   Step M4                         算每个 query 要比较几个向量并发送  → worker 的 W2
//   Step M5                         预热，得到初始阈值并广播          → worker 的 W3.1
//   Step M6                         收结果，把更新后的阈值发给下一个 team ← W5.4，→ W3.2
//   Step M7                         把 top-k 从近到远排好
// ============================================================================
#include "Index.h"

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <omp.h>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <memory>
#include <vector>

#include "IVF.h"  // IVF：一个簇
#include "IVFScan.hpp"  // 在一个簇里逐个算距离
#include "adsampling.h"  // 新: 旋转向量要用
#include "heap.hpp"  // 堆：保存 top-k

#define SUB_LIST_SIZE 8ul  // 子索引里平均每个簇放 8 个向量（Tribase 留下的）
#define IP_SUB_RATIO 1.5  // 内积子索引多搜 1.5 倍的簇（Tribase 留下的）
#define RECALL_TEST_RATIO 0.1  // 抽 10% 的向量测子索引的召回率（Tribase 留下的）
// #define SUB_STATS

namespace harmony {

// 构造函数：记下参数，分配簇和簇中心的空间。每个参数的意思见 Index.h。
Index::Index(size_t d, size_t nlist, size_t nprobe, MetricType metric, OptLevel opt_level, size_t sub_k,
             size_t sub_nlist, size_t sub_nprobe, bool verbose, EdgeDevice edge_device_enabled)
    : d(d),
      nlist(nlist),
      nprobe(nprobe),
      metric(metric),
      opt_level(opt_level),
      sub_k(sub_k),
      sub_nlist(sub_nlist),
      sub_nprobe(sub_nprobe),
      verbose(verbose),
      edge_device_enabled(edge_device_enabled) {
    // nlist clusters, IVF represents all points in a cluster
    lists = std::make_unique<IVF[]>(nlist);
    // code is a vector, nlist vectors each with d dimensions
    centroid_codes = std::make_unique<float[]>(nlist * d);
    centroid_ids = std::make_unique<idx_t[]>(nlist);
    // Initialize centroid_ids as 0 to nlist-1
    std::iota(centroid_ids.get(), centroid_ids.get() + nlist, 0);
}

// ===== Step M1：搜索前的准备，把向量分发给所有 worker =====
// 三种切法各有一段，发送的顺序必须和 node.cpp 里对应 worker 的接收顺序完全一样。
// 参数的意思见 Index.h。
void Index::preSearch(size_t nb, size_t workerCount, size_t blockCount, size_t warmUpSearchList,
                      size_t warmUpSearchListSize, Param* param, std::string path) {
    // 先把设置记下来
    this->workerCount = workerCount;
    this->blockCount = blockCount;
    this->warmUpSearchList = warmUpSearchList;
    this->warmUpSearchListSize = warmUpSearchListSize;
    this->param = param;

    // 单机版不用 worker，直接返回
    if (param->mode == SearchMode::ORIGINAL) {
        return;
    }

    // 打开一个文件，分发时顺便把发给 worker 1 的部分数据写进去（不影响搜索）
    prepareDirectory(path);
    std::ofstream out(path, std::ios::binary);  // 打开的文件
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open file " + path);
    }
    // out.write(reinterpret_cast<const char*>(&d), sizeof(size_t));
    // out.write(reinterpret_cast<const char*>(&nlist), sizeof(size_t));
    // // out.write(reinterpret_cast<const char*>(&nprobe), sizeof(size_t));
    // out.write(reinterpret_cast<const char*>(&metric), sizeof(MetricType));
    // out.write(reinterpret_cast<const char*>(&added_opt_level), sizeof(OptLevel));
    // out.write(reinterpret_cast<const char*>(&sub_k), sizeof(size_t));
    // out.write(reinterpret_cast<const char*>(&sub_nlist), sizeof(size_t));
    // out.write(reinterpret_cast<const char*>(&sub_nprobe), sizeof(size_t));

    // for (size_t i = 0; i < nlist; i++) {
    //     if (lists[i].get_list_size() > 0) {
    //         out.write(reinterpret_cast<const char*>(&i), sizeof(size_t));
    //         lists[i].save_IVF(out);
    //     }
    // }

    MyStopWatch watch(true);  // 计时器
    // ---------- 切法一：只按向量切（base），每个 worker 一部分簇 → BaseWorker::init ----------
    if (param->mode == SearchMode::DIVIDE_IVF) {
        MyStopWatch watch(true);  // 计时器
        for (size_t rank = 1; rank <= workerCount; rank++) {  // rank：worker 编号，一个一个地发
            size_t beginIVF = (rank - 1) * (nlist / workerCount);  // 这个 worker 从第几个簇开始
            size_t ivfCount = (rank == workerCount) ? (nlist - beginIVF) : (nlist / workerCount);  // 有几个簇；除不尽时，多出来的都给最后一个 worker
            auto info = BaseWorker::InitInfo(d, workerCount, nlist, nprobe, nb, beginIVF, ivfCount);  // 基本信息
            MPI_Send(&info, sizeof(BaseWorker::InitInfo), MPI_BYTE, rank, 0, MPI_COMM_WORLD);  // 发基本信息
            if (rank == 1)
                out.write(reinterpret_cast<const char*>(&info), sizeof(BaseWorker::InitInfo));

            auto listSizes = std::make_unique<size_t[]>(ivfCount);  // 这些簇各有几个向量
            for (size_t listId = beginIVF; listId < beginIVF + ivfCount; listId++) {
                IVF& list = lists[listId];  // 当前的簇
                listSizes[listId - beginIVF] = list.get_list_size();
            }
            MPI_Send(listSizes.get(), ivfCount * sizeof(size_t), MPI_BYTE, rank, 0, MPI_COMM_WORLD);  // 发簇的大小
            // if(rank == 1)
            //     out.write(reinterpret_cast<const char*>(listSizes.get()), ivfCount * sizeof(size_t));

            // 一个簇一个簇地发：先发向量，再发编号
            for (size_t listId = beginIVF; listId < beginIVF + ivfCount; listId++) {
                IVF& list = lists[listId];  // 当前的簇
                MPI_Send(list.candidate_codes.get(), list.get_list_size() * d, MPI_FLOAT, rank, 0, MPI_COMM_WORLD);  // 发向量
                MPI_Send(list.candidate_id.get(), list.get_list_size() * sizeof(size_t), MPI_BYTE, rank, 0,  // 发向量编号
                         MPI_COMM_WORLD);
                // printVector(list.candidate_codes.get(), d, YELLOW);
                // if(rank == 1)
                //     list.save_IVF(out);
            }
            
        }
        watch.print(format("distribute "));

        // 准备空间，以后放每个 worker 发回来的 top-k
        distancesHeapBuffer = vector<std::unique_ptr<float[]>>(workerCount + 1);  // 每个 worker 发回的距离
        labelsHeapBuffer = vector<std::unique_ptr<idx_t[]>>(workerCount + 1);  // 每个 worker 发回的编号
        for (int rank = 1; rank <= workerCount; rank++) {
            distancesHeapBuffer[rank] = std::make_unique<float[]>(presumeK * presumeNq);
            labelsHeapBuffer[rank] = std::make_unique<idx_t[]>(presumeK * presumeNq);
        }

        // 广播簇中心和簇编号
        MPI_Bcast(centroid_codes.get(), nlist * d, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(centroid_ids.get(), nlist, MPI_INT64_T, 0, MPI_COMM_WORLD);

        // out.write(reinterpret_cast<const char*>(centroid_codes.get()), nlist * d * sizeof(float));
        // out.write(reinterpret_cast<const char*>(centroid_ids.get()), nlist * sizeof(idx_t)); // 0 ~ nlist-1

    // ---------- 切法二：只按维度切（block），每个 worker 一段维度 → Worker::init ----------
    } else if (param->mode == SearchMode::DIVIDE_DIM) {
        assert(d % workerCount == 0);  // 检查：维度要能被 worker 数整除
        // assert(nq % blockCount == 0);
        presumeTotalQueryCompareSize = presumeNq / nlist * nprobe * nb * 2;  // 估计所有 query 一共要比较几次（多留一倍）
        cout << "presumeTotalQueryCompareSize" << presumeTotalQueryCompareSize << endl;
        Worker::InitInfo info = Worker::InitInfo(d, d / workerCount, workerCount, nlist, blockCount, nprobe, nb,  // 基本信息，每个 worker 管 d / workerCount 维
                                                 presumeTotalQueryCompareSize / blockCount);
        // 1. 广播基本信息
        // 1. Info
        MPI_Bcast(&info, sizeof(Worker::InitInfo), MPI_BYTE, 0, MPI_COMM_WORLD);
        out.write(reinterpret_cast<const char*>(&info), sizeof(Worker::InitInfo));
        // watch.print("Info");

        // 2. 广播每个簇有几个向量
        // 2. listSizes, listCodes
        auto listSizes = std::make_unique<size_t[]>(nlist);  // 每个簇有几个向量
        for (size_t listId = 0; listId < nlist; listId++) {
            IVF& list = lists[listId];  // 当前的簇
            listSizes[listId] = list.get_list_size();
        }
        MPI_Bcast(listSizes.get(), nlist * sizeof(size_t), MPI_BYTE, 0, MPI_COMM_WORLD);
        out.write(reinterpret_cast<const char*>(listSizes.get()), nlist * sizeof(size_t));

        // 3. 广播每个簇的向量编号
        for (size_t i = 0; i < nlist; i++) {
            MPI_Bcast(lists[i].candidate_id.get(), listSizes[i] * sizeof(size_t), MPI_BYTE, 0, MPI_COMM_WORLD);
            out.write(reinterpret_cast<const char*>(lists[i].candidate_id.get()), listSizes[i] * sizeof(size_t));
        }

        // 这一段把维度切开后放进 listCodesBuffer，但真正的发送已经注释掉，
        // 现在只用来把 worker 1 的那一段写进文件
        auto listCodesBuffer = vector<std::unique_ptr<float[]>>(info.nlist);  // 切开后的向量
        for (size_t i = 0; i < info.nlist; i++) {
            listCodesBuffer[i] = std::make_unique<float[]>(listSizes[i] * info.block_dim);
        }
        for (size_t rank = 1; rank <= workerCount; rank++) {
            for (size_t listId = 0; listId < nlist; listId++) {
                IVF& list = lists[listId];  // 当前的簇
                copy_n_partial_vector(list.candidate_codes.get(), listCodesBuffer[listId].get(), info.d, info.block_dim,
                                      (rank - 1) * info.block_dim, list.get_list_size());
                if (rank == 1)
                    out.write(reinterpret_cast<const char*>(listCodesBuffer[listId].get()),
                              list.get_list_size() * info.block_dim * sizeof(float));
                // MPI_Send(listCodesBuffer[listId].get(), list.get_list_size() * info.block_dim, MPI_FLOAT, rank, 0,
                // MPI_COMM_WORLD);
            }
        }
        // 4. 广播完整的向量，worker 收到后自己切出需要的那段维度
        for (size_t listId = 0; listId < nlist; listId++) {
            IVF& list = lists[listId];  // 当前的簇
            MPI_Bcast(list.candidate_codes.get(), list.get_list_size() * d, MPI_FLOAT, 0, MPI_COMM_WORLD);
            // printVector(list.candidate_codes.get(), d, YELLOW);
        }

        // 5. 广播簇中心和簇编号
        MPI_Bcast(centroid_codes.get(), nlist * d, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(centroid_ids.get(), nlist, MPI_INT64_T, 0, MPI_COMM_WORLD);

        out.write(reinterpret_cast<const char*>(centroid_codes.get()), nlist * d * sizeof(float));
        out.write(reinterpret_cast<const char*>(centroid_ids.get()), nlist * sizeof(idx_t));  // 0 ~ nlist-1
        // watch.print("listSizes, listCodes");

        // 6. 算每个 worker 依次算哪些 block（和 order.h 里的做法一样）
        workerSearchBlockOrder = vector<vector<idx_t>>(workerCount + 1);
        for (size_t i = 1; i <= workerCount; i++) {
            workerSearchBlockOrder[i] = vector<idx_t>(blockCount);
        }
        if (param->orderOptimize) {  // 用“错开顺序”
            // “周期式”次序：需要 param->period，但它一直是 false，所以现在走不到这里
            if (blockCount % workerCount == 0 && param->period) {
                cout << YELLOW << "use Period Block Order" << RESET << endl;
                size_t period = workerCount;  // 一个周期有几个 worker
                size_t layer = blockCount / workerCount;  // 一共几个周期
                for (size_t p = 1; p <= period; p++) {  // 第几个周期
                    for (size_t order = (p - 1) * layer; order < (p - 1) * layer + layer; order++) {  // 第几步
                        size_t blockStart = (order % layer) * workerCount;  // 这一步从哪个 block 开始
                        for (size_t rank = p; rank < p + workerCount; rank++) {
                            size_t block = blockStart + rank - p;  // 这个 worker 这一步算的 block
                            workerSearchBlockOrder[(rank + workerCount - 1) % workerCount + 1][order] = block;
                        }
                    }
                }
            } else {
                size_t gap = (blockCount + workerCount - 1) / workerCount;  // 相邻两个 worker 错开几个 block（向上取整）
                for (size_t i = 1; i <= workerCount; i++) {
                    for (size_t block = 0; block < blockCount; block++) {
                        size_t order = (block + (gap * (i - 1))) % blockCount;  // 次序公式：结果 0 = 第 1 步算
                        workerSearchBlockOrder[i][order] = block;
                    }
                }
            }
        // 不用优化：每个 worker 比前一个只错开 1 个 block
        } else {
            for (size_t i = 1; i <= workerCount; i++) {
                for (size_t order = i - 1; order < i - 1 + blockCount; order++) {
                    workerSearchBlockOrder[i][order % blockCount] = order - (i - 1);
                }
            }
        }
        // 7. 把次序发给每个 worker
        for (size_t i = 1; i <= workerCount; i++) {
            MPI_Send(workerSearchBlockOrder[i].data(), blockCount, MPI_INT64_T, i, 0, MPI_COMM_WORLD);
        }
        out.write(reinterpret_cast<const char*>(workerSearchBlockOrder[1].data()), blockCount * sizeof(idx_t));
        // for (size_t i = 1; i <= workerCount; i++) {
        //     printVector(workerSearchBlockOrder[i], BLUE, "workerSearchBlockOrder");
        // }

        // 8. 反过来算：每个 block 依次经过哪些 worker
        blockSearchedOrder = vector<vector<idx_t>>(blockCount);
        for (size_t i = 0; i < blockCount; i++) {
            blockSearchedOrder[i] = vector<idx_t>();
        }
        for (size_t order = 0; order < blockCount; order++) {
            for (size_t rank = 1; rank <= workerCount; rank++) {
                size_t block = workerSearchBlockOrder[rank][order];  // 这个 worker 这一步算的 block
                blockSearchedOrder[block].push_back(rank);
            }
        }
        // for (size_t i = 0; i < blockCount; i++) {
        //     printVector(blockSearchedOrder[i], BLUE);
        // }

        // 9. 算每个 block“发给谁、从谁收”，0 表示没有
        auto sendNextWorker = vector<vector<idx_t>>(workerCount + 1);  // 算完发给谁
        auto recvPrevWorker = vector<vector<idx_t>>(workerCount + 1);  // 从谁那里收
        for (size_t i = 1; i <= workerCount; i++) {
            sendNextWorker[i] = vector<idx_t>(blockCount, 0);
            recvPrevWorker[i] = vector<idx_t>(blockCount, 0);
        }
        for (size_t block = 0; block < blockCount; block++) {
            for (size_t rankOrder = 0; rankOrder < workerCount - 1; rankOrder++) {
                size_t senderRank = blockSearchedOrder[block][rankOrder];  // 发送方：前一个 worker
                size_t recvRank = blockSearchedOrder[block][rankOrder + 1];  // 接收方：后一个 worker
                sendNextWorker[senderRank][block] = recvRank;
                recvPrevWorker[recvRank][block] = senderRank;
            }
        }
        // for(size_t rank = 1; rank <= workerCount; rank++) {
        //     printVector(sendNextWorker[rank], BLUE);
        // }
        // for(size_t rank = 1; rank <= workerCount; rank++) {
        //     printVector(recvPrevWorker[rank], BLUE);
        // }
        // 10. 把两张表发给每个 worker
        for (size_t rank = 1; rank <= workerCount; rank++) {
            MPI_Send(sendNextWorker[rank].data(), blockCount, MPI_INT64_T, rank, 0, MPI_COMM_WORLD);
            MPI_Send(recvPrevWorker[rank].data(), blockCount, MPI_INT64_T, rank, 0, MPI_COMM_WORLD);
        }
        out.write(reinterpret_cast<const char*>(sendNextWorker[1].data()), blockCount * sizeof(idx_t));
        out.write(reinterpret_cast<const char*>(recvPrevWorker[1].data()), blockCount * sizeof(idx_t));
        // watch.print("ordering");
        // watch.print("preSearch");

    // ---------- 切法三：混合切（group，重点）→ GroupWorker::init（Step W1）----------
    } else if (param->mode == SearchMode::DIVIDE_GROUP) {
        // M1.1 算好两张次序表
        groupSearchOrder = SearchOrder(param->teamCount, param->groupCount, true);  // team 之间：哪个 team 先算哪个 group
        blockSearchOrder = makeBlockOrder(param->teamSize, blockCount);  // 新: 支持 --dade-stripe，没有 stripe 时和作者的一样。team 内部：哪个 worker 先算哪个 block
        // groupSearchOrder.print();
        // blockSearchOrder.print();

        beginIVFs = vector<size_t>(param->teamCount + 1);  // beginIVFs[t]：team t 从第几个簇开始
        ivfCounts = vector<size_t>(param->teamCount + 1);  // ivfCounts[t]：team t 有几个簇

        presumeTotalQueryCompareSize = presumeNq / nlist * nprobe * nb * 2;  // 估计所有 query 一共要比较几次（多留一倍）

        // M1.2 一个 worker 一个 worker 地发数据
        for (size_t rank = 1; rank <= workerCount; rank++) {  // rank：worker 编号
            // 算出这个 worker 在第几个 team、是 team 里的第几个。
            // 例：每个 team 4 个 worker，worker 6 → 第 2 个 team 里的第 2 个
            size_t teamId = (rank - 1) / param->teamSize + 1;  // 从1开始  // 第几个 team
            size_t rankInSideTeam = rank - (teamId - 1) * param->teamSize;  // team 里的第几个
            // 簇按编号平均分给 team，不看哪个簇更热门。
            // 例：1000 个簇、2 个 team → team 1 管簇 0~499，team 2 管簇 500~999
            size_t beginIVF = (teamId - 1) * (nlist / param->teamCount);  // 这个 team 从第几个簇开始
            size_t ivfCount = (teamId == param->teamCount) ? (nlist - beginIVF) : (nlist / param->teamCount);  // 这个 team 有几个簇；除不尽时，多出来的都给最后一个 team

            if (loadAware) beginIVF = ivfCount = 0;  // 新: 不按范围分，看 listTeam
            beginIVFs[teamId] = beginIVF;
            ivfCounts[teamId] = ivfCount;

            // 发基本信息（对应 W1.1）
            GroupWorker::InitInfo info =
                GroupWorker::InitInfo(d, d / param->teamSize, workerCount, nlist, blockSearchOrder.blockCount, nprobe, nb,  // 新: 原来是 blockCount。stripe 时要再乘 stripe 数
                                      presumeTotalQueryCompareSize / param->groupCount / blockCount, param->groupCount,
                                      param->teamCount, param->teamSize, beginIVF, ivfCount, teamId, rankInSideTeam);
            MPI_Send(&info, sizeof(info), MPI_BYTE, rank, 0, MPI_COMM_WORLD);
            // if(rank == 1)
            //     out.write(reinterpret_cast<const char*>(&info), sizeof(GroupWorker::InitInfo));
            if (loadAware) MPI_Send(listTeam.data(), (int)nlist, MPI_INT, rank, 0, MPI_COMM_WORLD);  // 新: --load-aware：告诉 worker 每个簇属于哪个 team

            // 发所有簇的大小（对应 W1.2）
            auto listSizes = std::make_unique<size_t[]>(nlist);  // 每个簇有几个向量
            for (size_t listId = 0; listId < nlist; listId++) {
                IVF& list = lists[listId];  // 当前的簇
                listSizes[listId] = list.get_list_size();
            }
            MPI_Send(listSizes.get(), nlist * sizeof(size_t), MPI_BYTE, rank, 0, MPI_COMM_WORLD);  // 发送簇的大小

            // if(rank == 1)
            //     out.write(reinterpret_cast<const char*>(listSizes.get()), nlist * sizeof(size_t));

            // 发这个 team 的簇里的向量编号（对应 W1.3）
            for (size_t i = 0; i < nlist; i++) {
                if (!inTeam(i, teamId)) continue;  // 新: 只发这个 team 的簇
                MPI_Send(lists[i].candidate_id.get(), listSizes[i] * sizeof(size_t), MPI_BYTE, rank, 0, MPI_COMM_WORLD);  // 发送向量编号
                // if(rank == 1)
                //     out.write(reinterpret_cast<const char*>(lists[i].candidate_id.get()), listSizes[i] *
                //     sizeof(size_t));
            }

            // 这一段把维度切开后放进 listCodesBuffer，但真正的发送已经注释掉，所以现在没有作用
            auto listCodesBuffer = vector<std::unique_ptr<float[]>>(info.nlist);  // 切开后的向量（没有发出去）
            for (size_t i = 0; i < nlist; i++) {
                if (!inTeam(i, teamId)) continue;  // 新: 只处理这个 team 的簇
                listCodesBuffer[i] = std::make_unique<float[]>(listSizes[i] * info.block_dim);
            }
            for (size_t listId = 0; listId < nlist; listId++) {
                if (!inTeam(listId, teamId)) continue;  // 新: 只处理这个 team 的簇
                IVF& list = lists[listId];  // 当前的簇
                copy_n_partial_vector(list.candidate_codes.get(), listCodesBuffer[listId].get(), info.d, info.block_dim,
                                      (rankInSideTeam - 1) * info.block_dim, list.get_list_size());
                // MPI_Send(listCodesBuffer[listId].get(), list.get_list_size() * info.block_dim, MPI_FLOAT, rank, 0,
                // MPI_COMM_WORLD); if(rank == 1)
                //     out.write(reinterpret_cast<const char*>(listCodesBuffer[listId].get()), list.get_list_size() *
                //     info.block_dim * sizeof(float));
            }
            // 发这个 team 的簇的完整向量（对应 W1.4），worker 收到后自己切出需要的那段维度
            for (size_t listId = 0; listId < nlist; listId++) {
                if (!inTeam(listId, teamId)) continue;  // 新: 只处理这个 team 的簇
                IVF& list = lists[listId];  // 当前的簇
                MPI_Send(list.candidate_codes.get(), list.get_list_size() * d, MPI_FLOAT, rank, 0, MPI_COMM_WORLD);  // 发送完整向量
            }
        }
    }
    // M1.3 等所有 worker 都收完（对应 worker 收 query 之前的 Barrier）
    MPI_Barrier(MPI_COMM_WORLD);

    preSearchTime = watch.watch.elapsedSeconds();  // 分发数据用的时间
    cout << format("preSearch {}", watch.watch.elapsedSeconds()) << endl;

    uniWatch = MyStopWatch(true, "masterUniWatch", CRAN);  // 从这里开始的总计时器
    uniWatch.print("master cross barrier");
}

// 新: ADSampling 和 DADE：底库向量和簇中心都乘同一个旋转矩阵 P
void Index::rotate(const std::vector<float>& P) {
    for (size_t listId = 0; listId < nlist; listId++) {
        IVF& list = lists[listId];
        if (list.get_list_size() > 0) {
            ads::rotateRows(list.candidate_codes.get(), list.get_list_size(), d, P);
        }
    }
    ads::rotateRows(centroid_codes.get(), nlist, d, P);
}

// 搜索后的收尾：收集每个 worker 的剪枝率，打印平均值。只有“只按维度切”并且开了剪枝才做。
// 新: 混合切时也有用：收每个 worker 的测量数字，放进 lastWorkerStats。
void Index::postSearch() {
    if (param->mode == SearchMode::DIVIDE_GROUP) {
        // 新: 测量：收每个 worker 的数字（对应 GroupWorker::search 的最后）
        WorkerStat mine;
        lastWorkerStats = gatherWorkerStats(mine, 0, (int)workerCount + 1);
    }
    if (param->mode == SearchMode::DIVIDE_DIM) {
        if (param->pruning) {
            cout << "Analyse skip rate" << endl;
            auto skipRates = vector<std::unique_ptr<double[]>>(workerCount + 1);  //  // skipRates[w][b]：worker w 算 block b 时的剪枝率
            for (size_t rank = 1; rank <= workerCount; rank++) {
                skipRates[rank] = make_unique<double[]>(blockCount);
                MPI_Recv(skipRates[rank].get(), blockCount, MPI_DOUBLE, rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收 worker rank 的剪枝率
                // printVector(skipRates[rank].get(), blockCount, YELLOW);
            }
            auto averageRate = vector<double>(workerCount + 1, 0);  // averageRate[s]：所有 block 在第 s 步的平均剪枝率；越往后，剪掉的越多
            for (size_t block = 0; block < blockCount; block++) {
                for (size_t order = 0; order < blockSearchedOrder[block].size(); order++) {  // block 经过的第几个 worker
                    size_t worker = blockSearchedOrder[block][order];  // worker 编号
                    averageRate[order + 1] += skipRates[worker][block];
                }
            }
            // 求平均
            for (size_t order = 1; order <= workerCount; order++) {
                averageRate[order] /= blockCount;
            }

            printVector(averageRate.data() + 1, workerCount, YELLOW);
        }
    }
}

// 移动赋值：把另一个索引的数据直接搬过来，不复制
Index& Index::operator=(Index&& other) noexcept {
    d = other.d;
    nlist = other.nlist;
    nprobe = other.nprobe;
    metric = other.metric;
    opt_level = other.opt_level;
    added_opt_level = other.added_opt_level;
    sub_k = other.sub_k;
    sub_nlist = other.sub_nlist;
    sub_nprobe = other.sub_nprobe;
    verbose = other.verbose;
    edge_device_enabled = other.edge_device_enabled;
    lists = std::move(other.lists);
    centroid_codes = std::move(other.centroid_codes);
    centroid_ids = std::move(other.centroid_ids);
    return *this;
}

// 训练：用 k-means 找出 nlist 个簇中心。
//   n：向量数；codes：向量数据；faiss：是否改用 faiss 训练；lite：是否只迭代 2 次
void Index::train(size_t n, const float* codes, bool faiss, bool lite) {
    // Here it is assumed that the Clustering class is already defined and has an appropriate constructor and train method
    auto tic1 = std::chrono::high_resolution_clock::now();  // 开始时间
    // Default: faiss = false, lite = false
    // 做法一（默认）：用自己写的 k-means（Clustering.cpp）
    if (!faiss) {
        ClusteringParameters cp;  // k-means 的参数
        cp.metric = this->metric;
        // 20 iterations
        cp.niter = 20;  // Or another appropriate value  // 迭代次数
        if (lite) {
            cp.niter = 2;  // 快速模式只迭代 2 次
        }
        cp.seed = 6666;                    // Or another appropriate value  // 随机种子，固定后每次结果一样
        cp.max_points_per_centroid = 256;  // Or another appropriate value  // 平均每个簇最多用 256 个向量来训练，多了就抽样

        Clustering clustering(this->d, this->nlist, verbose, cp);  // 做 k-means 的工具
        clustering.train(n, codes);

        this->centroid_codes.reset(clustering.get_centroids());  // 保存簇中心
    // 做法二：用 faiss 训练
    } else {
        // Use faiss library's train
        faiss::IndexFlatL2 quantizer(d);  // the other index  // faiss 用来放簇中心的索引
        faiss::IndexIVFFlat index(&quantizer, d, nlist);  // faiss 的 IVF 索引
        index.train(n, codes);
        this->centroid_codes = std::make_unique<float[]>(nlist * d);
        std::copy_n(quantizer.get_xb(), nlist * d, this->centroid_codes.get());
    }
    // 内积时，要把每个簇中心的长度变成 1
    if (metric == MetricType::METRIC_IP) {
        float* codes = this->centroid_codes.get();  // 簇中心的数据
#pragma omp parallel for
        for (size_t i = 0; i < nlist; i++) {
            float norm = calculatedInnerProduct(codes + i * d, codes + i * d, d);  // 长度的平方
            if (norm != 0) {
                for (size_t j = 0; j < d; j++) {
                    codes[i * d + j] /= sqrt(norm);
                }
            }
        }
    }
    auto tic2 = std::chrono::high_resolution_clock::now();  // 结束时间
    if (verbose) {
        trainTime = std::chrono::duration<double>(tic2 - tic1).count();
        std::cout << std::format("train elapsed: {:.2f}s\n", std::chrono::duration<double>(tic2 - tic1).count());
    }
}


// 按距离类型和优化等级，创建对应的扫描器（IVFScan 是模板类，所以要一个一个列出来）。
//   metric：距离类型；opt_level：优化等级；k：保留几个最近的；edge_device_enabled：是否用慢速算法
// 注意：EdgeDevice 里 ENABLED = 0、DISABLED = 1，所以传 DISABLED 会进下面的 if 分支，
// 拿到标着 ENABLED 的扫描器；而 IVFScan.hpp 里的判断也是反的。两次相反，所以默认用的还是普通版的距离函数（名字不带 0 的）。
std::unique_ptr<IVFScanBase> Index::get_scanner(MetricType metric, OptLevel opt_level, size_t k,
                                                EdgeDevice edge_device_enabled) {
    // ---- L2 距离 ----
    if (metric == MetricType::METRIC_L2) {
        if (edge_device_enabled) {
            switch (opt_level) {
                case OptLevel::OPT_NONE:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_NONE, EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                case OptLevel::OPT_TRIANGLE:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_TRIANGLE, EdgeDevice::EDGEDEVIVE_ENABLED>(d,
                                                                                                                   k));
                case OptLevel::OPT_SUBNN_L2:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_SUBNN_L2, EdgeDevice::EDGEDEVIVE_ENABLED>(d,
                                                                                                                   k));
                case OptLevel::OPT_SUBNN_IP:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_SUBNN_IP, EdgeDevice::EDGEDEVIVE_ENABLED>(d,
                                                                                                                   k));
                case OptLevel::OPT_TRI_SUBNN_L2:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_TRI_SUBNN_L2, EdgeDevice::EDGEDEVIVE_ENABLED>(
                            d, k));
                case OptLevel::OPT_TRI_SUBNN_IP:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_TRI_SUBNN_IP, EdgeDevice::EDGEDEVIVE_ENABLED>(
                            d, k));
                case OptLevel::OPT_SUBNN_ONLY:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_SUBNN_ONLY, EdgeDevice::EDGEDEVIVE_ENABLED>(
                            d, k));
                case OptLevel::OPT_ALL:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_ALL, EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                default:
                    throw std::runtime_error("Unsupported opt_level");
            }
        } else {
            switch (opt_level) {
                case OptLevel::OPT_NONE:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_NONE, EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                case OptLevel::OPT_TRIANGLE:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_TRIANGLE, EdgeDevice::EDGEDEVIVE_DISABLED>(d,
                                                                                                                    k));
                case OptLevel::OPT_SUBNN_L2:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_SUBNN_L2, EdgeDevice::EDGEDEVIVE_DISABLED>(d,
                                                                                                                    k));
                case OptLevel::OPT_SUBNN_IP:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_SUBNN_IP, EdgeDevice::EDGEDEVIVE_DISABLED>(d,
                                                                                                                    k));
                case OptLevel::OPT_TRI_SUBNN_L2:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_TRI_SUBNN_L2, EdgeDevice::EDGEDEVIVE_DISABLED>(
                            d, k));
                case OptLevel::OPT_TRI_SUBNN_IP:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_TRI_SUBNN_IP, EdgeDevice::EDGEDEVIVE_DISABLED>(
                            d, k));
                case OptLevel::OPT_SUBNN_ONLY:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_SUBNN_ONLY, EdgeDevice::EDGEDEVIVE_DISABLED>(
                            d, k));
                case OptLevel::OPT_ALL:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_L2, OptLevel::OPT_ALL, EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                default:
                    throw std::runtime_error("Unsupported opt_level");
            }
        }
    // ---- 内积 ----
    } else {
        if (edge_device_enabled) {
            switch (opt_level) {
                case OptLevel::OPT_NONE:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_NONE, EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                case OptLevel::OPT_TRIANGLE:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_TRIANGLE, EdgeDevice::EDGEDEVIVE_ENABLED>(d,
                                                                                                                   k));
                case OptLevel::OPT_SUBNN_L2:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_SUBNN_L2,
                    EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                case OptLevel::OPT_SUBNN_IP:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_SUBNN_IP,
                    EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                case OptLevel::OPT_TRI_SUBNN_L2:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP,
                    OptLevel::OPT_TRI_SUBNN_L2, EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                case OptLevel::OPT_TRI_SUBNN_IP:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP,
                    OptLevel::OPT_TRI_SUBNN_IP, EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                case OptLevel::OPT_SUBNN_ONLY:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_SUBNN_ONLY,
                    EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                case OptLevel::OPT_ALL:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_ALL,
                    EdgeDevice::EDGEDEVIVE_ENABLED>(d, k));
                default:
                    throw std::runtime_error("Unsupported opt_level");
            }
        } else {
            switch (opt_level) {
                case OptLevel::OPT_NONE:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_NONE, EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                case OptLevel::OPT_TRIANGLE:
                    return std::unique_ptr<IVFScanBase>(
                        new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_TRIANGLE, EdgeDevice::EDGEDEVIVE_DISABLED>(d,
                                                                                                                    k));
                case OptLevel::OPT_SUBNN_L2:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_SUBNN_L2,
                    EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                case OptLevel::OPT_SUBNN_IP:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_SUBNN_IP,
                    EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                case OptLevel::OPT_TRI_SUBNN_L2:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP,
                    OptLevel::OPT_TRI_SUBNN_L2, EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                case OptLevel::OPT_TRI_SUBNN_IP:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP,
                    OptLevel::OPT_TRI_SUBNN_IP, EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                case OptLevel::OPT_SUBNN_ONLY:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_SUBNN_ONLY,
                    EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                case OptLevel::OPT_ALL:
                    return std::unique_ptr<IVFScanBase>(new IVFScan<MetricType::METRIC_IP, OptLevel::OPT_ALL,
                    EdgeDevice::EDGEDEVIVE_DISABLED>(d, k));
                default:
                    throw std::runtime_error("Unsupported opt_level");
            }
        }
    }
};

// 单线程：给 n 个向量各找 1 个最近的簇中心。
//   queries：这些向量；distances、labels：输出最近的距离和簇编号
void Index::single_thread_nearest_cluster_search(size_t n, const float* queries, float* distances, idx_t* labels) {
    if (n == 0) {
        return;
    }
    std::unique_ptr<IVFScanBase> scaner_quantizer = get_scanner(metric, OPT_NONE, 1);  // 扫描器，只保留 1 个最近的
    for (size_t i = 0; i < n; i++) {
        scaner_quantizer->set_query(queries + i * d);
        scaner_quantizer->lite_scan_codes(nlist, centroid_codes.get(),
                                          reinterpret_cast<const size_t*>(centroid_ids.get()), distances + i,
                                          labels + i);
        // no need to sort result, because only one result
    }
}

// 把 n 个向量放进各自最近的簇。codes：向量数据
void Index::add(size_t n, const float* codes) {
    auto tic1 = std::chrono::high_resolution_clock::now();  // 开始时间
    if (n == 0) {
        auto tic2 = std::chrono::high_resolution_clock::now();  // 结束时间
        if (verbose) {
            std::cout << std::format("add elapsed: {:.2f}s\n", std::chrono::duration<double>(tic2 - tic1).count());
        }
        return;
    }

    added_opt_level = opt_level;  // 记下建索引时用的优化等级
    // ----- Step 1：给每个向量找最近的簇（多线程）-----
    std::unique_ptr<float[]> candicate2centroid = std::make_unique<float[]>(n);  // 每个向量到最近簇中心的距离
    std::unique_ptr<idx_t[]> listidcandicates = std::make_unique<idx_t[]>(n);  // 每个向量最近的簇的编号
    init_result(metric, n, candicate2centroid.get(), listidcandicates.get());

    size_t nt = std::min(static_cast<size_t>(omp_get_max_threads()), n);  // 线程数
    size_t batch_size = n / nt;    // 每个线程至少处理几个向量
    size_t extra = n % nt;         // 除不尽剩下几个，前 extra 个线程各多拿一个
    auto nearest_search_start = std::chrono::high_resolution_clock::now();  // 找最近簇的开始时间
#pragma omp parallel for num_threads(nt)
    for (size_t i = 0; i < nt; i++) {  // i：第几个线程
        size_t start, end;  // 这个线程处理 [start, end) 的向量
        if (i < extra) {
            start = i * (batch_size + 1);
            end = start + batch_size + 1;
        } else {
            start = i * batch_size + extra;
            end = start + batch_size;
        }
        if (start < end) {
            single_thread_nearest_cluster_search(end - start, codes + start * d, candicate2centroid.get() + start,
                                                 listidcandicates.get() + start);
        }
    }
    auto nearest_search_end = std::chrono::high_resolution_clock::now();  // 找最近簇的结束时间

    if (verbose) {
        std::cout << "nearest search elapsed: "
                  << std::chrono::duration<double>(nearest_search_end - nearest_search_start).count() << "s"
                  << std::endl;
    }

    // ----- Step 2：数一数每个簇有几个向量，分配空间 -----
    auto sort_and_add_start = std::chrono::high_resolution_clock::now();
    std::unique_ptr<size_t[]> list_sizes = std::make_unique<size_t[]>(nlist);  // 每个簇有几个向量
    std::fill_n(list_sizes.get(), nlist, 0);

    for (size_t i = 0; i < n; i++) {
        list_sizes[listidcandicates[i]]++;
    }

    size_t total_add = 0;  // 总数，应该等于 n（只用来核对）
    for (size_t i = 0; i < nlist; i++) {
        total_add += list_sizes[i];
    }

#pragma omp parallel for
    for (size_t i = 0; i < nlist; i++) {
        lists[i].reset(list_sizes[i], d, sub_k, added_opt_level);
    }

    // 清零，下面用它记录“每个簇已经放了几个”
    std::fill_n(list_sizes.get(), nlist, 0);

    // ----- Step 3：把向量按“离自己簇中心的距离”从近到远排序 -----
    // 这样每个簇里，越靠前的向量离簇中心越近，预热时只看前几个就行
    std::unique_ptr<size_t[]> add_order = std::make_unique<size_t[]>(n);  // 放入的顺序
    std::iota(add_order.get(), add_order.get() + n, 0);
    if (metric == MetricType::METRIC_L2) {
        std::sort(add_order.get(), add_order.get() + n,
                  [&](size_t i, size_t j) { return candicate2centroid[i] < candicate2centroid[j]; });
    } else {
        std::sort(add_order.get(), add_order.get() + n,
                  [&](size_t i, size_t j) { return candicate2centroid[i] > candicate2centroid[j]; });
    }

    // ----- Step 4：按排好的顺序放进簇（多线程，每个线程只管一部分簇，不会互相冲突）-----
#pragma omp parallel
    {
        int nt = omp_get_num_threads();  // 线程总数
        int tid = omp_get_thread_num();  // 当前线程的编号

        for (size_t oi = 0; oi < n; oi++) {  // 排序后的第几个
            size_t i = add_order[oi];                          // 向量编号
            size_t list_id = listidcandicates[i];              // 它属于哪个簇
            if (list_id % nt == tid) {                         // 只处理归这个线程管的簇
                size_t list_size = list_sizes[list_id];        // 这个簇已经放了几个
                lists[list_id].candidate_id[list_size] = i;    // 存向量编号
                if ((opt_level & OptLevel::OPT_TRIANGLE) || (opt_level & OptLevel::OPT_SUBNN_IP)) {
                    lists[list_id].candidate2centroid[list_size] = candicate2centroid[i];  // 存到簇中心的距离（用三角剪枝时才需要）
                }
                std::copy_n(codes + i * d, d, lists[list_id].candidate_codes.get() + list_size * d);  // 存向量本身
                list_sizes[list_id]++;  // 已放数量加 1
            }
        }
    }
    auto sort_and_add_end = std::chrono::high_resolution_clock::now();  // 放入的结束时间
    auto sort_and_add_elapsed = std::chrono::duration<double>(sort_and_add_end - sort_and_add_start).count();  // 放入用的时间
    if (verbose) {
        std::cout << "sort and add elapsed: " << sort_and_add_elapsed << "s" << std::endl;
    }

    // ----- Step 5：提前算好一些以后要用的值（只有 L2）-----
    if (metric == MetricType::METRIC_L2) {
        // 到簇中心距离的平方根（用三角剪枝时才需要）
        if ((opt_level & OptLevel::OPT_TRIANGLE) || (opt_level & OptLevel::OPT_SUBNN_IP)) {
#pragma omp parallel for
            for (size_t list_id = 0; list_id < nlist; list_id++) {
                size_t list_size = lists[list_id].list_size;  // 这个簇有几个向量
                for (size_t i = 0; i < list_size; i++) {
                    lists[list_id].sqrt_candidate2centroid[i] = std::sqrt(lists[list_id].candidate2centroid[i]);
                }
            }
        }

        // 每个向量长度的平方
#pragma omp parallel for
        for (size_t list_id = 0; list_id < nlist; list_id++) {
            size_t list_size = lists[list_id].list_size;  // 这个簇有几个向量
            for (size_t i = 0; i < list_size; i++) {
                const float* code = codes + lists[list_id].candidate_id[i] * d;  // 当前向量
                lists[list_id].candidate_norms[i] = calculatedInnerProduct(code, code, d);
            }
        }
    }

    // ----- Step 6：Tribase 留下的子索引。默认 OPT_NONE 时，下面的两个 if 都不进去 -----
    if (metric == MetricType::METRIC_L2) {
        size_t total_processd = 0;  // 已经处理了几个簇

        // 下面 8 个数：统计子索引的召回率（总数、找对数；ip/l2；前 k 个/前 5 个）
        size_t total_sub_count_ip = 0;  // 内积，前 k 个：总数
        size_t total_sub_recall_ip = 0;  // 内积，前 k 个：找对数
        size_t total_sub_count_l2 = 0;  // L2，前 k 个：总数
        size_t total_sub_recall_l2 = 0;  // L2，前 k 个：找对数
        size_t total_sub_count_ip_5 = 0;  // 内积，前 5 个：总数
        size_t total_sub_recall_ip_5 = 0;  // 内积，前 5 个：找对数
        size_t total_sub_count_l2_5 = 0;  // L2，前 5 个：总数
        size_t total_sub_recall_l2_5 = 0;  // L2，前 5 个：找对数
        Stopwatch logwatch;  // 控制多久打印一次进度
        double train_elapsed = 0;  // 训练子索引的总时间
        double add_elapsed = 0;  // 往子索引加入向量的总时间
        double search_elapsed = 0;  // 搜索子索引的总时间
        double log_interval = 2;  // 每 2 秒打印一次进度
        // running_log：打印进度
        [[maybe_unused]] auto running_log = [&]() -> void {
            if (verbose) {
                if (logwatch.elapsedSeconds() > log_interval || total_processd == nlist) {
                    logwatch.reset();
                    std::cout << std::format("build: {:.2f}%", 100.0 * total_processd / nlist) << std::endl;
                    double total_elapsed = train_elapsed + add_elapsed + search_elapsed;  // 总时间
                    double train_percent = 100.0 * train_elapsed / total_elapsed;  // 训练占比
                    double add_percent = 100.0 * add_elapsed / total_elapsed;  // 加入占比
                    double search_percent = 100.0 * search_elapsed / total_elapsed;  // 搜索占比
                    std::cout << std::format("train: {:.2f}%    add: {:.2f}%    search: {:.2f}%    total: {:.2f}\n",
                                             train_percent, add_percent, search_percent, total_elapsed);
                    float sub_recall_ip = total_sub_count_ip ? 100.0 * total_sub_recall_ip / total_sub_count_ip : 0;  // 内积子索引的召回率（前 k 个）
                    float sub_recall_l2 = total_sub_count_l2 ? 100.0 * total_sub_recall_l2 / total_sub_count_l2 : 0;  // L2 子索引的召回率（前 k 个）
                    float sub_recall_ip_5 =  // 内积子索引的召回率（前 5 个）
                        total_sub_count_ip_5 ? 100.0 * total_sub_recall_ip_5 / total_sub_count_ip_5 : 0;
                    float sub_recall_l2_5 =  // L2 子索引的召回率（前 5 个）
                        total_sub_count_l2_5 ? 100.0 * total_sub_recall_l2_5 / total_sub_count_l2_5 : 0;
                    std::cout << std::format(
                        "Recall    SUBNN_IP top5: {:.2f}%    topk: {:.2f}%    SUBNN_L2 top5: {:.2f}%    topk: {:.2f}%  "
                        "  {}/{}\n",
                        sub_recall_ip_5, sub_recall_ip, sub_recall_l2_5, sub_recall_l2, sub_nprobe, sub_nlist);
                }
            }
        };

        // end_log：全部完成后打印总时间
        [[maybe_unused]] auto end_log = [&]() -> void {
            if (verbose) {
                double total_elapsed = train_elapsed + add_elapsed + search_elapsed;  // 总时间
                std::cout << std::format("build: 100.0%\n");
                std::cout << std::format("train: {:.2f}   add: {:.2f}    search: {:.2f}    total: {:.2f}\n",
                                         train_elapsed, add_elapsed, search_elapsed, total_elapsed);
            }
        };
#pragma omp parallel for
        for (size_t listid = 0; listid < nlist; listid++) {  // listid：簇的编号
            IVF& list = lists[listid];  // 当前的簇
            const float* xb = list.get_candidate_codes();  // 簇里的向量
            size_t nb = list.get_list_size();  // 簇里有几个向量

            size_t this_sub_nlist_L2 = std::min(sub_nlist, (nb + SUB_LIST_SIZE - 1) / SUB_LIST_SIZE);  // 这个簇的 L2 子索引分几个小簇
            size_t this_sub_nprobe_L2 =  // L2 子索引搜几个小簇
                std::min(std::max(1ul, static_cast<size_t>(1.0 * this_sub_nlist_L2 * sub_nprobe / sub_nlist)),
                         this_sub_nlist_L2);

            size_t this_sub_nlist_IP = std::min(std::max(1ul, static_cast<size_t>(sub_nlist)),  // 这个簇的内积子索引分几个小簇
                                                static_cast<size_t>((nb + SUB_LIST_SIZE - 1) / SUB_LIST_SIZE));
            size_t this_sub_nprobe_IP = std::min(  // 内积子索引搜几个小簇
                std::max(1ul, static_cast<size_t>(1.0 * this_sub_nlist_IP * sub_nprobe / sub_nlist * IP_SUB_RATIO)),
                this_sub_nlist_IP);

            const float* centroid_code = centroid_codes.get() + listid * d;  // 这个簇的簇中心

            // 6.1 L2：给簇里每个向量找 sub_k 个最近的邻居
            if (opt_level & OptLevel::OPT_SUBNN_L2) {
                Index sub_index(d, this_sub_nlist_L2, this_sub_nprobe_L2, MetricType::METRIC_L2, OptLevel::OPT_NONE, 0,  // 在这个簇里再建一个小索引
                                0, 0, false);
                Stopwatch watch;  // 计时器
                sub_index.train(nb, xb);
#pragma omp atomic
                train_elapsed += watch.elapsedSeconds(true);
                sub_index.add(nb, xb);
#pragma omp atomic
                add_elapsed += watch.elapsedSeconds(true);
                sub_index.search(nb, xb, sub_k, list.sub_nearest_L2_dis.get(), list.sub_nearest_L2_id.get());
#pragma omp atomic
                search_elapsed += watch.elapsedSeconds(true);

                // 只有定义了 SUB_STATS 才编译：抽样检查子索引的召回率
#ifdef SUB_STATS
                if (verbose) {
                    size_t recall_nb = static_cast<size_t>(1.0 * nb * RECALL_TEST_RATIO / sub_nlist * sub_nprobe);  // 抽几个向量来检查
                    std::unique_ptr<float[]> recall_dis = std::make_unique<float[]>(recall_nb * sub_k);  // 精确结果的距离
                    std::unique_ptr<idx_t[]> recall_id = std::make_unique<idx_t[]>(recall_nb * sub_k);  // 精确结果的编号
                    sub_index.nprobe = sub_index.nlist;
                    sub_index.search(recall_nb, xb, sub_k, recall_dis.get(), recall_id.get());

                    for (size_t j = 0; j < recall_nb; j++) {
                        float top_recall_dis = recall_dis[j * sub_k + sub_k - 1];  // 精确结果里第 k 近的距离
                        float top_recall_dis_5 = recall_dis[j * sub_k + std::min(4ul, sub_k - 1)];  // 精确结果里第 5 近的距离
                        for (size_t k = 0; k < sub_k; k++) {
                            float dis = list.get_sub_nearest_L2_dis(j, k);  // 子索引找到的距离
                            if (dis <= top_recall_dis) {
                                total_sub_recall_l2++;
                                if (dis <= top_recall_dis_5 && k < 5) {
                                    total_sub_recall_l2_5++;
                                }
                            }
                        }
                    }
                    total_sub_count_l2 += recall_nb * sub_k;
                    total_sub_count_l2_5 += recall_nb * std::min(5ul, sub_k);
                }
#endif

                // 存平方根，以后比较时更方便
                for (size_t j = 0; j < nb * sub_k; j++) {
                    list.sub_nearest_L2_dis[j] = sqrt(list.sub_nearest_L2_dis[j]);
                }
            }

            // 6.2 内积：给簇里每个向量，找方向最接近和方向最相反的 sub_k 个邻居
            if (opt_level & OptLevel::OPT_SUBNN_IP) {
                std::unique_ptr<float[]> norm_xb_u = std::make_unique<float[]>(nb * d);  // 归一化后的向量（先减去簇中心，再把长度变成 1）
                float* norm_xb = norm_xb_u.get();  // 同上，方便使用的指针
                for (size_t j = 0; j < nb; j++) {
                    float norm_xb_value = 0;  // 当前向量的长度
                    const float* x = xb + j * d;  // 当前向量
                    for (size_t k = 0; k < d; k++) {
                        norm_xb[j * d + k] = (x[k] - centroid_code[k]);
                        norm_xb_value += norm_xb[j * d + k] * norm_xb[j * d + k];
                    }

                    norm_xb_value = sqrt(norm_xb_value);
                    if (norm_xb_value > 0) {
                        for (size_t k = 0; k < d; k++) {
                            norm_xb[j * d + k] /= norm_xb_value;
                        }
                    }
                }
                Index sub_index(d, this_sub_nlist_IP, this_sub_nprobe_IP, MetricType::METRIC_IP, OptLevel::OPT_NONE, 0,  // 在这个簇里再建一个小索引
                                0, 0, false);  // TODO: this_sub_nlist_L2 or this_sub_nlist_IP
                Stopwatch watch;  // 计时器
                sub_index.train(nb, norm_xb);
#pragma omp atomic
                train_elapsed += watch.elapsedSeconds(true);
                sub_index.add(nb, norm_xb);
#pragma omp atomic
                add_elapsed += watch.elapsedSeconds(true);
                sub_index.search(nb, norm_xb, sub_k, list.sub_nearest_IP_dis.get(), list.sub_nearest_IP_id.get());
#pragma omp atomic
                search_elapsed += watch.elapsedSeconds(true);

                // 把向量反过来再搜一次，得到方向最相反的邻居
                for (size_t j = 0; j < nb * d; j++) {
                    norm_xb[j] = -norm_xb[j];
                }

                watch.reset();
                sub_index.search(nb, norm_xb, sub_k, list.sub_farest_IP_dis.get(), list.sub_farest_IP_id.get());
                search_elapsed += watch.elapsedSeconds(true);

                for (size_t j = 0; j < nb * sub_k; j++) {
                    list.sub_farest_IP_dis[j] = -list.sub_farest_IP_dis[j];
                }

                // 只有定义了 SUB_STATS 才编译：抽样检查子索引的召回率
#ifdef SUB_STATS
                if (verbose) {
                    size_t recall_nb = static_cast<size_t>(1.0 * nb * RECALL_TEST_RATIO / sub_nlist * sub_nprobe);  // 抽几个向量来检查
                    std::unique_ptr<float[]> recall_dis = std::make_unique<float[]>(recall_nb * sub_k);  // 精确结果的距离
                    std::unique_ptr<idx_t[]> recall_id = std::make_unique<idx_t[]>(recall_nb * sub_k);  // 精确结果的编号
                    sub_index.nprobe = sub_index.nlist;
                    sub_index.search(recall_nb, norm_xb, sub_k, recall_dis.get(), recall_id.get());

                    for (size_t j = 0; j < recall_nb; j++) {
                        float top_recall_dis = recall_dis[j * sub_k + sub_k - 1];  // 精确结果里第 k 个的值
                        float top_recall_dis_5 = recall_dis[j * sub_k + std::min(4ul, sub_k - 1)];  // 精确结果里第 5 个的值
                        for (size_t k = 0; k < sub_k; k++) {
                            float dis = list.get_sub_nearest_IP_dis(j, k);  // 子索引找到的值
                            if (dis >= top_recall_dis) {
                                total_sub_recall_ip++;
                                if (dis >= top_recall_dis_5 && k < 5) {
                                    total_sub_recall_ip_5++;
                                }
                            }
                        }
                    }
                    total_sub_count_ip += recall_nb * sub_k;
                    total_sub_count_ip_5 += recall_nb * std::min(5ul, sub_k);
                }
#endif
            }

            // 一次只让一个线程更新进度
#pragma omp critical
            {
                total_processd++;
                running_log();
            }
        }
        end_log();
    } else {
        // do nothing
    }

    auto tic2 = std::chrono::high_resolution_clock::now();  // 结束时间
    if (verbose) {
        addTime = std::chrono::duration<double>(tic2 - tic1).count();
        std::cout << std::format("add elapsed: {:.2f}s\n", std::chrono::duration<double>(tic2 - tic1).count());
    }
}
// 给每个 query 找最近的 nprobe 个簇，结果放进 listidqueries（n 行 nprobe 列）。
//   n：query 数；queries：query 数据
void Index::findNearNprobeOfCentroidIds(size_t n, const float* queries) {
    MyStopWatch watch(true, "FindN watch", RED);  // 计时器

    // ---------- 情况一：--HardInBalance，故意制造负载不均衡（只用于实验）----------
    // 不看 query 的内容，直接随机指定要搜的簇，让某些 worker 的任务特别多
    if (param->hardInBalance) {
        cout << YELLOW << "Hard InBalance" << RESET << endl;
        listidqueries = std::make_unique<idx_t[]>(n * nprobe);                  // IDs of the nprobe closest cluster centers
        size_t hardInBalanceTeamSize = workerCount / param->hardInBalanceTeam;    // 不均衡实验里，每个 team 有几个 worker
        // auto nlistPerTeam = distribute_jobs(nprobe, param->hardInBalanceTeam, 0.8);
        auto nlistPerTeam = vector<std::vector<int>>(param->hardInBalanceTeam);    // 每个 worker 分到几个簇
        for (int i = 0; i < nlistPerTeam.size(); i++) {
            size_t beginJob = i * (nprobe / param->hardInBalanceTeam);  // 平均分时，前面的 team 一共分了几个簇
            size_t jobCount =  // 这个 team 分到几个簇
                (i == (nlistPerTeam.size() - 1)) ? (nprobe - beginJob) : (nprobe / param->hardInBalanceTeam);
            // 只有 2 个 team 时，用 TeamRatio 让第 1 个 team 多拿。例：比例 0.4 → 70% 和 30%
            if (nlistPerTeam.size() == 2) {
                if (i == 0) {
                    jobCount = nprobe * (0.5 + param->hardInBalanceTeamRatio / 2);
                } else {
                    jobCount = nprobe - (size_t)(nprobe * (0.5 + param->hardInBalanceTeamRatio / 2));
                }
            }
            // cout << "jobcount" << jobCount << endl;
            nlistPerTeam[i] = distribute_jobs(jobCount, hardInBalanceTeamSize, param->hardInBalanceRatio);  // team 里再按 Ratio 分给每个 worker
        }
        for (int i = 0; i < nlistPerTeam.size(); ++i) {
            printVector(nlistPerTeam[i], BLUE, format("{}", i));
        }
        std::random_device rd;  // Obtain a random seed from the system  // 随机种子来源
        std::mt19937 gen(param->hardInBalanceSeed);   // Initialize the random number generator (Mersenne Twister)  // 新: 原来种子固定是 42。随机数生成器

        // Define a uniform integer distribution within the range [min, max]
        vector<std::uniform_int_distribution<>> dis = vector<std::uniform_int_distribution<>>(workerCount);  // 每个 worker 一个随机范围，只会选到归它管的簇
        for (int i = 0; i < dis.size(); i++) {
            size_t beginIVF = i * (nlist / workerCount);  // 这个 worker 从第几个簇开始
            size_t ivfCount = (i == (workerCount - 1)) ? (nlist - beginIVF) : (nlist / workerCount);  // 这个 worker 有几个簇
            dis[i] = std::uniform_int_distribution<>(beginIVF,
                                                     beginIVF + ivfCount - 1);  //[beginIVF, beginIVF + ivfCount - 1]
        }

        // Generate and return the random number
        std::cout << "Job distribution:" << std::endl;
        size_t pos = 0;  // 写到 listidqueries 的哪里
        for (size_t q = 0; q < n; q++) {  // q：第几个 query
            for (int i = 0; i < workerCount; i++) {  // i：第几个 worker（从 0 开始）
                int allocatedList = nlistPerTeam[i / hardInBalanceTeamSize][i % hardInBalanceTeamSize];  // 这个 query 要在这个 worker 上搜几个簇
                if (q == 0) {
                    std::cout << "worker " << i + 1 << " : " << allocatedList << " list" << std::endl;
                }
                while (allocatedList--) {
                    listidqueries[pos] = dis[i](gen);  // 随机选一个归它管的簇
                    pos++;
                }
            }
            // cout << pos << endl;
            std::mt19937 g(rd());  // 没有用到（打乱的代码已注释掉）
            // std::shuffle(listidqueries.get(), listidqueries.get() + nprobe, g);
            // printVector(listidqueries.get(), nprobe, BLUE);
        }
        // size_t offset = 0;
        // for(size_t q = 0; q < n; q++) {
        //     for(size_t i = 0; i < nprobe; i++) {
        //         listidqueries[q * nprobe  + i] = i + offset;
        //     }
        // }
        // return listidqueries;
        watch.print("");
        return;
    }

    // ---------- 情况二：正常情况，真的去算距离 ----------
    std::unique_ptr<float[]> centroid2queries =  // 每个 query 到它最近的 nprobe 个簇中心的距离
        std::make_unique<float[]>(n * nprobe);              // Distances of n query vectors to nprobe cluster centers
    listidqueries = std::make_unique<idx_t[]>(n * nprobe);  // IDs of the nprobe closest cluster centers
    // watch.print(format("malloc"));
    init_result(metric, n * nprobe, centroid2queries.get(),
                listidqueries.get());  // Priority queue to store the nprobe closest cluster centers for the n queries
    // watch.print(format("init result"));

    // The following four vectors are bound to i, i.e., each is bound to each query
    // float* centroids2query = centroid2queries.get();  // Distance for a single query
    // idx_t* listids = listidqueries.get();             // Cluster center ID for a single query

    // 多线程：每个线程处理几个 query
#pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        // Each i corresponds to a query
        float* centroids2query = centroid2queries.get() + i * nprobe;  // Distance for a single query  // 当前 query 到簇中心的距离
        idx_t* listids = listidqueries.get() + i * nprobe;             // Cluster center ID for a single query  // 当前 query 最近的簇
        std::unique_ptr<IVFScanBase> scaner_quantizer = get_scanner(metric, OPT_NONE, nprobe);  // Search for the closest cluster center  // 扫描器，保留最近的 nprobe 个
        scaner_quantizer->set_query(queries + i * d);
        // 获取最近的nprobe个聚类中心
        // 和所有 nlist 个簇中心算距离，留下最近的 nprobe 个
        scaner_quantizer->lite_scan_codes(nlist, centroid_codes.get(),
                                          reinterpret_cast<const size_t*>(centroid_ids.get()),
                                          centroids2query,  // ret
                                          listids);         // ret , corresponding to the heap
        // The cluster IDs to search for are stored in the first nprobe elements of listids
        // 从近到远排好
        sort_result(metric, nprobe, centroids2query, listids);
        // centroids2query += nprobe;
        // listids += nprobe;
    }
    // watch.print(format("main loop"));
    // return listidqueries;
}
// 预热：先在每个 query 最近的几个簇里，只看前几个向量，粗略得到一个 top-k。
// 第 k 近的距离就是初始阈值：真正的答案不可能比它更远，所以用它剪枝不会剪错。
//   n：query 数；distances、labels：输出；listidqueries：每个 query 要搜的簇
void Index::warmUpSearch(size_t n, const float* queries, size_t k, float* distances, idx_t* labels,
                         idx_t* listidqueries) {

    cout << GREEN << "[warmupSearchList " << warmUpSearchList << ", warmupSearchListSize " << warmUpSearchListSize
         << "]" << RESET << endl;
    // 看的向量太少（不到 k 个），阈值就是“无穷远”，没有剪枝效果
    if (warmUpSearchList * warmUpSearchListSize < k) {
        cout << YELLOW << "WARNING: not enough warmup" << RESET << endl;
    }
    // 预热的簇数不能超过 nprobe
    if (warmUpSearchList > nprobe) {
        cout << YELLOW << "WARNING: nprobe < number of warmUpSearchList" << RESET << endl;
        warmUpSearchList = nprobe;
    }
    // assert(warmUpSearchList % nlist == 0);

#pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        // Each i corresponds to a query
        std::unique_ptr<IVFScanBase> scaner = get_scanner(metric, opt_level, k);  // Search inside the cluster centers  // 扫描器，保留最近的 k 个
        scaner->set_query(queries + i * d);
        float* disi = distances + i * k;              // Results, distances of the top k closest vectors to the query  // 这个 query 的 top-k 距离
        idx_t* idxi = labels + i * k;                 // Results, IDs of the top k closest vectors to the query  // 这个 query 的 top-k 编号
        idx_t* listids = listidqueries + i * nprobe;  // Cluster center IDs for a single query  // 这个 query 要搜的簇，从近到远
        // Get the closest nprobe cluster centers
        // The cluster IDs to search for are stored in the first nprobe elements of listids

        // Since the cluster IDs in listidqueries are arranged from closest to farthest, we can iterate from 0
        //  size_t totalCompare = 0;
        for (size_t j = 0; j < warmUpSearchList; j++) {  // j：第几近的簇
            // Search all points in the j-th cluster
            // list represents a cluster
            IVF& list = lists[listids[j]];  // 当前的簇

            // Distance from the query point to the center
            // Number of points in the cluster
            size_t list_size = list.get_list_size();  // 簇里有几个向量

            // 簇里的向量不够多：全部看一遍
            if (list_size < warmUpSearchListSize) {
                // cout << YELLOW << std::format("WARNING: warmupSearchListSize set to list_size({})", list_size) <<
                // RESET << endl; totalCompare += list_size;
                scaner->lite_scan_codes(list_size, list.get_candidate_codes(), list.get_candidate_id(), disi, idxi);
            // 否则只看前 warmUpSearchListSize 个（离簇中心最近的那些）
            } else {
                // totalCompare += warmUpSearchListSize;
                scaner->lite_scan_codes(warmUpSearchListSize, list.get_candidate_codes(), list.get_candidate_id(), disi,
                                        idxi);
            }
        }
        // cout << std::format("warm{} {}", i, totalCompare) << endl;
        // sort_result(metric, k, disi, idxi);
        // disi += k;
        // idxi += k;
        // listids += nprobe;
    }
}

// ############ 混合切的 master（重点），对应 node.cpp 的 GroupWorker ############
//   n：query 数；queries：query 数据；k：top-k；distances、labels：输出最后的结果
void Index::search_group_master(size_t n, const float* queries, size_t k, float* distances, idx_t* labels) {
    this->groupSize = n / param->groupCount;  // 每个 group 有几个 query
    this->blockSize = groupSize / blockCount;  // 每个 block 有几个 query
    // cout << groupSize << " " << blockSize << endl;

    printIndex();

    MyStopWatch watch(true, "search_group_master", CRAN);  // 计时器

    // ===== Step M2：给每个 query 找最近的 nprobe 个簇 =====
    // Find the centroid IDs for the n queries corresponding to nprobe
    if (!probesKnown) findNearNprobeOfCentroidIds(n, queries);  // 新: --load_route 已经算好时，不再算一次

    // ===== Step M3：广播 query 数量、k、query 数据（对应 W2.2、W2.3）=====
    // 3. Broadcast the query count (n) and k (number of nearest neighbors)
    MPI_Bcast(&n, sizeof(n), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, sizeof(k), MPI_BYTE, 0, MPI_COMM_WORLD);  // 广播 k
    MPI_Bcast(const_cast<float*>(queries), n * d, MPI_FLOAT, 0, MPI_COMM_WORLD);  // 广播 query 数据
    // watch.print("nq,querys");

    // 广播每个 query 要搜的簇（对应 W2.4）
    // 4.listidqueries
    MPI_Bcast(listidqueries.get(), n * nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);

    // ===== Step M4：算每个 query 在每个 team 里要比较几个向量 =====
    // Calculate the amount of data to be compared for each query by each worker
    vector<std::unique_ptr<idx_t[]>> queryCompareSize = vector<std::unique_ptr<idx_t[]>>(param->teamCount + 1);  // queryCompareSize[t][q]：query q 在 team t 要比较几个向量
    for (int teamId = 1; teamId <= param->teamCount; teamId++) {
        queryCompareSize[teamId] = std::make_unique<idx_t[]>(n);
    }

    for (size_t q = 0; q < n; q++) {
        idx_t* listIds = listidqueries.get() + q * nprobe;  // 这个 query 要搜的簇
        for (size_t i = 0; i < nprobe; i++) {
            idx_t listId = listIds[i];  // 簇的编号
            for (size_t teamId = 1; teamId <= param->teamCount; teamId++) {
                // 这个簇归这个 team 管：加上簇里的向量数
                if (inTeam(listId, teamId)) {  // 新: 原来按编号的范围判断
                    queryCompareSize[teamId][q] += lists[listId].get_list_size();
                    // cout << format("rank {} q{} listid {}", rank, q, listId) << endl;
                }
            }
        }
    }

    // 算前缀和，worker 用它找到“第 q 个 query 的距离从哪里开始存”
    // Precompute the cumulative sums for the query comparison sizes
    vector<std::unique_ptr<idx_t[]>> queryCompareSizePreSum = vector<std::unique_ptr<idx_t[]>>(param->teamCount + 1);  // queryCompareSizePreSum[t][q]：前 q 个 query 的总数
    for (int teamId = 1; teamId <= param->teamCount; teamId++) {
        queryCompareSizePreSum[teamId] = std::make_unique<idx_t[]>(n + 1);
    }
    for (size_t teamId = 1; teamId <= param->teamCount; teamId++) {
        for (size_t q = 1; q < n + 1; q++) {
            queryCompareSizePreSum[teamId][q] = queryCompareSizePreSum[teamId][q - 1] + queryCompareSize[teamId][q - 1];
        }
    }

    // 发给对应 team 的每个 worker（对应 W2.5）
    // Send the query comparison sizes and precomputed sums to each worker
    for (size_t teamId = 1; teamId <= param->teamCount; teamId++) {
        for (size_t rank = (teamId - 1) * param->teamSize + 1; rank <= teamId * param->teamSize; rank++) {
            // MPI_Send(queryCompareSizePreSum[rank].get(), n,MPI_INT64_T, rank, 0, MPI_COMM_WORLD);
            MPI_Send(queryCompareSize[teamId].get(), n, MPI_INT64_T, rank, 0, MPI_COMM_WORLD);  // 发送：每个 query 要比较几个向量
            MPI_Send(queryCompareSizePreSum[teamId].get(), n + 1, MPI_INT64_T, rank, 0, MPI_COMM_WORLD);  // 发送：前缀和
        }
    }
    // watch.print("queryCompareSize");

    // ===== Step M5：预热，得到每个 query 的初始阈值并广播（对应 W3.1）=====
    // Initialize the heap for the top distances of each query
    std::unique_ptr<float[]> heapTops = std::make_unique<float[]>(n);  // 每个 query 的阈值
    warmUpSearch(n, queries, k, distances, labels, listidqueries.get());  // 预热搜索

    // Initialize heapTops for distance comparisons
    for (size_t i = 0; i < n; i++) {
        heapTops[i] = distances[i * k];  // 堆顶就是目前第 k 近的距离，拿它当阈值
    }

    // Broadcast the heap tops to all workers
    MPI_Bcast(heapTops.get(), n, MPI_FLOAT, 0, MPI_COMM_WORLD);  // 广播阈值
    init_result(METRIC_L2, n * k, distances, labels);  // 阈值拿到了，把预热的 top-k 清空，准备放正式结果

    // 新: 测量：记下每个 query 发出去的阈值，等结果回来后看它松了多少
    sentThreshold.assign(n, 0.0f);
    for (size_t i = 0; i < n; i++) {
        sentThreshold[i] = heapTops[i];
    }
    stalenessSum.assign(param->teamCount, 0.0);
    stalenessMax.assign(param->teamCount, 0.0);
    stalenessCount.assign(param->teamCount, 0);
    noBoundCount.assign(param->teamCount, 0);

    watch.print("Query preparation complete, starting to receive results");

    bool first = false;  // 没有用到
    // MyStopWatch loadWatch; // Load balancing

    // ===== Step M6：收结果。每个 team 一个线程，同时进行 =====
    // Parallel computation of results across multiple teams
#pragma omp parallel for
    for (size_t teamId = 1; teamId <= param->teamCount; teamId++) {
        MyStopWatch recvWatch(true, "Master Recv Watch", CRAN);  // 计时器
        // 新: --dade-stripe：一个 query 的向量分在几个 stripe 里，每个 stripe 各有一个 top-k。
        // 第 1 个 stripe 的直接收进 distances 和 labels（和原来一样，里面已经有前一个 team 的结果），
        // 其他 stripe 的先收到 stripeDis、stripeIds，再合并。没有 stripe 时这两个数组是空的
        const size_t allBlocks = blockSearchOrder.blockCount;
        std::vector<float> stripeDis((allBlocks - blockCount) * blockSize * k);
        std::vector<idx_t> stripeIds((allBlocks - blockCount) * blockSize * k);
        for (size_t groupOrder = 0; groupOrder < param->groupCount; groupOrder++) {  // 第几轮（从 0 开始）
            size_t groupId = groupSearchOrder.workerSearchOrder[teamId][groupOrder];  // 这个 team 这一轮算的 group
            // cout << "teamid" << teamId << "groupId" << groupId << endl;
            // M6.1 收这个 group 的每个 block 的 top-k（对应 W5.4）
#pragma omp parallel for
            for (size_t blockId = 0; blockId < allBlocks; blockId++) {  // 新: 原来是 blockCount
                size_t senderRank =  // 谁发来的：team 里最后一个算这个 block 的 worker
                    blockSearchOrder
                        .searchedWorkerOrder[blockId][blockSearchOrder.searchedWorkerOrder[blockId].size() - 1] +
                    (teamId - 1) * param->teamSize;
                size_t q = groupId * groupSize + blockId * blockSize;  // 这个 block 的第一个 query
                int tag = GroupWorker::getTag(groupId, blockId, allBlocks);  // 新: 原来是 blockCount。标签：哪个 group、哪个 block
                if (blockId >= blockCount) {  // 新: 第 2 个以后的 stripe
                    size_t at = (blockId - blockCount) * blockSize * k;
                    MPI_Recv(stripeDis.data() + at, blockSize * k, MPI_FLOAT, senderRank, tag, MPI_COMM_WORLD,
                             MPI_STATUS_IGNORE);
                    MPI_Recv(stripeIds.data() + at, blockSize * k, MPI_INT64_T, senderRank, tag, MPI_COMM_WORLD,
                             MPI_STATUS_IGNORE);
                    continue;
                }
                // cout << format("blockId {} sender {} group {} team {} q {} tag {}", blockId, senderRank, groupId,
                // teamId, q, tag) << endl;
                MPI_Recv(distances + q * k, blockSize * k, MPI_FLOAT, senderRank, tag, MPI_COMM_WORLD,  // 接收 top-k 距离
                         MPI_STATUS_IGNORE);
                MPI_Recv(labels + q * k, blockSize * k, MPI_INT64_T, senderRank, tag, MPI_COMM_WORLD,  // 接收 top-k 编号
                         MPI_STATUS_IGNORE);
            }

            for (size_t s = 0; s < stripeDis.size(); s++) {  // 新: 合并：比现在第 k 近的更近，就换进去
                size_t q = groupId * groupSize + (s / k) % groupSize;
                if (stripeDis[s] < distances[q * k])
                    heap_replace_top<METRIC_L2>(k, distances + q * k, labels + q * k, stripeDis[s], stripeIds[s]);
            }

            recvWatch.print(format("Received all blocks for team {} group {}", teamId, groupId));

            // 新: 测量：这个 team 是第几个算这个 group 的（第一个用预热的阈值，后面的用前一个 team 的结果）
            size_t stage = 0;
            {
                const auto& chain = groupSearchOrder.searchedWorkerOrder[groupId];
                for (size_t i = 0; i < chain.size(); i++) {
                    if ((size_t)chain[i] == teamId) {
                        stage = i;
                        break;
                    }
                }
            }
            double gapSum = 0;
            double gapMax = 0;
            long long gapCount = 0;
            long long noBound = 0;
            // M6.2 用目前第 k 近的距离当新阈值，通常比预热的更小。
            // 注意：这里没有和旧阈值比较。如果这个 team 没找够 k 个，新阈值会是“无穷远”，比旧的更松：
            // 结果不会错，只是下一个 team 剪枝会变少。
            for (size_t q = groupId * groupSize; q < (groupId + 1) * groupSize; q++) {
                // 新: 测量：算出阈值松了多少
                float sent = sentThreshold[q];
                float after = distances[q * k];
                // top-k 没找够 k 个时阈值是一个极大的数，等于没有阈值，单独计数
                const float kNoBound = 1e30f;
                if (!(sent < kNoBound)) {
                    noBound++;
                } else if (std::isfinite(after) && after > 0.0f && after < kNoBound && sent >= after) {
                    double gap = ((double)sent - (double)after) / (double)after;
                    gapSum += gap;
                    gapCount++;
                    if (gap > gapMax) {
                        gapMax = gap;
                    }
                }
                heapTops[q] = distances[q * k];
            }
            // 新: 测量：几个 team 同时运行，所以要加锁
#pragma omp critical(staleness)
            {
                stalenessSum[stage] += gapSum;
                stalenessCount[stage] += gapCount;
                noBoundCount[stage] += noBound;
                if (gapMax > stalenessMax[stage]) {
                    stalenessMax[stage] = gapMax;
                }
            }

            // M6.3 如果后面还有 team 要算这个 group，把新阈值和 top-k 发给它的每个 worker（对应 W3.2）
            size_t receiverTeam = groupSearchOrder.sendNextWorker[teamId][groupId];  // 下一个算这个 group 的 team；0 = 没有了，已经是最终结果
            if (receiverTeam != 0) {
                size_t q = groupId * groupSize;  // 这个 group 的第一个 query
                for (size_t rank = (receiverTeam - 1) * param->teamSize + 1; rank <= receiverTeam * param->teamSize;
                     rank++) {
                    // cout << format("receiver {} group {} team {} q {} tag {} {}", rank, groupId, teamId, q,
                    // GroupWorker::getDistanceHeapTag(groupId), GroupWorker::getIdHeapTag(groupId)) << endl;
                    MPI_Send(heapTops.get() + q, groupSize, MPI_FLOAT, rank, 0, MPI_COMM_WORLD);  // 发送新阈值
                    MPI_Send(distances + q * k, groupSize * k, MPI_FLOAT, rank, 0, MPI_COMM_WORLD);  // 发送目前的 top-k 距离
                    MPI_Send(labels + q * k, groupSize * k, MPI_INT64_T, rank, 0, MPI_COMM_WORLD);  // 发送目前的 top-k 编号
                }
                // 新: 测量：下一个 team 用的阈值
                for (size_t j = 0; j < groupSize; j++) {
                    sentThreshold[q + j] = heapTops[q + j];
                }
                recvWatch.print(format("Sent heap for group {} to team {}", groupId, receiverTeam));
            }
        }
    }
    watch.print("Receive complete");

    // ===== Step M7：把每个 query 的 top-k 从近到远排好 =====
    // Sort the final results based on distances
    for (int q = 0; q < n; q++) {
        sort_result(METRIC_L2, k, distances + q * k, labels + q * k);
    }
    watch.print("sort result");
    // loadWatch.print("Load Balance Time(first to Last Block)");
    // watch.print("Search complete");

    // cout << CRAN << "finish search" << RESET << endl;
}
// 新: --load-aware：数一下这 n 个 query 把每个簇搜了几次
std::vector<double> Index::countProbes(size_t n, const float* queries, Param* param, size_t workerCount) {
    this->param = param;  // findNearNprobeOfCentroidIds 要用。preSearch 会再设一次
    this->workerCount = workerCount;
    findNearNprobeOfCentroidIds(n, queries);
    std::vector<double> probes(nlist, 0);
    for (size_t i = 0; i < n * nprobe; i++) probes[listidqueries[i]]++;
    return probes;
}

// 新: --load_route：把 query 换一个次序再搜，搜完把结果放回原来的次序
void Index::searchRouted(size_t n, const float* queries, size_t k, float* distances, idx_t* labels) {
    // Step 1：每个 query 要搜哪些簇
    findNearNprobeOfCentroidIds(n, queries);
    // Step 2：决定新的次序，第 i 行放第 row[i] 个 query
    std::vector<size_t> firstTeam;  // 每个 group 第一个搜的 team
    for (const auto& chain : groupSearchOrder.searchedWorkerOrder) firstTeam.push_back((size_t)chain[0]);
    const std::vector<size_t> row = loadaware::route(listidqueries.get(), n, nprobe, listTeam, firstTeam);
    // Step 3：按新的次序，把 query 和它们要搜的簇抄一份
    std::unique_ptr<idx_t[]> asked = std::move(listidqueries);  // 原来的次序，最后要还回去
    listidqueries = std::make_unique<idx_t[]>(n * nprobe);
    std::vector<float> sorted(n * d), dis(n * k);
    std::vector<idx_t> ids(n * k);
#pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        std::copy_n(queries + row[i] * d, d, sorted.data() + i * d);
        std::copy_n(asked.get() + row[i] * nprobe, nprobe, listidqueries.get() + i * nprobe);
    }
    // Step 4：照常搜索
    init_result(metric, n * k, dis.data(), ids.data());
    probesKnown = true;
    search_group_master(n, sorted.data(), k, dis.data(), ids.data());
    probesKnown = false;
    // Step 5：把结果放回原来的次序
    for (size_t i = 0; i < n; i++) {
        std::copy_n(dis.data() + i * k, k, distances + row[i] * k);
        std::copy_n(ids.data() + i * k, k, labels + row[i] * k);
    }
    listidqueries = std::move(asked);
}

// ############ 只按维度切的 master，对应 node.cpp 的 Worker::search ############
// 参数和 search_group_master 一样。
void Index::single_thread_search_block(size_t n, const float* queries, size_t k, float* distances, idx_t* labels) {
    this->blockSize = n / blockCount;  // 每个 block 有几个 query
    printIndex();
    MyStopWatch watch(false);  // 计时器
    // Step 1：给每个 query 找最近的 nprobe 个簇
    // The n query vectors correspond to nprobe cluster center IDs
    findNearNprobeOfCentroidIds(n, queries);
    // watch.print("findNearNprobeOfCentroidIds");

    // Step 2：算每个 query 一共要比较几个向量
    // Calculate how many vectors each query needs to compare with
    std::unique_ptr<idx_t[]> queryCompareSize = std::make_unique<idx_t[]>(n);  // 每个 query 要比较几个向量
#pragma omp parallel for
    for (size_t q = 0; q < n; q++) {
        for (size_t i = 0; i < nprobe; i++) {
            queryCompareSize[q] += lists[listidqueries[q * nprobe + i]].get_list_size();
        }
    }

    // To calculate the offset for the q-th vector's distancesForQueries, the offset is queryCompareSizePreSum[q], note the size is n + 1
    std::unique_ptr<idx_t[]> queryCompareSizePreSum = std::make_unique<idx_t[]>(n + 1);  // 前缀和
    for (size_t q = 1; q < n + 1; q++) {
        queryCompareSizePreSum[q] = queryCompareSizePreSum[q - 1] + queryCompareSize[q - 1];
    }
    // The total number of vectors compared by all query vectors
    idx_t totalQueryCompareSize = queryCompareSizePreSum[n - 1] + queryCompareSize[n - 1];  // 所有 query 一共要比较几次（没有用到）

    std::unique_ptr<idx_t[]> queryCompareSizeForBlocks = std::make_unique<idx_t[]>(blockCount);  // 每个 block 要比较几次（没有用到）
    for (size_t i = 0; i < blockCount; i++) {
        size_t queryStart = i * blockSize;  // 这个 block 的第一个 query
        idx_t compareSizeForBlock = queryCompareSizePreSum[queryStart + blockSize] - queryCompareSizePreSum[queryStart];  // 这个 block 要比较几次
        queryCompareSizeForBlocks[i] = compareSizeForBlock;
    }
    // watch.print("queryCompareSize");

    // Step 3：广播 query 数量、k、query 数据、要搜的簇、要比较几个向量
    // 3. nq, querys
    MPI_Bcast(&n, sizeof(n), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, sizeof(k), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(const_cast<float*>(queries), n * d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    // watch.print("nq,querys");

    // 4.listidqueries
    MPI_Bcast(listidqueries.get(), n * nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);
    // 5.queryCompareSize
    MPI_Bcast(queryCompareSize.get(), n, MPI_INT64_T, 0, MPI_COMM_WORLD);
    // 6.queryCompareSizePreSum
    MPI_Bcast(queryCompareSizePreSum.get(), (n + 1), MPI_INT64_T, 0, MPI_COMM_WORLD);

    // Step 4：得到每个 query 的阈值并广播
    // Max heap
    // 做法一（--fullWarmUp）：直接用标准答案的第 k 近距离
    if (param->fullWarmUp) {
        if (param->heapTops) {
            MPI_Bcast(param->heapTops, n, MPI_FLOAT, 0, MPI_COMM_WORLD);
        } else {
            cerr << "heapTop not exist" << endl;
            exit(1);
        }
    // 做法二（默认）：预热搜索
    } else {
        std::unique_ptr<float[]> heapTops = std::make_unique<float[]>(n);  // 每个 query 的阈值
        warmUpSearch(n, queries, k, distances, labels, listidqueries.get());
        // watch.print("warmupSearch");
        for (size_t i = 0; i < n; i++) {
            heapTops[i] = distances[i * k];
        }
        // Broadcast the max heap
        MPI_Bcast(heapTops.get(), n, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    // Reset the heap values that were warmed up
    init_result(METRIC_L2, n * k, distances, labels);

    // Step 5：收每个 block 的 top-k
    watch.print("search block before loop");

    bool first = false;  // 是否已经收到第一个 block
    MyStopWatch loadWatch;  // Load balancing  // 计时：第一个 block 到最后一个 block 隔了多久
#pragma omp parallel for
    for (size_t blockId = 0; blockId < blockCount; blockId++) {
        size_t senderRank = blockSearchedOrder[blockId][blockSearchedOrder[blockId].size() - 1];  // 谁发来的：最后一个算这个 block 的 worker
        size_t q = blockId * blockSize;  // 这个 block 的第一个 query
        size_t queryOffset = queryCompareSizePreSum[q];  // 没有用到
        MPI_Recv(distances + q * k, blockSize * k, MPI_FLOAT, senderRank, blockId, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收 top-k 距离
        MPI_Recv(labels + q * k, blockSize * k, MPI_INT64_T, senderRank, blockId, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收 top-k 编号
        uniWatch.print(format("master receive block {}", blockId), false);
        // cout << format("master received block({}) from node({})", blockId, senderRank) << endl;
        if (first == false) {
            first = true;
            loadWatch.reset();
        }
    }
    loadWatch.print("Load Balance Time(first to Last Block)");
    watch.print("searchblock");

    cout << CRAN << "finish search" << RESET << endl;
}
// ############ 只按向量切的 master，对应 node.cpp 的 BaseWorker ############
// 参数和 search_group_master 一样。
void Index::search_divide_ivf(size_t n, const float* queries, size_t k, float* distances, idx_t* labels) {
    printIndex();
    MyStopWatch watch(true);  // 计时器
    // Step 1：给每个 query 找最近的 nprobe 个簇
    // The n query vectors correspond to nprobe cluster center IDs
    findNearNprobeOfCentroidIds(n, queries);
    watch.print("findNearNprobeOfCentroidIds");

    // Step 2：广播 query 数量、k、query 数据、要搜的簇
    // 3. nq, k, querys
    MPI_Bcast(&n, sizeof(n), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, sizeof(k), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(const_cast<float*>(queries), n * d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    watch.print("nq,querys");

    // 4.listidqueries
    MPI_Bcast(listidqueries.get(), n * nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);
    if (presumeK * presumeNq < n * k) {
        // distancesForNQuerys = std::make_unique<float[]>(totalQueryCompareSize);
        cerr << "presumeK and presumeNq too small" << endl;
        exit(1);
    }

    // Step 3：预热，得到每个 query 的阈值并广播
    std::unique_ptr<float[]> heapTops = std::make_unique<float[]>(n);  // 每个 query 的阈值
    warmUpSearch(n, queries, k, distances, labels, listidqueries.get());
    // watch.print("warmupSearch");
    for (size_t i = 0; i < n; i++) {
        heapTops[i] = distances[i * k];
    }
    // printVector(heapTops.get(), n, RED);
    MPI_Bcast(heapTops.get(), n, MPI_FLOAT, 0, MPI_COMM_WORLD);

    init_result(METRIC_L2, n * k, distances, labels);

    // Step 4：收每个 worker 的 top-k
    bool first = false;  // 是否已经收到第一个 worker 的结果
    MyStopWatch loadWatch;  // Load balancing  // 计时：第一个 worker 到最后一个 worker 隔了多久
#pragma omp parallel for
    for (size_t rank = 1; rank <= workerCount; rank++) {
        // uniWatch.print(format("master waiting block {}", blockId), false);
        MPI_Recv(distancesHeapBuffer[rank].get(), n * k, MPI_FLOAT, rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收 top-k 距离
        MPI_Recv(labelsHeapBuffer[rank].get(), n * k, MPI_INT64_T, rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收 top-k 编号
        uniWatch.print(format("master receive rank {}", rank), false);
        if (first == false) {
            first = true;
            loadWatch.reset();
        }
    }
    loadWatch.print("Load Balance Time(first to Last Block)");
    watch.print("searchblock");

    // Step 5：合并。每个 worker 都给了一份 top-k，从里面选出真正的 top-k
#pragma omp parallel for
    for (size_t q = 0; q < n; q++) {
        float* disHeap = distances + q * k;  // 当前 query 的最终 top-k 距离
        idx_t* idHeap = labels + q * k;  // 当前 query 的最终 top-k 编号
        // size_t queryOffset = k * q;
        for (size_t rank = 1; rank <= workerCount; rank++) {
            for (size_t i = k * q; i < k * q + k; i++) {  // i：这个 worker 的 top-k 里的第几个
                float dis = distancesHeapBuffer[rank][i];  // 候选的距离
                if (dis < disHeap[0]) {
                    // Compare with the heap top
                    idx_t id = labelsHeapBuffer[rank][i];  // 候选的编号
                    heap_replace_top<MetricType::METRIC_L2>(k, disHeap, idHeap, dis, id);
                }
            }
        }
        sort_result(metric, k, disHeap, idHeap);
    }
    watch.print("heap");

    cout << CRAN << "finish search" << RESET << endl;
}
// 打印索引的基本信息
void Index::printIndex() {
    cout << YELLOW << "Index:[";
    cout << "d:" << d;
    cout << ",nlist:" << nlist;
    cout << ",nprobe:" << nprobe;
    cout << ",node:" << workerCount;
    cout << "]";
    cout << endl;
}
// 单机版搜索的最简版：不剪枝（目前没被调用）。
void Index::single_thread_search_simple(size_t n, const float* queries, size_t k, float* distances, idx_t* labels,
                                        float ratio, Stats* stats) {
    // n is the number of query vectors, queries is the starting position of the query vectors, 
    // distances is where the results are stored, and k refers to the top k results.

    std::unique_ptr<IVFScanBase> scaner_quantizer = get_scanner(metric, OPT_NONE, nprobe);  // 搜索最近的聚类中心  // 找最近的簇用的扫描器
    std::unique_ptr<IVFScanBase> scaner = get_scanner(metric, opt_level, k);                // 在聚类中心内部搜  // 在簇里搜索用的扫描器

    std::unique_ptr<float[]> centroid2queries =  // 每个 query 到最近 nprobe 个簇中心的距离
        std::make_unique<float[]>(n * nprobe);                   // n个查询向量到nprobe个聚类中心的距离
    auto listidqueries = std::make_unique<idx_t[]>(n * nprobe);  // 最近的nprobe个聚类中心的id  // 每个 query 最近的 nprobe 个簇
    init_result(metric, n * nprobe, centroid2queries.get(),
                listidqueries.get());  // 优先队列，存储离n个查询向量最近的nprobe个聚类中心

    // 下面四个向量都和i绑定，也就是和每一个查询绑定
    float* disi = distances;                          // 结果，查询向量最近的k个向量的距离
    idx_t* idxi = labels;                             // 结果，查询向量最近的k个向量的id
    float* centroids2query = centroid2queries.get();  // 单个查询对应的距离
    idx_t* listids = listidqueries.get();             // 单个查询对应的聚类中心id

    for (size_t i = 0; i < n; i++) {
        // 每一个i对应一个查询
        scaner_quantizer->set_query(queries + i * d);
        scaner->set_query(queries + i * d);
        // 获取最近的nprobe个聚类中心
        scaner_quantizer->lite_scan_codes(nlist, centroid_codes.get(),
                                          reinterpret_cast<const size_t*>(centroid_ids.get()),
                                          centroids2query,  // ret
                                          listids);         // ret , 分别对应堆
        // 要查的聚类id存储在listids的前nprobe个
        sort_result(metric, nprobe, centroids2query, listids);

        if (metric == MetricType::METRIC_L2) {
            for (size_t j = 0; j < nprobe; j++) {
                // 在第j个聚类中搜索所有点
                // list代表聚类
                IVF& list = lists[listids[j]];

                // 查询点到中心的距离
                float centroid2query = centroids2query[j];  // query 到簇中心的距离
                // 聚类中的点的数量
                size_t list_size = list.get_list_size();

                size_t scan_begin = 0;  // 从第几个向量开始看（没有用到）
                size_t scan_end = list_size;  // 看到第几个向量为止（没有用到）

                // Perform the scan for the candidates in the cluster
                scaner->lite_scan_codes(list_size, list.get_candidate_codes(), list.get_candidate_id(),
                                        disi,   // Output: distances
                                        idxi);  // Output: IDs of the closest candidates
            }
        }
        // Sort the results for the current query and retrieve the top k closest points
        sort_result(metric, k, disi, idxi);
        disi += k;
        idxi += k;
        centroids2query += nprobe;
        listids += nprobe;
    }
}



// 单机版搜索（--mode original 用的就是它），单线程处理 n 个 query。
//   ratio：搜索比例；stats：输出统计信息
void Index::single_thread_search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio,
                                 Stats* stats) {
    // Step 1：准备两个扫描器和临时空间
    // n是查询向量的数量，queries是查询向量的起始位置，distance是结果存放的起始位置, k指前k个
    std::unique_ptr<IVFScanBase> scaner_quantizer = get_scanner(metric, OPT_NONE, nprobe);  // 搜索最近的聚类中心  // 找最近的簇用的扫描器
    std::unique_ptr<IVFScanBase> scaner = get_scanner(metric, opt_level, k);                // 在聚类中心内部搜  // 在簇里搜索用的扫描器

    std::unique_ptr<float[]> centroid2queries =  // 每个 query 到最近 nprobe 个簇中心的距离
        std::make_unique<float[]>(n * nprobe);                   // n个查询向量到nprobe个聚类中心的距离
    auto listidqueries = std::make_unique<idx_t[]>(n * nprobe);  // 最近的nprobe个聚类中心的id  // 每个 query 最近的 nprobe 个簇
    init_result(metric, n * nprobe, centroid2queries.get(),
                listidqueries.get());  // 优先队列，存储离n个查询向量最近的nprobe个聚类中心

    // 下面四个向量都和i绑定，也就是和每一个查询绑定
    float* simi = distances;  // 当前 query 的 top-k 距离
    idx_t* idxi = labels;  // 当前 query 的 top-k 编号
    float* centroids2query = centroid2queries.get();  // 单个查询对应的距离
    idx_t* listids = listidqueries.get();             // 单个查询对应的IVF聚类中心id

    for (size_t i = 0; i < n; i++) {
        // Step 2：找最近的 nprobe 个簇
        // 每一个i对应一个查询
        scaner_quantizer->set_query(queries + i * d);
        scaner->set_query(queries + i * d);
        // 把和nlist个聚类中心计算距离的结果放进centroids2query这个堆里面
        scaner_quantizer->lite_scan_codes(nlist, centroid_codes.get(),
                                          reinterpret_cast<const size_t*>(centroid_ids.get()),
                                          centroids2query,  // ret
                                          listids);         // ret , 分别对应两个堆
        // 取前nprobe个聚类中心
        sort_result(metric, nprobe, centroids2query, listids);

        // Step 3：在这些簇里逐个算距离（L2）
        if (metric == MetricType::METRIC_L2) {
            for (size_t j = 0; j < nprobe; j++) {
                // 在第j个聚类中搜索所有点
                // list代表聚类
                IVF& list = lists[listids[j]];

                // 查询点到中心的距离
                float centroid2query = centroids2query[j];
                // 聚类中的点的数量
                size_t list_size = list.get_list_size();

                std::unique_ptr<bool[]> if_skip = std::make_unique<bool[]>(list_size);  // 每个向量是否可以跳过（剪枝代码已注释掉，所以不会跳过）

                size_t skip_count = 0;  // 太靠近簇中心、可以跳过的向量数（现在一直是 0）
                size_t skip_count_large = 0;  // 太远离簇中心、可以跳过的向量数（现在一直是 0）
                size_t scan_begin = 0;  // 从第几个向量开始看
                size_t scan_end = list_size;  // 看到第几个向量为止

                // 下面注释掉的是 Tribase 的三角不等式剪枝：不算距离，就能判断某些向量不可能进 top-k
                // if (opt_level & OptLevel::OPT_TRIANGLE) {
                //     const float* sqrt_candidate2centroid = list.get_sqrt_candidate2centroid();
                //     const float* candidate2centroid = list.get_candidate2centroid();
                //     float sqrt_simi = ratio * sqrt(simi[0]);  // TODO:
                //     float sqrt_centroid2query = sqrt(centroid2query);
                //     for (size_t ii = 0; ii < list_size; ii++) {
                //         float tmp = sqrt_simi + sqrt_candidate2centroid[ii];
                //         if (tmp < sqrt_centroid2query) {
                //             skip_count++;
                //         } else {
                //             break;
                //         }
                //     }

                //     for (int64_t ii = list_size - 1; ii >= 0; ii--) {
                //         float tmp_large = sqrt_simi + sqrt_centroid2query;
                //         tmp_large *= tmp_large;
                //         if (tmp_large < candidate2centroid[ii]) {
                //             skip_count_large++;
                //         } else {
                //             break;
                //         }
                //     }
                //     scan_begin = skip_count;
                //     scan_end -= skip_count_large;
                // }

                IF_STATS {
                    stats->skip_triangle_count += skip_count;
                    stats->skip_triangle_large_count += skip_count_large;
                    stats->total_count += list_size;
                }

                scaner->scan_codes(scan_begin, scan_end, list_size, list.get_candidate_codes(), list.get_candidate_id(),
                                   list.get_candidate_norms(), centroid2query, list.get_candidate2centroid(),
                                   list.get_sqrt_candidate2centroid(), sub_k, list.get_sub_nearest_IP_id(),
                                   list.get_sub_nearest_IP_dis(), list.get_sub_farest_IP_id(),
                                   list.get_sub_farest_IP_dis(), list.get_sub_nearest_L2_id(),
                                   list.get_sub_nearest_L2_dis(), if_skip.get(), simi, idxi, stats,
                                   centroid_codes.get() + listids[j] * d);
            }
        // Step 3：在这些簇里逐个算距离（内积）
        } else {
            for (size_t j = 0; j < nprobe; j++) {
                IVF& list = lists[listids[j]];  // 当前的簇
                const float* candidate2centroid = list.get_candidate2centroid();  // 每个向量和簇中心的内积（余弦）
                float centroid2query = centroids2query[j];  // query 和簇中心的内积（余弦）
                float s_centroid2query = sqrt(1 - centroid2query * centroid2query);  // query 和簇中心夹角的正弦
                float s_simi = sqrt(1 - simi[0] * simi[0]);  // 当前第 k 好的夹角的正弦
                size_t list_size = list.get_list_size();  // 簇里有几个向量
                size_t scan_begin = 0;  // 从第几个向量开始看
                size_t scan_end = list_size;  // 看到第几个向量为止
                // 三角剪枝：夹角太大或太小的向量不可能进 top-k，从两头去掉
                if (opt_level & OptLevel::OPT_TRIANGLE) {
                    float min_cut_degree_cos;  // 余弦的下限
                    float max_cut_degree_cos;  // 余弦的上限
                    if (simi[0] < centroid2query) {  // 0 ~ c + s
                        max_cut_degree_cos = 1;
                        min_cut_degree_cos = simi[0] * centroid2query - s_simi * s_centroid2query;
                        while (scan_begin < scan_end && candidate2centroid[scan_end - 1] < min_cut_degree_cos) {
                            scan_end--;
                        }
                    } else {  // c - s ~ c + s
                        max_cut_degree_cos = simi[0] * centroid2query + s_simi * s_centroid2query;
                        min_cut_degree_cos = simi[0] * centroid2query - s_simi * s_centroid2query;
                        while (scan_begin < scan_end && candidate2centroid[scan_begin] > max_cut_degree_cos) {
                            scan_begin++;
                        }
                        while (scan_begin < scan_end && candidate2centroid[scan_end - 1] < min_cut_degree_cos) {
                            scan_end--;
                        }
                    }
                    IF_STATS {
                        stats->skip_triangle_count += scan_begin + list_size - scan_end;
                        stats->total_count += list_size;
                    }
                }
                scaner->scan_codes(scan_begin, scan_end, list_size, list.get_candidate_codes(), list.get_candidate_id(),
                                   simi, idxi);
            }
        }
        // Step 4：排好序，换到下一个 query
        sort_result(metric, k, simi, idxi);

        simi += k;
        idxi += k;
        centroids2query += nprobe;
        listids += nprobe;
    }
}

// 单机版搜索，只看编号在 [startIVF, startIVF + ivfCount) 里的簇。返回一共搜了几个簇。
// 只有 param->divideIVFVersionOriginal 为 true 时才用，默认是 false。
int Index::single_thread_search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio,
                                Stats* stats, size_t startIVF, size_t ivfCount) {
    // n是查询向量的数量，queries是查询向量的起始位置，distance是结果存放的起始位置, k指前k个
    std::unique_ptr<IVFScanBase> scaner_quantizer = get_scanner(metric, OPT_NONE, nprobe);  // 搜索最近的聚类中心  // 找最近的簇用的扫描器
    std::unique_ptr<IVFScanBase> scaner = get_scanner(metric, opt_level, k);                // 在聚类中心内部搜  // 在簇里搜索用的扫描器

    std::unique_ptr<float[]> centroid2queries =  // 每个 query 到最近 nprobe 个簇中心的距离
        std::make_unique<float[]>(n * nprobe);  // n个查询向量到nprobe个聚类中心的距离
    std::unique_ptr<idx_t[]> listidqueries = std::make_unique<idx_t[]>(n * nprobe);  // 最近的nprobe个聚类中心的id  // 每个 query 最近的 nprobe 个簇
    init_result(metric, n * nprobe, centroid2queries.get(),
                listidqueries.get());  // 优先队列，存储离n个查询向量最近的nprobe个聚类中心

    // 下面四个向量都和i绑定，也就是和每一个查询绑定
    float* simi = distances;  // 当前 query 的 top-k 距离
    idx_t* idxi = labels;  // 当前 query 的 top-k 编号
    float* centroids2query = centroid2queries.get();  // 单个查询对应的距离
    idx_t* listids = listidqueries.get();             // 单个查询对应的IVF聚类中心id

    int calculatedCount = 0;  // 一共搜了几个簇

    for (size_t i = 0; i < n; i++) {
        // 每一个i对应一个查询
        scaner_quantizer->set_query(queries + i * d);
        scaner->set_query(queries + i * d);
        // 把和nlist个聚类中心计算距离的结果放进centroids2query这个堆里面
        scaner_quantizer->lite_scan_codes(nlist, centroid_codes.get(),
                                          reinterpret_cast<const size_t*>(centroid_ids.get()),
                                          centroids2query,  // ret
                                          listids);         // ret , 分别对应两个堆
        // 取前nprobe个聚类中心
        sort_result(metric, nprobe, centroids2query, listids);

        if (metric == MetricType::METRIC_L2) {
            for (size_t j = 0; j < nprobe; j++) {
                // 在第j个聚类中搜索所有点
                // list代表聚类
                idx_t ivfId = listids[j];  // 簇的编号
                // 不在范围里的簇，跳过
                if (!(ivfId >= startIVF && ivfId < startIVF + ivfCount)) {
                    continue;
                }
                calculatedCount++;
                IVF& list = lists[listids[j] - startIVF];  // 当前的簇

                // 查询点到中心的距离
                float centroid2query = centroids2query[j];
                // 聚类中的点的数量
                size_t list_size = list.get_list_size();

                std::unique_ptr<bool[]> if_skip = std::make_unique<bool[]>(list_size);  // 没有用到

                size_t skip_count = 0;  // 没有用到，一直是 0
                size_t skip_count_large = 0;  // 没有用到，一直是 0
                size_t scan_begin = 0;  // 没有用到
                size_t scan_end = list_size;  // 没有用到

                for (size_t v = 0; v < list_size; v++) {  // v：簇里的第几个向量
                    const float* candicate = list.get_candidate_codes() + v * d;  // 当前向量
                    float dis = 0;  // 完整距离
                    dis = calculatedEuclideanDistance(queries + i * d, candicate, d);
                    if (dis < simi[0]) {
                        // 比堆顶
                        heap_replace_top<METRIC_L2>(k, simi, idxi, dis, list.get_candidate_id()[v]);
                    }
                }

                IF_STATS {
                    stats->skip_triangle_count += skip_count;
                    stats->skip_triangle_large_count += skip_count_large;
                    stats->total_count += list_size;
                }
            }
        }
        sort_result(metric, k, simi, idxi);

        simi += k;
        idxi += k;
        centroids2query += nprobe;
        listids += nprobe;
    }
    return calculatedCount;
}

// ############ 搜索的总入口，由 query.cpp 的 Step 13.2 调用 ############
//   n：query 数；queries：query 数据；k：top-k
//   distances、labels：输出，n 行 k 列；ratio：搜索比例
//   返回统计信息（只有单机版才有内容）
Stats Index::search(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, float ratio) {
    if (n == 0) {
        return Stats();
    }
    // 检查：搜索用的优化等级，建索引时必须已经准备好
    if ((opt_level & added_opt_level) != opt_level) {
        std::cerr << "opt_level: " << opt_level << " added_opt_level: " << added_opt_level << std::endl;
        throw std::runtime_error("opt_level is not subset of added_opt_level");
    }
    // nprobe 最多等于簇的总数
    if (nprobe > nlist) {
        nprobe = nlist;
    }
    // distances holds the final results: for each of nq queries, the corresponding k nearest distances in each row,
    // labels contains the corresponding ids of the nearest vectors
    // Each row in distances corresponds to a query and is treated as a priority queue with capacity k
    // 先把结果清空成“无穷远”
    init_result(metric, n * k, distances, labels);

    // 按切法，调用对应的函数
    if (param) {
        if (param->mode == SearchMode::DIVIDE_DIM) {  // 只按维度切
            std::cout << BLUE << "Block version of search" << RESET << std::endl;
            single_thread_search_block(n, queries, k, distances, labels);
        } else if (param->mode == SearchMode::DIVIDE_IVF) {  // 只按向量切
            std::cout << BLUE << "Divide IVF version of search" << RESET << std::endl;
            search_divide_ivf(n, queries, k, distances, labels);
        } else if (param->mode == SearchMode::DIVIDE_GROUP) {  // 混合切（默认）
            std::cout << BLUE << "Group version of search" << RESET << std::endl;
            if (loadRoute) searchRouted(n, queries, k, distances, labels);  // 新: --load_route
            else search_group_master(n, queries, k, distances, labels);
        } else if (param->mode == SearchMode::ORIGINAL) {  // 单机版
            cout << YELLOW << "Original version of search" << endl;

            size_t nt = std::min(static_cast<size_t>(omp_get_max_threads()), n);  // 线程数
            size_t batch_size = n / nt;  // 每个线程至少处理几个 query
            size_t extra = n % nt;  // 除不尽剩下几个，前 extra 个线程各多拿一个
            std::vector<Stats> stats(nt);  // 每个线程自己的统计信息

            // 把n个查询交给多线程
#pragma omp parallel for num_threads(nt)
            for (size_t i = 0; i < nt; i++) {
                // cout << " orint = " << omp_get_num_threads() << endl;
                size_t start, end;  // 这个线程处理 [start, end) 的 query
                if (i < extra) {
                    start = i * (batch_size + 1);
                    end = start + batch_size + 1;
                } else {
                    start = i * batch_size + extra;
                    end = start + batch_size;
                }
                if (start < end) {
                    // end - start是查询向量的数量，queries + start * d是查询向量的起始位置，distance + start * k
                    // 是结果存放的起始位置
                    if (param->divideIVFVersionOriginal) {
                        single_thread_search(end - start, queries + start * d, k, distances + start * k,
                                             labels + start * k, ratio, &stats[i], param->startIVFId, param->ivfCount);

                    } else {
                        single_thread_search(end - start, queries + start * d, k, distances + start * k, labels +
                        start * k, ratio,
                                         &stats[i]);
                        // single_thread_search_simple(end - start, queries + start * d, k, distances + start * k,
                        //                             labels + start * k, ratio, &stats[i]);
                    }
                }
            }

            [[maybe_unused]] Stats total_stats = mergeStats(stats);  // 把所有线程的统计信息加起来
            return total_stats;
        }
    }
    return Stats();
}

// 把索引保存到文件 path。写的顺序必须和 load_index 读的顺序一样。
void Index::save_index(std::string path) const {
    prepareDirectory(path);
    std::ofstream out(path, std::ios::binary);  // 输出文件
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open file " + path);
    }
    // Step 1：写基本参数
    out.write(reinterpret_cast<const char*>(&d), sizeof(size_t));
    out.write(reinterpret_cast<const char*>(&nlist), sizeof(size_t));
    // out.write(reinterpret_cast<const char*>(&nprobe), sizeof(size_t));
    out.write(reinterpret_cast<const char*>(&metric), sizeof(MetricType));
    out.write(reinterpret_cast<const char*>(&added_opt_level), sizeof(OptLevel));
    out.write(reinterpret_cast<const char*>(&sub_k), sizeof(size_t));
    out.write(reinterpret_cast<const char*>(&sub_nlist), sizeof(size_t));
    out.write(reinterpret_cast<const char*>(&sub_nprobe), sizeof(size_t));

    // Step 2：写簇中心
    out.write(reinterpret_cast<const char*>(centroid_codes.get()), nlist * d * sizeof(float));
    // out.write(reinterpret_cast<const char*>(centroid_ids.get()), nlist * sizeof(idx_t)); // 0 ~ nlist-1

    // Step 3：写每个簇（空的簇不写）：先写簇编号，再写簇的内容
    for (size_t i = 0; i < nlist; i++) {
        if (lists[i].get_list_size() > 0) {
            out.write(reinterpret_cast<const char*>(&i), sizeof(size_t));
            lists[i].save_IVF(out);
        }
    }
}


// 从文件 path 加载索引
void Index::load_index(std::string path) {
    std::ifstream in(path, std::ios::binary);  // 输入文件
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open file " + path);
    }
    // Step 1：读基本参数
    in.read(reinterpret_cast<char*>(&d), sizeof(size_t));
    in.read(reinterpret_cast<char*>(&nlist), sizeof(size_t));
    // in.read(reinterpret_cast<char*>(&nprobe), sizeof(size_t));
    in.read(reinterpret_cast<char*>(&metric), sizeof(MetricType));
    in.read(reinterpret_cast<char*>(&added_opt_level), sizeof(OptLevel));
    opt_level = OptLevel::OPT_NONE;  // 搜索时默认不用优化
    in.read(reinterpret_cast<char*>(&sub_k), sizeof(size_t));
    in.read(reinterpret_cast<char*>(&sub_nlist), sizeof(size_t));
    in.read(reinterpret_cast<char*>(&sub_nprobe), sizeof(size_t));

    // Step 2：读簇中心；簇编号就是 0 ~ nlist-1，不用存
    centroid_codes = std::make_unique<float[]>(nlist * d);
    in.read(reinterpret_cast<char*>(centroid_codes.get()), nlist * d * sizeof(float));
    centroid_ids = std::make_unique<idx_t[]>(nlist);
    std::iota(centroid_ids.get(), centroid_ids.get() + nlist, 0);

    // Step 3：一个簇一个簇地读，直到文件结束
    lists = std::make_unique<IVF[]>(nlist);
    Stopwatch watch;  // 计时器，每 2 秒打印一次进度
    while (true) {
        size_t listid;  // 簇的编号
        in.read(reinterpret_cast<char*>(&listid), sizeof(size_t));
        if (in.eof()) {
            break;
        }
        lists[listid].load_IVF(in);
        if (watch.elapsedSeconds() > 2) {
            watch.reset();
            std::cout << std::format("loaded list {}/{}, size {}", listid, nlist, lists[listid].get_list_size())
                      << std::endl;
        }
    }
}

// 内容已全部注释掉，什么都不做
void Index::load_SPANN(std::string path) {
    // std::filesystem::path p(path);
    // std::ifstream in(p / "selected.bin", std::ios::binary);
    // if (!in.is_open()) {
    //     throw std::runtime_error("Cannot open file " + (p / "selected.bin").string());
    // }
    // nlist = in.tellg() / sizeof(int32_t);
    // centroid_ids = std::make_unique<idx_t[]>(nlist);
    // in.seekg(0);
    // if (!in.read(reinterpret_cast<char*>(centroid_ids.get()), nlist * sizeof(int32_t))) {
    //     throw std::runtime_error("Cannot read file " + (p / "selected.bin").string());
    // }
    // in.close();

    // std::ifstream in2(p / "selection.bin", std::ios::binary);
    // size_t listno = 0;
    // while (true) {
    //     int32_t node, tonode;
    //     in2.read(reinterpret_cast<char*>(&node), sizeof(int32_t));
    //     in2.read(reinterpret_cast<char*>(&tonode), sizeof(int32_t));
    //     if (tonode == listno) {
    //         // lists[listno].load_SPANN(p, node);
    //     }
    //     if (in2.eof()) {
    //         break;
    //     }
    // }
}

}  // namespace harmony