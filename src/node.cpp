// ============================================================================
// node.cpp：三种 worker 的实现。
//
// 重点看 GroupWorker（混合切，Harmony 的主要方法），它的步骤是：
//   Step W1  init()          接收自己的簇，只留自己那段维度，分配空间
//   Step W2  receiveQuery()  接收 query、要搜的簇、每个 query 要比较几个向量
//   Step W3  search()        接收阈值，然后一轮一轮地算，每轮一个 group
//   Step W4  searchGroup()   一轮：把这个 group 的几个 block 都算完，谁先准备好就先算谁
//   Step W5  searchBlock()   一步：算一个 block 的部分距离、剪枝，再传给下一个 worker 或发给 master
//
// 和 master（Index.cpp）的对应关系：
//   worker 的 W1         ←  master 的 Step M1（Index::preSearch）发数据
//   worker 的 W2、W3 开头 ←  master 的 Step M2~M5（Index::search_group_master）发 query 和阈值
//   worker 的 W5 结尾    →  master 的 Step M6 收结果
//
// MPI 的几个函数：
//   MPI_Bcast  广播：rank 0 发，所有人收（master 和 worker 写的是同一句）
//   MPI_Send / MPI_Recv    发送 / 接收，会等待
//   MPI_Isend / MPI_Irecv  发送 / 接收，不等待，马上返回；之后用 MPI_Test 查、用 MPI_Wait 等
//   MPI_Barrier  等所有进程都到这里才继续
// ============================================================================
#include "node.h"

#include "Index.h"
namespace harmony {


// ###################### Worker：只按维度切（--mode block）######################
// 初始化：接收向量数据，分配空间。rank：自己的编号；blockSend：是否用阻塞式发送。
// 对应 master 的 Index::preSearch 里 DIVIDE_DIM 那一段，收发的顺序必须完全一样。
void Worker::init(int rank, bool blockSend) {
    // Timer object to measure initialization times.  // 计时器
    MyStopWatch watch(false);

    this->rank = rank;
    this->blockSend = blockSend;

    // Step 1：接收基本信息
    // Initialize configuration info by broadcasting InitInfo structure from the root (rank 0) process.
    MPI_Bcast(&info, sizeof(InitInfo), MPI_BYTE, 0, MPI_COMM_WORLD);
    // info.print();

    // Step 2：建一个空索引，准备放自己那部分向量
    // Initialize the index with parameters from InitInfo.
    index = std::make_unique<Index>(info.d, info.nlist, info.nprobe);

    // Step 3：接收每个簇有几个向量，并分配空间（每个向量只留 block_dim 维）
    // Allocate memory for storing the sizes of inverted file lists (IVF) and broadcast the sizes.
    listSizes = std::make_unique<size_t[]>(info.nlist);
    MPI_Bcast(listSizes.get(), info.nlist * sizeof(size_t), MPI_BYTE, 0, MPI_COMM_WORLD);

    // Initialize IVF list structures in parallel using OpenMP.
#pragma omp parallel for
    for (size_t i = 0; i < info.nlist; i++) {  // i：簇的编号
        index->lists[i].reset(listSizes[i], info.block_dim, 0);
    }
    watch.print("lists");

    // Step 4：接收每个簇里向量的编号
    // Broadcast candidate IDs for each list.
    for (size_t i = 0; i < info.nlist; i++) {
        MPI_Bcast(index->lists[i].candidate_id.get(), listSizes[i] * sizeof(size_t), MPI_BYTE, 0, MPI_COMM_WORLD);
    }

    // Step 5：接收每个簇的完整向量，先放在临时空间
    // Allocate buffers for candidate codes in each list.
    auto listCodesBuffer = std::vector<std::unique_ptr<float[]>>(info.nlist);  // 临时空间：放完整维度的向量
    for (size_t i = 0; i < info.nlist; i++) {
        listCodesBuffer[i] = std::make_unique<float[]>(listSizes[i] * info.d);
        MPI_Bcast(listCodesBuffer[i].get(), listSizes[i] * info.d , MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    // Step 6：从完整向量里，只取自己那段维度：从第 (rank-1) × block_dim 维开始，取 block_dim 维
    // listCodes = vector<std::unique_ptr<float[]>>(info.nlist);
    for (size_t i = 0; i < info.nlist; i++) {
        copy_n_partial_vector(listCodesBuffer[i].get(), index->lists[i].candidate_codes.get(), info.d, info.block_dim,
                              (rank - 1) * info.block_dim, listSizes[i]);
    }

    // Step 7：接收簇中心和簇编号
    MPI_Bcast(index->centroid_codes.get(), info.nlist * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(index->centroid_ids.get(), info.nlist , MPI_INT64_T, 0, MPI_COMM_WORLD);

    watch.print("listCodes and listIds");

    // Step 8：接收自己的 block 次序
    blockSearchOrder = std::make_unique<idx_t[]>(info.blockCount);   // search block的顺序，第i个元素是第i个要进行search的blockId
    MPI_Recv(blockSearchOrder.get(), info.blockCount, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // printVector(blockSearchOrder.get(), info.blockCount, BLUE);

    // Step 9：按“最多 presumeNq 个 query”分配空间
    // std::unique_ptr<float[]> querysBuffer = std::make_unique<float[]>(presumeNq * info.d);
    index->originalQuery = std::make_unique<float[]>(presumeNq * info.d);  // 完整的 query
    this->querys = std::make_unique<float[]>(presumeNq * info.block_dim);  // 只有自己那段维度的 query
    listidqueries = std::make_unique<idx_t[]>(presumeNq * info.nprobe);  // 最近的nprobe个聚类中心的id  // 每个 query 要搜的簇
    // index->heapTops = std::make_unique<float[]>(presumeNq);
    heapTops = std::make_unique<float[]>(presumeNq);  // 每个 query 的阈值
    queryCompareSize = std::make_unique<idx_t[]>(presumeNq);  // 每个 query 要比较几个向量
    queryCompareSizePreSum = std::make_unique<idx_t[]>(presumeNq + 1);  // 上面的前缀和
    sendNextWorker = std::make_unique<idx_t[]>(info.blockCount);  // 每个 block 算完发给谁
    recvPrevWorker = std::make_unique<idx_t[]>(info.blockCount);  // 每个 block 从谁那里收
    // distanceHeap = std::make_unique<float[]>(presumeNq * presumeK);
    // idHeap = std::make_unique<idx_t[]>(presumeNq * presumeK);
    distanceHeap = vector<std::unique_ptr<float[]>>(info.blockCount);  // 每个 block 的 top-k 距离
    idHeap = vector<std::unique_ptr<idx_t[]>>(info.blockCount);  // 每个 block 的 top-k 编号
    for (size_t i = 0; i < info.blockCount; i++) {
        distanceHeap[i] = std::make_unique<float[]>(presumeK * presumeNq);
        idHeap[i] = std::make_unique<idx_t[]>(presumeK * presumeNq);
        init_result(METRIC_L2, presumeNq * presumeK, distanceHeap[i].get(), idHeap[i].get());  // 清空成“无穷远”
    }
    // init_result(METRIC_L2, presumeNq * presumeK, distanceHeap.get(), idHeap.get());
    
    blockDistancesSize = 2 * presumeNq / info.blockCount * info.nb;  // 一个 block 的距离空间的上限
    
    // distancesForBlocks = vector<std::unique_ptr<float[]>>(info.blockCount);
    // for (size_t i = 0; i < info.blockCount; i++) {
    //     distancesForBlocks[i] = std::make_unique<float[]>(blockDistancesSize);
    // }
    // blockSize = presumeNq / info.blockCount;
    // presumeBlockDistancesSize = presumeNq / info.blockCount * info.nb * 2;
    // cout << presumeBlockDistancesSize << "blockD" << endl;
    distanceBufferPool = std::make_unique<DistanceBufferPool>(info, this);  // 分配存部分距离的空间
    // watch.print(format("node {} distancesForBlocks", rank));

    // Step 10：清空收发请求
    disRequests.clear();
    sendRequests.clear();
    disRequests.resize(info.blockCount);
    sendRequests.resize(info.blockCount);
    // disRequests = vector<vector<MPI_Request>>(info.blockCount);
    // sendRequests = vector<vector<MPI_Request>>(info.blockCount);
    // for(int i = 0; i < disRequests.size(); i++) {
    //     disRequests[i] = vector<MPI_Request>();
    //     sendRequests[i] = vector<MPI_Request>();
    // }
    // sendRequests = vector<MPI_Request>(info.blockCount);
    sendDistanceRequests = vector<MPI_Request>(info.blockCount);
    sendIdRequests = vector<MPI_Request>(info.blockCount);

    skipRates = vector<double>(info.blockCount, 0);  // 每个 block 的剪枝率

    // Step 11：接收“发给谁、从谁收”两张表
    // Receive the worker IDs for sending and receiving data.
    MPI_Recv(sendNextWorker.get(), info.blockCount, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(recvPrevWorker.get(), info.blockCount, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);


}
// 搜索的主循环：把所有 block 都算完。cut：是否剪枝。
void Worker::search(bool cut) {
    this->cut = cut;

    MPI_Barrier(MPI_COMM_WORLD);  // Corresponds to the barrier at the end of preSearch  // 等 master 分发完数据

    uniWatch = MyStopWatch(false, "uniWatch", MAG);  // 总计时器

    uniWatch.print(format("node {} search() start", rank), false);
    // uniWatch.print(format("node {} cross barrier", rank), false);

    // Step 1：接收 query 数量、k、query 数据
    // nq, querys
    MPI_Bcast(&nq, sizeof(nq), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, sizeof(k), MPI_BYTE, 0, MPI_COMM_WORLD);
    // 检查：预先分配的空间够不够
    if((double)nq * k > presumeK * presumeNq) {
        cerr << "presumeNq * k is too small" << endl;
        exit(1);
    }
    if(nq > presumeNq) {
        cerr << "presumeNq is too small" << endl;
        exit(1);
    }
    uniWatch.print(format("node {} nq k {} ", rank, k), false);
    // MPI_Bcast(querysBuffer.get(), nq * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(index->originalQuery.get(), nq * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} querys", rank), false);
    addQuerys(index->originalQuery.get(), nq);  // 只取自己那段维度
    // addQuerys(querysBuffer.get(), nq);
    uniWatch.print(format("node {} addQuerys", rank), false);

    // Step 2：接收每个 query 要搜的簇
    // Get the nearest nprobe centroids for each query
    // listidqueries = std::make_unique<idx_t[]>(nq * info.nprobe);  // IDs of the nearest nprobe centroids
    MPI_Bcast(listidqueries.get(), nq * info.nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} listidqueries", rank), false);

    // Step 3：接收每个 query 要比较几个向量，以及前缀和
    // queryCompareSize,queryCompareSizePreSum
    MPI_Bcast(queryCompareSize.get(), nq, MPI_INT64_T, 0, MPI_COMM_WORLD);
    // queryCompareSizePreSum = std::make_unique<size_t[]>(nq + 1);
    MPI_Bcast(queryCompareSizePreSum.get(), (nq + 1), MPI_INT64_T, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} queryCompareSize", rank), false);

    // Step 4：接收每个 query 的阈值（master 预热得到的）
    // Maximum heap
    MPI_Bcast(heapTops.get(), nq, MPI_FLOAT, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} heapTops", rank), false);

    // Step 5：准备开始
    // Other initializations
    blockSize = nq / info.blockCount;  // 每个 block 有几个 query
    
    // watch.print(format("Node {} Init", rank));
    uniWatch.print(format("node {} finish Receving", rank), false);


    MyStopWatch totalWatch(true, "total search watch");  // 搜索总时间的计时器
    
    int searchedBlockCount = 0;  // 已经算完几个 block
    vector<bool> isBlockSearched = vector<bool>(info.blockCount);  // 每个 block 是否算完

    // Step 6：自己是第一个 worker 的 block，先占好空间
    // Allocate memory for the blocks that can be computed
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        if(recvPrevWorker[blockId] == 0) {
            // Directly mark as used
            distanceBufferPool->use(blockId);
        }
    }
    // Step 7：其他 block 要等上一个 worker，先挂好接收请求（不等待）
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        if(recvPrevWorker[blockId] != 0) {
            size_t sender = recvPrevWorker[blockId];  // 上一个 worker
            // tag as blockId
            // MPI_Irecv(distancesForBlocks[blockId].get(), getTotalQueryCompareSize(blockId), MPI_FLOAT, sender, blockId, MPI_COMM_WORLD, &disRequests[blockId][0]);
            // MPI_Irecv(distanceBufferPool->getBuffer(blockId), getTotalQueryCompareSize(blockId), MPI_FLOAT, sender, blockId, MPI_COMM_WORLD, &disRequests[blockId]);
            bool suc = distanceBufferPool->IRecv(blockId, getTotalQueryCompareSize(blockId), sender, disRequests[blockId]);  // 是否成功挂上；内存不够时会失败
            if(!suc) {
                break;
            }
            // cout << format("node({}) waiting for block({}) from node({})", rank, blockId, sender) << endl;
        } 
    }

    // Step 8：一直循环，直到所有 block 算完
    // Continue searching while blocks are not finished
    MyStopWatch watch(true);  // 记录等待时间的计时器
    idx_t failCount = 0;  // 连续几次查到“还没收到”
    // 一遍一遍地查：哪个 block 准备好了就先算哪个
    while(searchedBlockCount < info.blockCount)
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        if(isBlockSearched[blockId]) {  // 算过了就跳过
            continue;
        }
        // 8.1 自己是第一个 worker：不用等，直接算
        if(recvPrevWorker[blockId] == 0) {
            // if(rank == 1) {

            // searchBlock(blockId, cut);
            searchBlock(blockId, cut);
            isBlockSearched[blockId] = true;
            searchedBlockCount++;

            watch.reset();

            // vector<size_t> unFinished;
            // vector<size_t> finished;
            // for(int i = 0; i < info.blockCount; i++) {
            //     if(isBlockSearched[i]) {
            //         int flag;
            //         MPI_Test(&sendRequests[i], &flag, MPI_STATUS_IGNORE);
            //         if(flag == false) {
            //             unFinished.push_back(i);
            //         } else {
            //             finished.push_back(i);
            //         }
            //     }
            // }
            // printVector(unFinished, RED, format("node{} unfinished", rank));
            // printVector(finished, GREEN, format("node{} finished", rank));

            // 阻塞式发送：等对方收完再继续
            if(blockSend && !shouldSendHeap(blockId)) {
                for(auto& req : sendRequests[blockId]) {
                    MPI_Wait(&req, MPI_STATUS_IGNORE);  // 等这一段发完
                }
                // MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);
                waitTime += watch.watch.elapsedSeconds();
                watch.print(format("node({}) block {} MPI_Wait", rank, blockId));
            }

            // }

        // 8.2 要等上一个 worker：先查一下收到没有
        } else {
            bool testFail = false;  // 是否还有没收到的部分
            for(auto& req : disRequests[blockId]) {
                int isReceived;  // 这一段是否收到
                MPI_Status stat;  // 收到的消息的信息（没用到）
                MPI_Test(&req, &isReceived, &stat);  // 查一下这一段收到没有
                if(!isReceived) {
                    testFail = true;
                    break;
                }
            }
            // 收到了：开始算
            if(!testFail) {
                // cout << GREEN << format("node({}) received block({}) from node({})",rank, blockId, stat.MPI_SOURCE) << RESET << endl;
                waitTime += watch.watch.elapsedSeconds();
                watch.print(format("node {} waiting , now received block {} fail {}", rank, blockId, failCount));
                uniWatch.print(format("node {} received block {} Test failed count {}", rank, blockId, failCount),
                                   false);

                searchBlock(blockId, cut);

                searchedBlockCount++;
                isBlockSearched[blockId] = true;
                failCount = 0;

                watch.reset();
                if(blockSend && !shouldSendHeap(blockId)) {
                    for(auto& req : sendRequests[blockId]) {
                        MPI_Wait(&req, MPI_STATUS_IGNORE);
                    }
                    // MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);
                    waitTime += watch.watch.elapsedSeconds();
                    watch.print(format("node({}) block {} MPI_Wait", rank, blockId));
                }
            // 还没收到：休息 100 微秒再查
            } else {
                failCount++;
                usleep(100);
            }
        }
    }
    // Step 9：统计时间
    double totalTime = totalWatch.watch.elapsedSeconds();  // 总时间
    double otherTime = totalTime - waitTime - searchTime;  // 其他时间 = 总时间 - 等待 - 计算
    totalWatch.print(format("Search Finished node({}), total skip:{:.1f}%, waitTime {} {:.2f}% searchTime {} {:.2f}% otherTime {} {:.2f}%", 
        rank, (double)totalSkip / totalCompare * 100, waitTime, 100 * waitTime / totalTime, searchTime, 100 * searchTime / totalTime, otherTime, 100 * otherTime / totalTime));

    // Step 10：非阻塞发送时，最后要确认所有数据都发完了
    if(!blockSend) {
        for(size_t blockId = 0; blockId < info.blockCount; blockId++) {
            if(!shouldSendHeap(blockId)) {
                cout << "sendRequests[blockId].size" << sendRequests[blockId].size() << endl;
                for(auto& req : sendRequests[blockId]) {
                    MPI_Wait(&req, MPI_STATUS_IGNORE);
                }
                // MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);
            }
        }
    }
    // MPI_Waitall(sendRequests.size(), sendRequests.data(), MPI_STATUS_IGNORE);
    // MPI_Waitall(sendDistanceRequests.size(), sendDistanceRequests.data(), MPI_STATUS_IGNORE);
    // MPI_Waitall(sendIdRequests.size(), sendIdRequests.data(), MPI_STATUS_IGNORE);
    

}
// 搜索一个 block：算自己那段维度，加到部分距离上，剪枝，再传下去。
//   blockId：block 编号；cut：是否剪枝。
void Worker::searchBlock(size_t blockId, bool cut) {
    uniWatch.print(format("searchBlock started: node({}) block({})", rank, blockId), false);
    MyStopWatch searchWatch(true, "searchBlock");  // 计算时间的计时器


    float* distanceBuffer = distanceBufferPool->getBuffer(blockId);  // 这个 block 的部分距离
    // float* distanceBuffer = distancesForBlocks[blockId].get();

    size_t queryStart = blockId * blockSize;  // 这个 block 的第一个 query
    idx_t totalQueryCompareSize = getTotalQueryCompareSize(blockId);  // 这个 block 一共有几个部分距离
        
    // cout << RED << rank << "node search: blockId:" << blockId << " totalCompareSize:" << totalQueryCompareSize << RESET
    //      << endl;


    if (totalQueryCompareSize > blockDistancesSize) {
        cerr << "Error blockDistancesSize too small" << endl;
        exit(1);
    }

    size_t skip = 0;  // 跳过了几个向量
    // index->search(blockSize, querys.get() + queryStart * info.block_dim, 0, distanceBuffer, NULL, 1, &param);

    

    size_t nt = std::min(static_cast<size_t>(omp_get_max_threads()), blockSize);  // 用几个线程，不超过 query 数
//     // cout << "node " << rank << " nt = " << nt << endl;
// 每个线程处理几个 query
#pragma omp parallel for num_threads(nt) reduction(+:skip)
// #pragma omp parallel for num_threads(nt)
    for (size_t q = queryStart; q < queryStart + blockSize; q++) {  // q：query 的编号
        // cout << "node " << rank << " nt = " << omp_get_num_threads() << endl;
        // 这个 query 的部分距离，从 distanceBuffer 的哪里开始
        size_t queryOffset =
            queryCompareSizePreSum[q] - queryCompareSizePreSum[queryStart];  

        float* simi = distanceHeap[blockId].get() + k * (q - queryStart);  // 这个 query 的 top-k 距离（堆），simi[0] 是里面最大的
        idx_t* idxi = idHeap[blockId].get() + k * (q - queryStart);  // 这个 query 的 top-k 编号

        size_t curDistancePosition = 0;    // 当前是这个 query 的第几个向量
        for (size_t i = 0; i < info.nprobe; i++) {  // i：第几个要搜的簇
            idx_t ivfId = listidqueries[q * info.nprobe + i];  // 簇的编号
            for (size_t v = 0; v < listSizes[ivfId]; v++) {  // v：簇里的第几个向量
                if(cut) {
                    // INFINITY 表示这个向量已经被剪掉，直接跳过
                    // if(distancesForBlocks[blockId][queryOffset + curDistancePosition] == INFINITY) {
                    if(distanceBuffer[queryOffset + curDistancePosition] == INFINITY) {
                        skip++;
                    } else {
                        float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,  // 自己这段维度的距离
                                                                index->lists[ivfId].get_candidate_codes() + v * info.block_dim,
                                                                info.block_dim);
                        // cout << " " << queryOffset + curDistancePosition  << endl;
                        
                        // assert(queryOffset + curDistancePosition < totalQueryCompareSize);
                        distanceBuffer[queryOffset + curDistancePosition] += dis;  // 加到之前的部分距离上
                        // 超过阈值：剪掉
                        if (distanceBuffer[queryOffset + curDistancePosition] > heapTops[q]) {
                            distanceBuffer[queryOffset + curDistancePosition] = INFINITY;
                        } else {
                            // 没超过，而且自己是最后一个 worker：距离已经完整，试着放进 top-k
                            if(shouldSendHeap(blockId)) {
                                if (distanceBuffer[queryOffset + curDistancePosition] < simi[0]) {
                                    heap_replace_top<METRIC_L2>(k, simi, idxi, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v]);
                                }
                            } 
                        }
                    }
                // 不剪枝：每个向量都算
                } else {
                    float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,  // 自己这段维度的距离
                                                            index->lists[ivfId].get_candidate_codes() + v * info.block_dim,
                                                            info.block_dim);
                    // cout << " " << queryOffset + curDistancePosition  << endl;
                    assert(queryOffset + curDistancePosition < totalQueryCompareSize);
                    distanceBuffer[queryOffset + curDistancePosition] += dis;
                    if(shouldSendHeap(blockId)) {
                        if (distanceBuffer[queryOffset + curDistancePosition] < simi[0]) {
                            // cout << format("q {} replace {} {} top {}", q, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v], simi[0]) << endl;
                            heap_replace_top<METRIC_L2>(k, simi, idxi, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v]);
                        }
                    }
                }
                curDistancePosition++;  // 换到下一个向量
                
            }
        }
        // cout << curDistancePosition << " " << queryCompareSize[q] << endl;
        assert(curDistancePosition == queryCompareSize[q]);  // 检查：处理的向量数要对得上
        sort_result(METRIC_L2, k, simi, idxi);  // 把 top-k 从近到远排好
    }

    // 记录剪枝率和时间
    totalSkip += skip;
    skipRates[blockId] = (double)skip / totalQueryCompareSize * 100;
    totalCompare += totalQueryCompareSize;

    searchTime += searchWatch.watch.elapsedSeconds();
    searchWatch.print(format("node({}) search main loop block({}) skip:{:.1f}%", rank, blockId, (double)skip / totalQueryCompareSize * 100));

    uniWatch.print(format("worker({}) -> block({}) -> worker({}) transfer started", rank, blockId, sendNextWorker[blockId]), false);
    MyStopWatch watch(true);  // 传输时间的计时器
    // 自己是最后一个 worker：把 top-k 发给 master
    if(shouldSendHeap(blockId)) {
        // cout << "send Heap" << blockId << endl;
        // printVector(idHeap[blockId].get(), blockSize * k, RED);
        // MPI_Isend(distanceHeap[blockId].get(), blockSize * k, MPI_FLOAT, sendNextWorker[blockId], 0, MPI_COMM_WORLD, &sendDistanceRequests[blockId]);
        // MPI_Isend(idHeap[blockId].get(), blockSize * k, MPI_INT64_T, sendNextWorker[blockId], 1, MPI_COMM_WORLD, &sendIdRequests[blockId]);
        MPI_Send(distanceHeap[blockId].get(), blockSize * k, MPI_FLOAT, sendNextWorker[blockId], blockId, MPI_COMM_WORLD);  // 发送 top-k 距离
        MPI_Send(idHeap[blockId].get(), blockSize * k, MPI_INT64_T, sendNextWorker[blockId], blockId, MPI_COMM_WORLD);  // 发送 top-k 编号


        // init_result(METRIC_L2, blockSize * k, distanceHeap.get(), idHeap.get());
    // 不是最后一个：把部分距离传给下一个 worker
    } else {


    // uniWatch.print(format("ready to perform node({}) -> block({}) -> node({})", rank, blockId, sendNextWorker[blockId]), false);
    // if(totalQueryCompareSize > INT_MAX) {
    //     cout << "> INT_MAX" << endl;
    //     idx_t sizeToSend = totalQueryCompareSize;
    //     while(sizeToSend > INT_MAX) {
    //         MPI_Request request;
    //         MPI_Isend(distanceBuffer + totalQueryCompareSize - sizeToSend, INT_MAX, MPI_FLOAT, sendNextWorker[blockId], blockId, MPI_COMM_WORLD, &request);
    //         sendRequests.push_back(request);
    //         sizeToSend -= INT_MAX;
    //     }
    //     MPI_Isend(distanceBuffer + totalQueryCompareSize - sizeToSend, sizeToSend, MPI_FLOAT, sendNextWorker[blockId], blockId, MPI_COMM_WORLD, &sendRequests[blockId]);
    // } else {
        // MPI_Isend(distanceBuffer, totalQueryCompareSize, MPI_FLOAT, sendNextWorker[blockId], blockId, MPI_COMM_WORLD, &sendRequests[blockId]);
        distanceBufferPool->ISendSplit(distanceBuffer, blockId, totalQueryCompareSize, sendNextWorker[blockId], sendRequests[blockId]);
    // }
    }
    waitTime += watch.watch.elapsedSeconds();
    watch.print(format("worker({}) -> block({}) -> worker({}) transfer time", rank, blockId, sendNextWorker[blockId]));


    // searchWatch.print(format("node({}) search finish block({}) skip:{:.1f}%", rank, blockId, (double)skip / totalQueryCompareSize * 100));

   

    // uniWatch.print(format("finish node({}) search block({}) skip:{:.1f}%", rank, blockId, (double)skip / totalQueryCompareSize * 100), false);

}

// ###################### BaseWorker：只按向量切（--mode base）######################
// 初始化：接收自己的簇，再接收 query。rank：自己的编号。
// 前半段对应 master 的 Index::preSearch 里 DIVIDE_IVF 那一段，后半段对应 Index::search_divide_ivf。
void BaseWorker::init(int rank) {
        MyStopWatch watch(true);  // 计时器

        this->rank = rank;
        // this->index = index;

        // Step 1：接收基本信息
        // 1.InitInfo
        MPI_Recv(&info, sizeof(InitInfo), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // info.print();
        // IVF IDs are provided by startIVFid, arranged in order

        index = std::make_unique<Index>(info.d, info.nlist, info.nprobe);  // 建一个空索引，放自己的簇

        watch.print("index");

        // Step 2：接收自己每个簇有几个向量，并分配空间
        // 2. IVF sizes and vector representation of IVF
        listSizes = std::make_unique<size_t[]>(info.ivfCount);


        listCodes = vector<std::unique_ptr<float[]>>(info.ivfCount); 
        listIds = vector<std::unique_ptr<size_t[]>>(info.ivfCount); 

        watch.print("malloc");

        MPI_Recv(listSizes.get(), info.ivfCount * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        watch.print("listSize");

#pragma omp parallel for
        for (size_t i = 0; i < info.ivfCount; i++) {
            index->lists[i].reset(listSizes[i], info.d, 0);
        }

        for (size_t i = 0; i < info.ivfCount; i++) {
            listCodes[i] = std::make_unique<float[]>(listSizes[i] * info.d);
            listIds[i] = std::make_unique<size_t[]>(listSizes[i]);
        }
        watch.print("lists");

        size_t totalNb = 0;  // 自己一共有几个向量
        for(int i = 0; i < info.ivfCount; i++) {
            totalNb += listSizes[i];
        }


        // Step 3：一个簇一个簇地接收：先收向量，再收编号
        for (size_t i = 0; i < info.ivfCount; i++) {
            MPI_Recv(listCodes[i].get(), listSizes[i] * info.d , MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            copy_n(listCodes[i].get(), listSizes[i] * info.d, index->lists[i].candidate_codes.get());
            MPI_Recv(listIds[i].get(), listSizes[i] * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            copy_n(listIds[i].get(), listSizes[i], index->lists[i].candidate_id.get());
            // MPI_Recv(curCodes, listSizes[i] * info.d , MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // MPI_Recv(curIds, listSizes[i] * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // curCodes += listSizes[i] * info.d;
            // curIds += listSizes[i];
        }
        // for (size_t i = 0; i < info.ivfCount; i++) {
        //     MPI_Recv(index->lists[i].candidate_codes.get(), listSizes[i] * info.d , MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        //     MPI_Recv(index->lists[i].candidate_id.get(), listSizes[i] * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // }
        watch.print("listCodes and listIds");

        // Step 4：接收簇中心和簇编号
        MPI_Bcast(index->centroid_codes.get(), info.nlist * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(index->centroid_ids.get(), info.nlist , MPI_INT64_T, 0, MPI_COMM_WORLD);

        // Step 5：分配 query 和结果的空间
        // int presumeNq = 1000;
        int presumeK = 100;  // 预设 k 最大是 100
        this->querys = std::make_unique<float[]>(presumeNq * info.d);
        listidqueries = std::make_unique<idx_t[]>(presumeNq * info.nprobe);  
        // queryCompareSize = std::make_unique<size_t[]>(presumeNq);
        // queryCompareSizePreSum = std::make_unique<size_t[]>(presumeNq + 1);

        distances = std::make_unique<float[]>(presumeNq * presumeK);
        labels = std::make_unique<idx_t[]>(presumeNq * presumeK);
        init_result(METRIC_L2, presumeNq * presumeK, distances.get(), labels.get());

        // Step 6：等 master 分发完数据
        MPI_Barrier(MPI_COMM_WORLD);  // Corresponding to the barrier in preSearch

        uniWatch = MyStopWatch(true, "uniWatch", MAG);
        uniWatch.print(format("node {} cross barrier", rank), false);

        // Step 7：接收 query 数量、k、query 数据
        // nq, k, querys
        MPI_Bcast(&nq, sizeof(nq), MPI_BYTE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&k, sizeof(k), MPI_BYTE, 0, MPI_COMM_WORLD);
        if(nq * k > presumeK * presumeNq) {
            cerr << "presumeNq is too small" << endl;
            exit(1);
        }
        uniWatch.print(format("node {} nq", rank), false);
        MPI_Bcast(querys.get(), nq * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
        uniWatch.print(format("node {} querys", rank), false);

        // Step 8：接收每个 query 要搜的簇
        // IDs of the nearest nprobe clusters for the queries
        MPI_Bcast(listidqueries.get(), nq * info.nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);
        uniWatch.print(format("node {} listidqueries", rank), false);

        // Step 9：接收每个 query 的阈值
        heapTops = std::make_unique<float[]>(presumeNq);
        MPI_Bcast(heapTops.get(), nq, MPI_FLOAT, 0, MPI_COMM_WORLD);
        uniWatch.print(format("node {} heapTops", rank), false);

        // queryCompareSize,queryCompareSizePreSum
        // queryCompareSize = std::make_unique<size_t[]>(nq);
        // MPI_Bcast(queryCompareSize.get(), nq, MPI_INT64_T, 0, MPI_COMM_WORLD);
        // MPI_Bcast(queryCompareSizePreSum.get(), (nq + 1), MPI_INT64_T, 0, MPI_COMM_WORLD);
        // uniWatch.print(format("node {} queryCompareSize", rank), false);

        // Max heap

        watch.print(format("Node {} Init", rank));
        uniWatch.print(format("node {} finish init", rank), false);

    }

// 搜索：把 query 平均分给多个线程，算完把 top-k 发给 master。cut：是否剪枝。
void BaseWorker::search(bool cut) {
    this->cut = cut;
    MyStopWatch watch(true, "search watch");  // 记录每一段时间
    MyStopWatch totalWatch(true, "total watch");  // 记录总时间
    uniWatch.print(format("node {} index search start", rank), false);

    uniWatch.print(format("node {} start search", rank), false);

        // Step 1：把 query 分给 nt 个线程
        size_t nt = std::min(static_cast<size_t>(omp_get_max_threads()), nq);  // 线程数
        size_t batch_size = nq / nt;  // 每个线程至少几个 query
        size_t extra = nq % nt;  // 除不尽剩下几个，前 extra 个线程各多拿一个
        // cout << nt << endl;
#pragma omp parallel for num_threads(nt)
        for (size_t i = 0; i < nt; i++) {  // i：第几个线程
            size_t start, end;  // 这个线程处理 [start, end) 的 query
            if (i < extra) {
                start = i * (batch_size + 1);
                end = start + batch_size + 1;
            } else {
                start = i * batch_size + extra;
                end = start + batch_size;
            }
            if (start < end) {
                // end - start is the number of query vectors, queries + start * d is the starting position of query vectors, distance + start * k
                // is the starting position of the result


                // cout << format("thread {} {}", omp_get_thread_num(), start) << endl;
                // MyStopWatch w;
                single_thread_search_simple(end - start, querys.get() + start * info.d, k, distances.get() + start * k, labels.get() + start * k, listidqueries.get() + start * info.nprobe, heapTops.get() + start);
                // single_thread_search_fast(end - start, querys.get() + start * info.d, k, distances.get() + start * k, labels.get() + start * k, listidqueries.get() + start * info.nprobe);
                // w.print(format("single thread {}", i));
            }
        }


    searchTime += watch.watch.elapsedSeconds();
    watch.print(format("node {} search", rank));

    uniWatch.print(format("node {} search", rank), false);
    // Step 2：把结果发给 master（只是“自己的簇里”的 top-k，master 再合并）
    MPI_Send(distances.get(), k * nq, MPI_FLOAT, 0, 0, MPI_COMM_WORLD); 
    MPI_Send(labels.get(), k * nq, MPI_INT64_T, 0, 0, MPI_COMM_WORLD);   // 发送 top-k 编号
    uniWatch.print(format("node {} send", rank), false);

    waitTime += watch.watch.elapsedSeconds();
    watch.print(format("node {} send", rank));

    // Step 3：统计时间，以及自己分到了多少搜索任务
    double totalTime = totalWatch.watch.elapsedSeconds();
    totalWatch.print(format("Search Finished node({}), waitTime {} {:.2f}% searchTime {} {:.2f}%",
            rank, waitTime, 100 * waitTime / totalTime, searchTime, 100 * searchTime / totalTime));
            
    int count = 0;  // 要搜的簇里，有几个归自己管
    for(int i = 0; i < nq * info.nprobe; i++) {
        auto ivfId = listidqueries[i];  // 簇的编号
        if((ivfId >= info.startIVFId && ivfId < info.startIVFId + info.ivfCount)) {
            count++;
        }
    }
    cout << format("node {} counted {}%", rank, 100.0 * count / nq / info.nprobe) << endl;
}

// 单线程搜索 n 个 query，只看自己管的簇。
//   queries：query 数据；distances、labels：输出 top-k；listidqueries：要搜的簇；heapTops：阈值
void BaseWorker::single_thread_search_simple(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, idx_t* listidqueries, float* heapTops) {
    float* simi = distances;   // 当前 query 的 top-k 距离
    idx_t* idxi = labels;   // 当前 query 的 top-k 编号
    idx_t* listids = listidqueries;               // 当前 query 要搜的簇
    size_t cutCount = 0, totalCount = 0;  // 剪枝省掉了几小段；一共比较了几个向量
    // MyStopWatch w;
    for (size_t i = 0; i < n; i++) {  // i：第几个 query
        // scaner->set_query(queries + i * info.d);
        // printVector(listids, info.nprobe, GREEN);
        for (size_t j = 0; j < info.nprobe; j++) {  // j：第几个要搜的簇

            idx_t ivfId = listids[j];  // 簇的编号
            // 不归自己管的簇，跳过
            if(!(ivfId >= info.startIVFId && ivfId < info.startIVFId + info.ivfCount)) {
                continue;
            }
            // idx_t index = ivfId - info.startIVFId;
            IVF& list = index->lists[ivfId - info.startIVFId];  // 当前的簇
            // size_t listSize = listSize[index];
            // float* codes = listCodes[index].get();
            // size_t* ids = listIds[index].get();
            size_t listSize = list.get_list_size();  // 簇里有几个向量
            totalCount += listSize;
            float* codes = list.candidate_codes.get();  // 簇里的向量
            size_t* ids = list.candidate_id.get();  // 簇里的向量编号（没用到）

            // MyStopWatch wa;
            // scaner->lite_scan_codes(listSize, codes, ids, simi, idxi);

            // 剪枝：把维度分成 4 段，每算完一段就检查一次
            if(cut) {
                for (size_t v = 0; v < list.get_list_size(); v++) {  // v：簇里的第几个向量
                    const float* candicate = list.get_candidate_codes() + v * index->d;  // 当前向量
                    float dis = 0;  // 目前累加的距离
                    // dis = calculatedEuclideanDistance(queries + i * index->d, candicate, index->d);
                    int numCheck = 4;  // 分成几段
                    size_t checkDim = index->d / numCheck;   // 每段几维
                    const float* query = queries + i * index->d;  // 当前 query
                    for(int check = 0; check < numCheck; check++) {  // check：第几段
                        // 最后一段：把剩下的维度全部算完，不用再检查
                        if(check == numCheck - 1) {
                            dis += calculatedEuclideanDistance(query + checkDim * check, candicate + checkDim * check, index->d - check * checkDim);
                        } else {
                            dis += calculatedEuclideanDistance(query + checkDim * check, candicate + checkDim * check, checkDim);
                            // 超过阈值：不可能进 top-k，后面的段不用算了
                            if(dis > heapTops[i]) {
                                dis = INFINITY;
                                cutCount += numCheck - check - 1;
                                break;
                            }
                        }
                    }
                    // 比 top-k 里最差的好，就换进去
                    if (dis < simi[0]) {
                        heap_replace_top<METRIC_L2>(k, simi, idxi, dis, list.get_candidate_id()[v]);
                    }
                }
            // 不剪枝：直接算完整距离
            } else {
                for (size_t v = 0; v < list.get_list_size(); v++) {
                    const float* candicate = list.get_candidate_codes() + v * index->d;  // 当前向量
                    float dis = 0;  // 完整距离
                    dis = calculatedEuclideanDistance(queries + i * index->d, candicate, index->d);
                    if (dis < simi[0]) {
                        heap_replace_top<METRIC_L2>(k, simi, idxi, dis, list.get_candidate_id()[v]);
                    }
                }
            }

           
        }
        // 换到下一个 query
        simi += k;
        idxi += k;
        listids += info.nprobe;
        
        // w.print(format("q {}", i));
    }
    // cout << RED << format("{}%", double(cutCount) * 25 / totalCount)<< RESET << endl;
}
// ###################### GroupWorker：混合切（--mode group，重点）######################
// ===== Step W1：初始化。接收自己的簇，只留自己那段维度，分配空间 =====
// 对应 master 的 Step M1（Index::preSearch 里 DIVIDE_GROUP 那一段），收发顺序必须一样。
//   rank：自己的编号；blockSend：是否用阻塞式发送
void GroupWorker::init(int rank, bool blockSend) {
    MyStopWatch watch(false);  // 计时器

    this->rank = rank;
    this->blockSend = blockSend;

    // W1.1 接收基本信息：自己在第几个 team、是 team 里的第几个、管哪些簇
    // InitInfo: Receive initial configuration
    MPI_Recv(&info, sizeof(InitInfo), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    info.print();
    if (loadAware) {  // 新: 每个簇属于哪个 team
        listTeam.resize(info.nlist);
        MPI_Recv(listTeam.data(), (int)info.nlist, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    index = std::make_unique<Index>(info.d, info.nlist, info.nprobe);  // 建一个空索引，放自己的簇

    // W1.2 接收每个簇有几个向量（所有簇），再给“自己 team 的簇”分配空间
    // IVF size and vector representation
    listSizes = std::make_unique<size_t[]>(info.nlist);
    MPI_Recv(listSizes.get(), info.nlist * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收簇的大小

#pragma omp parallel for
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 新: 只处理自己 team 的簇
        index->lists[i].reset(listSizes[i], info.block_dim, 0);
    }
    watch.print("lists");
        
    // W1.3 接收自己每个簇里的向量编号
    vector<std::unique_ptr<size_t[]>> stripeIds(info.nlist);  // 新: --dade-stripe：先收到这里，placeStripes 再放好
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 新: 只处理自己 team 的簇
        if (dadeStripe) stripeIds[i] = std::make_unique<size_t[]>(listSizes[i]);  // 新: --dade-stripe 先收进 stripeIds（这行和下一行）
        MPI_Recv(dadeStripe ? stripeIds[i].get() : index->lists[i].candidate_id.get(), listSizes[i] * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收向量编号
    }
    // for (size_t i = info.startIVFId; i < info.startIVFId + info.ivfCount; i++) {
    //     MPI_Recv(index->lists[i].candidate_codes.get(), listSizes[i] * info.block_dim , MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // }

    // W1.4 接收自己每个簇的完整向量，先放临时空间
    auto listCodesBuffer = vector<std::unique_ptr<float[]>>(info.nlist);  // 临时空间：完整维度的向量
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 新: 只处理自己 team 的簇
        listCodesBuffer[i] = std::make_unique<float[]>(listSizes[i] * info.d);
        MPI_Recv(listCodesBuffer[i].get(), listSizes[i] * info.d , MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收完整向量
    }
    // W1.5 从完整向量里，只留自己那段维度。
    // 例：960 维、每个 team 4 个 worker，team 里的第 2 个只留第 241~480 维
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 新: 只处理自己 team 的簇
        if (dadeStripe) break;  // 新: 由下面的 placeStripes 来存
        copy_n_partial_vector(listCodesBuffer[i].get(), index->lists[i].candidate_codes.get(), info.d, info.block_dim,
                              (info.rankInsideTeam - 1) * info.block_dim, listSizes[i]);
    }

    // W1.6 算出次序表（不需要 master 告诉，自己就能算）
    groupSearchOrder = SearchOrder(info.teamCount, info.groupCount, true);  // team 之间：哪个 team 先算哪个 group
    blockSearchOrder = makeBlockOrder(info.teamSize, queryBlocks());  // 新: 支持 --dade-stripe，没有 stripe 时和作者的一样。team 内部：哪个 worker 先算哪个 block
    if (dadeStripe) placeStripes(stripeIds, listCodesBuffer);  // 新: --dade-stripe

    // W1.7 按“最多 presumeNq 个 query”分配空间
    // Allocating memory
    index->originalQuery = std::make_unique<float[]>(presumeNq * info.d);  // 完整的 query
    this->querys = std::make_unique<float[]>(presumeNq * info.block_dim);  // 只有自己那段维度的 query
    listidqueries = std::make_unique<idx_t[]>(presumeNq * info.nprobe);  // IDs of the nearest nprobe cluster centers  // 每个 query 要搜的簇
    heapTops = std::make_unique<float[]>(presumeNq);  // 每个 query 的阈值
    queryCompareSize = std::make_unique<idx_t[]>(presumeNq);  // 每个 query 要比较几个向量
    queryCompareSizePreSum = std::make_unique<idx_t[]>(presumeNq + 1);  // 上面的前缀和

    distanceHeap = vector<std::unique_ptr<float[]>>(info.groupCount);  // 每个 group 的 top-k 距离
    idHeap = vector<std::unique_ptr<idx_t[]>>(info.groupCount);  // 每个 group 的 top-k 编号
    for (size_t i = 0; i < info.groupCount; i++) {
        distanceHeap[i] = std::make_unique<float[]>(presumeK * presumeNq);
        idHeap[i] = std::make_unique<idx_t[]>(presumeK * presumeNq);
        init_result(METRIC_L2, presumeNq * presumeK, distanceHeap[i].get(), idHeap[i].get());  // 清空成“无穷远”
    }
    
    // 估计一个 block 有几个部分距离（多留一倍），按它分配空间
    blockDistancesSize = 2 * presumeNq / info.blockCount / info.groupCount * info.nb * info.nprobe / info.nlist;
    // blockDistancesSize = 2 * presumeNq / info.blockCount / info.groupCount * info.nb / info.teamSize * info.nprobe / info.nlist;
    distancesForBlocks = vector<vector<std::unique_ptr<float[]>>>(info.groupCount);  // 部分距离：[group][block] 各一块，开始时全是 0
    for (size_t i = 0; i < distancesForBlocks.size(); i++) {
        distancesForBlocks[i] = vector<std::unique_ptr<float[]>>(info.blockCount);
        for (size_t j = 0; j < distancesForBlocks[i].size(); j++) {
            distancesForBlocks[i][j] = std::make_unique<float[]>(blockDistancesSize);
        }
    }
    if (presumeNqOverridden) {  // 新: --presume_nq：打印留了多少内存
        cout << format("presume_nq {}: {} distance buffers of {} floats ({:.2f} GB)", presumeNq,
                       info.groupCount * info.blockCount, blockDistancesSize,
                       info.groupCount * info.blockCount * blockDistancesSize * 4.0 / 1e9) << endl;
    }


    // W1.8 准备收发请求，每个 block 一个
    disRequests = vector<vector<MPI_Request>>(info.blockCount);
    for(int i = 0; i < disRequests.size(); i++) {
        disRequests[i] = vector<MPI_Request>(1);
    }
    sendRequests = vector<MPI_Request>(info.blockCount);
    sendDistanceRequests = vector<MPI_Request>(info.blockCount);
    sendIdRequests = vector<MPI_Request>(info.blockCount);

    skipRates = vector<double>(info.blockCount, 0);  // 每个 block 的剪枝率

    // cout << "finish init" << endl;


}

// 新: --dade-stripe：存好这个 worker 的数据（为什么这样存，见 order.h）。
//   ids[i]、codes[i]  第 i 个簇的向量编号和完整向量，按原来的次序
void GroupWorker::placeStripes(const vector<std::unique_ptr<size_t[]>>& ids,
                               const vector<std::unique_ptr<float[]>>& codes) {
    const size_t T = info.teamSize, B = info.block_dim;
    // Step 1：这个 worker 在 stripe c 里排第几，就存第几段维度
    stripeChunk.assign(T, 0);
    for (size_t c = 0; c < T; c++) {
        const auto& chain = blockSearchOrder.searchedWorkerOrder[c * queryBlocks()];
        stripeChunk[c] = std::find(chain.begin(), chain.end(), (idx_t)info.rankInsideTeam) - chain.begin();
    }
    // Step 2：第 v 个向量属于 stripe v % T，同一个 stripe 的存在一起
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 只处理自己 team 的簇
        const size_t L = listSizes[i];
        IVF& list = index->lists[i];
        for (size_t v = 0; v < L; v++) {
            const size_t c = v % T;
            const size_t slot = stripeBegin(L, T, c) + v / T;  // 新的位置
            std::copy_n(codes[i].get() + v * info.d + stripeChunk[c] * B, B, list.candidate_codes.get() + slot * B);
            list.candidate_id[slot] = ids[i][v];
        }
    }
}

// ===== Step W2：接收 query =====
// 对应 master 的 Step M2~M4（Index::search_group_master），收发顺序必须一样。
void GroupWorker::receiveQuery() {

    // W2.1 等所有人都准备好（对应 preSearch 最后的 Barrier）
    MPI_Barrier(MPI_COMM_WORLD); // Corresponds to the barrier at the end of preSearch

    uniWatch = MyStopWatch(false, "uniWatch", MAG);  // 总计时器
    uniWatch.print(format("node {} cross barrier", rank), false);
    // W2.2 接收 query 数量 nq 和 k，并检查预留的空间够不够
    // nq, querys
    MPI_Bcast(&nq, sizeof(nq), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, sizeof(k), MPI_BYTE, 0, MPI_COMM_WORLD);  // 接收 k
    if((double)nq * k > presumeK * presumeNq) {
        cerr << "presumeNq * k is too small" << endl;
        exit(1);
    }
    if(nq > presumeNq) {
        cerr << "presumeNq is too small" << endl;
        exit(1);
    }
    // uniWatch.print(format("node {} nq k {} ", rank, k), false);

    // W2.3 接收完整的 query，只留自己那段维度
    MPI_Bcast(index->originalQuery.get(), nq * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    // 新: stripe 时每个 stripe 用的维度不同，所以直接用完整的 query（originalQuery），不取自己那段
    if (!dadeStripe) addQuerys(index->originalQuery.get(), nq);

    // uniWatch.print(format("node {} querys", rank), false);

    // W2.4 接收每个 query 要搜的簇
    MPI_Bcast(listidqueries.get(), nq * info.nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);

    // uniWatch.print(format("node {} listidqueries", rank), false);

    // W2.5 接收每个 query 在自己 team 里要比较几个向量，以及前缀和
    // queryCompareSize,queryCompareSizePreSum
    MPI_Recv(queryCompareSize.get(), nq, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // queryCompareSizePreSum = std::make_unique<size_t[]>(nq + 1);
    MPI_Recv(queryCompareSizePreSum.get(), (nq + 1), MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 接收前缀和

    // uniWatch.print(format("node {} queryCompareSize", rank), false);
    // printVector(queryCompareSize.get(), nq, BLUE);
    // printVector(queryCompareSizePreSum.get(), nq + 1, GREEN);

    // W2.6 算出每个 group、每个 block 有几个 query。例：1000 个 query、2 个 group、4 个 block → 500 和 125
    groupSize = nq / info.groupCount;        
    blockSize = groupSize / queryBlocks();  // 新: 原来是 info.blockCount

    if (dadeStripe) {  // 新: --dade-stripe 的准备
        const size_t T = info.teamSize;
        // 每个 query 在每个 stripe 各有一个 top-k，先看留的内存够不够
        if (T * groupSize * k > presumeK * presumeNq) {
            cerr << "--dade-stripe: presumeK * presumeNq is too small for one heap per stripe" << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        // 每个 stripe 里，前 q 个 query 一共要比较几个向量
        stripePreSum.assign(T, std::vector<idx_t>(nq + 1, 0));
        for (size_t c = 0; c < T; c++) {
            for (size_t q = 0; q < nq; q++) {
                idx_t s = 0;
                for (size_t i = 0; i < info.nprobe; i++) {
                    size_t ivfId = listidqueries[q * info.nprobe + i];
                    if (owns(ivfId))
                        s += stripeSize(listSizes[ivfId], T, c);
                }
                stripePreSum[c][q + 1] = stripePreSum[c][q] + s;
            }
        }
    }

    // cout << "finish receive query" << endl;
    uniWatch.print(format("node {} finish Receving", rank), false);

}
// ===== Step W3：搜索的主循环，一轮算一个 group =====
//   cut：是否剪枝；minorCut：是否做段内细剪枝
void GroupWorker::search(bool cut, bool minorCut) {

    this->cut = cut;
    this->minorCut = minorCut;

    MyStopWatch totalWatch(true, "Total Watch");  // 总时间的计时器

    // W3.1 接收每个 query 的初始阈值（master 的 Step M5 预热得到的）
    // Initialize max heap
    MPI_Bcast(heapTops.get(), nq, MPI_FLOAT, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} received initial heapTops", rank), false);

    // W3.2 一共 groupCount 轮
    for(int i = 0; i < info.groupCount; i++) {  // i：第几轮（从 0 开始）
        size_t groupId = groupSearchOrder.workerSearchOrder[info.teamId][i];  // 这一轮算哪个 group，直接查次序表
        // 这个 group 之前有没有别的 team 算过
        // If an updated heapTop needs to be received
        size_t sender = groupSearchOrder.recvPrevWorker[info.teamId][groupId];  // 上一个算这个 group 的 team；0 = 自己的 team 是第一个
        // 算过：从 master 接收更新后的阈值和 top-k，在它的基础上继续算。
        // 新阈值通常更小，剪枝就更多。
        if(sender != 0) {
            MyStopWatch waitWatch(true, "Wait time between master and worker");  // 等待时间的计时器
            MPI_Recv(heapTops.get() + groupId * groupSize, groupSize, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 更新后的阈值
            // MPI_Recv(listSizes.get(), info.nlist * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(distanceHeap[groupId].get(), groupSize * k, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 目前的 top-k 距离
            MPI_Recv(idHeap[groupId].get()      , groupSize * k, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);  // 目前的 top-k 编号
            
            waitTime += waitWatch.watch.elapsedSeconds();
            waitWatch.print(format("node {} received group {} Heap", rank, groupId));  // Record time for receiving heap
            uniWatch.print(format("node {} received group {}", rank, groupId), false);
            
        }

        if (stripeCompact)
            searchGroupCompact(groupId);  // 新: --stripe_compact
        else
            searchGroup(groupId);  // W3.3 算这个 group（Step W4）

        reset();  // W3.4 清空接收请求，准备下一轮
    }

    // totalWatch.print(format("node {} finished all group searches", rank));
    // W3.5 统计时间
    double totalTime = totalWatch.watch.elapsedSeconds();  // 总时间
    double otherTime = totalTime - waitTime - searchTime;  // 其他时间 = 总时间 - 等待 - 计算
    totalWatch.print(format("node({}) finished all group searches, waitTime {:.3f}s {:.2f}% searchTime {:.3f}s {:.2f}% otherTime {:.3f}s {:.2f}%", 
        rank, waitTime, 100 * waitTime / totalTime, searchTime, 100 * searchTime / totalTime, otherTime, 100 * otherTime / totalTime));

    // 新: 测量：上面的打印是关着的，所以把数字发给 master（对应 Index::postSearch）
    WorkerStat stat;
    stat.waitTime = waitTime;
    stat.searchTime = searchTime;
    stat.totalTime = totalTime;
    stat.totalSkip = (long long)totalSkip;
    stat.totalCompare = (long long)totalCompare;
    stat.bytesFwd = bytesFwd;
    stat.maxRssKb = maxRssKb();
    stat.teamId = (long long)info.teamId;
    stat.rankInsideTeam = (long long)info.rankInsideTeam;
    stat.blockDim = (long long)info.block_dim;
    for (int p = 0; p < kMaxChainPos; p++) {
        stat.skipByPos[p] = skipByPos[p];
        stat.prunedByPos[p] = prunedByPos[p];
        stat.dimsEvalByPos[p] = dimsEvalByPos[p];
        stat.compareByPos[p] = compareByPos[p];
        stat.bytesByPos[p] = bytesByPos[p];
        stat.heapBytesByPos[p] = heapBytesByPos[p];
    }
    gatherWorkerStats(stat, (int)rank, (int)info.workerCount + 1);
}
// 这个 block 从哪个 worker 收；0 = 自己是第一个，不用收。
// 次序表里存的是“team 里的第几个”，加上前面 team 的 worker 数，才是真正的 worker 编号。
// 例：team 2 里的第 1 个 → 1 + (2-1) × 4 = worker 5
size_t GroupWorker::getSender(idx_t groupId, idx_t blockId) {
    if(blockSearchOrder.getRecvPrevWorker(info.rankInsideTeam, blockId) == 0) {
        return 0;
    }
    return blockSearchOrder.getRecvPrevWorker(info.rankInsideTeam, blockId) + (info.teamId - 1) * info.teamSize;
}
// 这个 block 算完发给哪个 worker；0 = 自己是最后一个，结果发给 master
size_t GroupWorker::getReceiver(idx_t groupId, idx_t blockId) {
    if(blockSearchOrder.getSendNextWorker(info.rankInsideTeam, blockId) == 0) {
        return 0;
    }
    return blockSearchOrder.getSendNextWorker(info.rankInsideTeam, blockId) + (info.teamId - 1) * info.teamSize;
}

// ===== Step W4：搜索一个 group（一轮）。groupId：group 编号 =====
// 每个 block 算一次，所以一轮有 blockCount 步。
void GroupWorker::searchGroup(idx_t groupId) 
{
    // cout << format("node {} groupid {}", rank, groupId) << endl;
    uniWatch.print(format("node {} starting searchGroup {}", rank, groupId), false);
    MyStopWatch groupWatch(true, "Group search watch");  // 计时器
   
    int searchedBlockCount = 0;  // 已经算完几个 block
    vector<bool> isBlockSearched = vector<bool>(info.blockCount);  // 每个 block 是否算完


    // W4.1 需要等上一个 worker 的 block，先挂好接收请求（不等待）
    //TODO FIX DISQUEST
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        size_t sender = getSender(groupId, blockId);  // 上一个 worker；0 = 不用等
        if(sender != 0) {
            if (presumeNqOverridden && getBlockQueryCompareSize(groupId, blockId) > (idx_t)blockDistancesSize) {  // 新: --presume_nq：留的内存不够就报错
                cerr << format("--presume_nq {} too small: group {} block {} needs {} floats, buffer holds {}",
                               presumeNq, groupId, blockId, getBlockQueryCompareSize(groupId, blockId),
                               blockDistancesSize) << endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            MPI_Irecv(distancesForBlocks[groupId][blockId].get(), getBlockQueryCompareSize(groupId, blockId), MPI_FLOAT, sender, getTag(groupId, blockId, info.blockCount), MPI_COMM_WORLD, &disRequests[blockId][0]);  // 开始接收部分距离，不等待
            // MPI_Irecv(distanceBufferPool->getBuffer(blockId), getTotalQueryCompareSize(blockId), MPI_FLOAT, sender, blockId, MPI_COMM_WORLD, &disRequests[blockId]);
            // bool suc = distanceBufferPool->IRecv(blockId, getTotalQueryCompareSize(blockId), sender, disRequests[blockId]);
            // if(!suc) {
            //     break;
            // }
            // cout << format("node({}) waiting for block({}) from node({})", rank, blockId, sender) << endl;
        } 
    }

    // W4.2 一直循环，直到所有 block 算完
    MyStopWatch watch(true);  // 等待时间的计时器
    idx_t failCount = 0;  // 连续几次查到“还没收到”
    // 注意：这里不是按次序表一个一个排队，而是“谁准备好了就先算谁”。
    // 数据到达的先后通常就是次序表排好的先后。就算偶尔不同，也只影响快慢，不影响搜索结果。
    while(searchedBlockCount < info.blockCount)
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        if(isBlockSearched[blockId]) {  // 算过了就跳过
            continue;
        }
        size_t sender = getSender(groupId, blockId);  // 上一个 worker
        // 情况一：自己是这个 block 的第一个 worker，不用等，直接算
        if(sender == 0) {

            searchBlock(blockId, groupId);
            isBlockSearched[blockId] = true;
            searchedBlockCount++;

            watch.reset();
            // 阻塞式发送：等对方收完再继续
            if(blockSend && !shouldSendHeap(blockId)) {
                MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);  // 等对方收完
                waitTime += watch.watch.elapsedSeconds();
                watch.print(format("node({}) block {} MPI_Wait", rank, blockId));
                watch.reset();  // 新: 测量：归零，不然这段等待下次会再算一遍
            }

        // 情况二：要等上一个 worker 传来部分距离，先查一下收到没有
        } else {
            int isReceived;  // 是否收到
            MPI_Status stat;  // 收到的消息的信息（没用到）
            bool testFail = false;  // 是否还没收到
            for(auto& req : disRequests[blockId]) {
                MPI_Test(&req, &isReceived, &stat);  // 查一下收到没有，不等待
                if(!isReceived) {
                    testFail = true;
                    break;
                }
            }
            // 收到了：在它的基础上继续算
            if(!testFail) {
                // cout << GREEN << format("node({}) received block({}) from node({})",rank, blockId, stat.MPI_SOURCE) << RESET << endl;
                waitTime += watch.watch.elapsedSeconds();
                watch.print(format("node {} waiting , now received block {} fail {}", rank, blockId, failCount));
                uniWatch.print(format("node {} received block {} Test failed count {}", rank, blockId, failCount), false);

                searchBlock(blockId, groupId);

                searchedBlockCount++;
                isBlockSearched[blockId] = true;
                failCount = 0;

                watch.reset();
                if(blockSend && !shouldSendHeap(blockId)) {
                    MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);  // 等对方收完
                    waitTime += watch.watch.elapsedSeconds();
                    watch.print(format("node({}) block {} MPI_Wait", rank, blockId));
                    watch.reset();  // 新: 测量：归零，不然这段等待下次会再算一遍
                }
            // 还没收到：休息 100 微秒，再去查别的 block
            } else {
                failCount++;
                usleep(100);
            }
        }
    }
    // double totalTime = groupWatch.watch.elapsedSeconds();
    // double otherTime = totalTime - waitTime - searchTime;
    // groupWatch.print(format("node({}) finished search for Group{}, pruning rate:{:.1f}%, waitTime {:.3f}s {:.2f}% searchTime {:.3f}s {:.2f}% otherTime {:.3f}s {:.2f}%",
    //     rank, groupId, (double)totalSkip / totalCompare * 100, waitTime, 100 * waitTime / totalTime, searchTime, 100
    //     * searchTime / totalTime, otherTime, 100 * otherTime / totalTime));

    // W4.3 非阻塞发送时，离开前要确认这一轮的数据都发完了
    if(!blockSend) {
        for(size_t blockId = 0; blockId < info.blockCount; blockId++) {
            if(!shouldSendHeap(blockId)) {
                MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);  // 等发送完成
            }
        }
    }
    if (!heapRequests.empty()) {  // 新: --dade-stripe：等 top-k 都发完
        MPI_Waitall((int)heapRequests.size(), heapRequests.data(), MPI_STATUSES_IGNORE);
        heapRequests.clear();
    }
}

// 单线程搜索一个 block 的旧版本（目前没被调用，实际用的是下面的 searchBlock）。
//   n：几个 query；queries：query 数据；distanceBuffer：部分距离；simi、idxi：top-k；listidqueries：要搜的簇
void GroupWorker::single_thread_searchBlock(size_t n, size_t blockId, size_t groupId, float* queries, float* distanceBuffer, float* simi, idx_t* idxi, idx_t* listidqueries) {

    size_t curDistancePosition = 0;  // Position within the result of a query vector  // 当前是这个 query 的第几个向量
    size_t skip = 0;  // 跳过了几个向量
    for (size_t q = 0; q < n; q++) {
        for (size_t i = 0; i < info.nprobe; i++) {
            idx_t ivfId = listidqueries[q * info.nprobe + i];  // 簇的编号

            if(owns(ivfId)) {  // 新: 原来按编号的范围判断

                IVF& list = index->lists[ivfId];  // 当前的簇

                for (size_t v = 0; v < listSizes[ivfId]; v++) {

                    const float* codes = list.get_candidate_codes() + v * info.block_dim;  // 当前向量（只有自己那段维度）

                    if(cut) {
                        // if(distancesForBlocks[blockId][queryOffset + curDistancePosition] == INFINITY) {
                        if(distanceBuffer[curDistancePosition] == INFINITY) {  // 已经被剪掉，跳过
                            skip++;
                        } else {
                            float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,  // 自己这段维度的距离
                                                                    codes,
                                                                    info.block_dim);

                            distanceBuffer[curDistancePosition] += dis;  // 加到之前的部分距离上

                            if (distanceBuffer[curDistancePosition] > heapTops[q]) {  // 超过阈值：剪掉
                                distanceBuffer[curDistancePosition] = INFINITY;
                            } else {
                                if(shouldSendHeap(blockId)) {
                                    if (distanceBuffer[curDistancePosition] < simi[0]) {
                                        heap_replace_top<METRIC_L2>(k, simi, idxi, distanceBuffer[curDistancePosition], index->lists[ivfId].get_candidate_id()[v]);
                                    }
                                } 
                            }
                        }
                    } else {
                        float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,  // 自己这段维度的距离
                                                                index->lists[ivfId].get_candidate_codes() + v * info.block_dim,
                                                                info.block_dim);
                        // cout << " " << queryOffset + curDistancePosition  << endl;
                        // assert(queryOffset + curDistancePosition < totalQueryCompareSize);
                        // distanceBuffer[queryOffset + curDistancePosition] += dis;
                        // if(info.blockCount != 1) {
                        //     dis += distanceBuffer[curDistancePosition];
                        // }
                        if(shouldSendHeap(blockId)) {
                            if (dis < simi[0]) {
                                heap_replace_top<METRIC_L2>(k, simi, idxi, dis, index->lists[ivfId].get_candidate_id()[v]);
                            }
                        }
                    }
                    curDistancePosition++;
                    
                }
            }
        }
    }
}
// ===== Step W5：搜索一个 block（一步）。整个 Harmony 的计算都在这里 =====
//   blockId：block 编号；groupId：group 编号
// 对这个 block 里的每个 query、每个要搜的簇、簇里的每个向量：
//   算自己那段维度的距离 → 加到部分距离上 → 超过阈值就剪掉 → 最后把部分距离传下去
void GroupWorker::searchBlock(size_t blockId, size_t groupId) {
    // Print that the search for a block has started
    // uniWatch.print(format("node({}) start searching block({}), group({})", rank, blockId, groupId), false);


    // W5.1 找到这个 block 的数据
    // float* distanceBuffer = distanceBufferPool->getBuffer(blockId);
    float* distanceBuffer = distancesForBlocks[groupId][blockId].get();  // 部分距离。自己是第一个 worker 时全是 0，否则是上一个 worker 传来的

    size_t queryStart = getQueryOffset(groupId, blockId);  // 这个 block 的第一个 query
    idx_t totalQueryCompareSize = getBlockQueryCompareSize(groupId,blockId);  // 这个 block 一共有几个部分距离
        
    // cout << RED << rank << "node search: blockId:" << blockId << " totalCompareSize:" << totalQueryCompareSize << RESET
    //      << endl;


    if (totalQueryCompareSize > blockDistancesSize) {
        
        cerr << format("Error blockDistancesSize too small {} < {}", blockDistancesSize , totalQueryCompareSize) << endl;
        exit(1);
    }

    MyStopWatch searchWatch(false, "searchBlock");  // 计算时间的计时器

    size_t skip = 0;  // 跳过了几个向量
    size_t pruned = 0;  // 新: 测量：在这里被剪掉的数量
    size_t dims = 0;      // 新: 测量：真正算了几维

    const size_t stripe = dadeStripe ? blockId / queryBlocks() : 0;  // 新: --dade-stripe：这个 blockId 是哪个 stripe
    const idx_t* queryCompareSizePreSum = blockPreSum(blockId);      // 新: 没有 stripe 时就是原来的 queryCompareSizePreSum

    size_t nt = std::min(static_cast<size_t>(omp_get_max_threads()), blockSize);  // 线程数（算出来了，但下面没有用到）
    // W5.2 多线程计算，每个线程处理几个 query
#pragma omp parallel for reduction(+:skip,pruned,dims)  // 新: 多了 pruned 和 dims
    for (size_t q = queryStart; q < queryStart + blockSize; q++) {  // q：query 的编号
        // 这个 query 的部分距离，从 distanceBuffer 的哪里开始
        size_t queryOffset =
            queryCompareSizePreSum[q] - queryCompareSizePreSum[queryStart];  // Offset for storing the result of query q

        // 新: stripe 时，取这个 stripe 对应的那段维度；没有 stripe 时：当前 query（只有自己那段维度）
        float* query = dadeStripe ? index->originalQuery.get() + q * info.d + stripeChunk[stripe] * info.block_dim
                                  : querys.get() + q * info.block_dim;
        float* simi = distanceHeap[groupId].get() + k * (q - queryStart + blockId * blockSize);  // 这个 query 的 top-k 距离（堆），simi[0] 是里面最大的
        idx_t* idxi = idHeap[groupId].get()       + k * (q - queryStart + blockId * blockSize);  // 这个 query 的 top-k 编号
        size_t curDistancePosition = 0;  /// Position within the result of a query vector  // 当前是这个 query 的第几个向量

        for (size_t i = 0; i < info.nprobe; i++) {  // i：第几个要搜的簇

            idx_t ivfId = listidqueries[q * info.nprobe + i];  // 簇的编号

            // 只算归自己 team 管的簇，别的簇由别的 team 算
            if(owns(ivfId)) {  // 新: 原来按编号的范围判断

                IVF& list = index->lists[ivfId];  // 当前的簇

                // 新: 算这个簇的第 vBegin 到 vEnd 个向量：原来是全部，stripe 时只算这个 stripe 的
                size_t vBegin = 0, vEnd = listSizes[ivfId];
                if (dadeStripe) {
                    vBegin = stripeBegin(listSizes[ivfId], info.teamSize, stripe);
                    vEnd = vBegin + stripeSize(listSizes[ivfId], info.teamSize, stripe);
                }
                for (size_t v = vBegin; v < vEnd; v++) {  // v：簇里的第几个向量

                    const float* codes = list.get_candidate_codes() + v * info.block_dim;  // 当前向量（只有自己那段维度）

                    if(cut) {
                        // INFINITY 表示前面的 worker 已经剪掉它，直接跳过
                        // if(distancesForBlocks[blockId][queryOffset + curDistancePosition] == INFINITY) {
                        if(distanceBuffer[queryOffset + curDistancePosition] == INFINITY) {
                            skip++;
                        } else {

                            if(adsOn) {
                                // 新: ADSampling 或 DADE：边算边判断，太远就标成 INFINITY，和原来的剪枝一样传下去。
                                // 最后一个 worker 的最后一个判断点是全部维度，所以留下来的都是真实距离
                                float run = distanceBuffer[queryOffset + curDistancePosition];
                                if (ads::scanSlice(run, query, codes, adsTests[blockId], info.block_dim, heapTops[q],
                                                   dims, calculatedEuclideanDistance)) {
                                    distanceBuffer[queryOffset + curDistancePosition] = INFINITY;
                                    pruned++;
                                } else {
                                    distanceBuffer[queryOffset + curDistancePosition] = run;
                                    if(shouldSendHeap(blockId)) {
                                        if (run < simi[0]) {
                                            heap_replace_top<METRIC_L2>(k, simi, idxi, run, index->lists[ivfId].get_candidate_id()[v]);
                                        }
                                    }
                                }

                            } else if(minorCut) {
                                // ---- 做法一：细剪枝（--minorCut），把自己这段维度再分 4 小段，每小段检查一次 ----

                                float dis = distanceBuffer[queryOffset + curDistancePosition];  // 之前的部分距离
                                auto candicate = codes;  // 当前向量
                                auto query = querys.get() + q * info.block_dim;  // 当前 query
                                int numCheck = 4;  // 分成几小段
                                size_t checkDim = info.block_dim / numCheck;   // 每小段几维

                                for(int check = 0; check < numCheck; check++) {  // check：第几小段
                                    // 最后一小段：把剩下的维度全部算完
                                    if(check == numCheck - 1) {
                                        dis += calculatedEuclideanDistance(query + checkDim * check, candicate + checkDim * check, info.block_dim- check * checkDim);
                                        dims += info.block_dim - check * checkDim;  // 新: 测量
                                    } else {
                                        dis += calculatedEuclideanDistance(query + checkDim * check, candicate + checkDim * check, checkDim);
                                        dims += checkDim;  // 新: 测量
                                        // 超过阈值：剪掉，后面的小段不用算了
                                        if(dis > heapTops[q]) {
                                            dis = INFINITY;
                                            // cutCount += numCheck - check - 1;
                                            break;
                                        }
                                    }
                                }

                                distanceBuffer[queryOffset + curDistancePosition] = dis;  // 把结果写回去

                                // 整段算完后再检查一次
                                if (distanceBuffer[queryOffset + curDistancePosition] > heapTops[q]) {
                                    distanceBuffer[queryOffset + curDistancePosition] = INFINITY;
                                    pruned++;  // 新: 测量
                                } else {
                                    // 没超过，而且自己是最后一个 worker：距离已经完整，试着放进 top-k
                                    if(shouldSendHeap(blockId)) {
                                        if (distanceBuffer[queryOffset + curDistancePosition] < simi[0]) {
                                            heap_replace_top<METRIC_L2>(k, simi, idxi, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v]);
                                        }
                                    } 
                                }
                            // ---- 做法二（默认）：算完自己整段维度，检查一次 ----
                            } else {
                                float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,  // 自己这段维度的距离
                                                                        codes,
                                                                        info.block_dim);
                                dims += info.block_dim;  // 新: 测量

                                distanceBuffer[queryOffset + curDistancePosition] += dis;  // 加到之前的部分距离上

                                // 超过阈值：剪掉。写成 INFINITY，后面的 worker 看到就会跳过
                                if (distanceBuffer[queryOffset + curDistancePosition] > heapTops[q]) {
                                    distanceBuffer[queryOffset + curDistancePosition] = INFINITY;
                                    pruned++;  // 新: 测量
                                } else {
                                    // 没超过，而且自己是最后一个 worker：距离已经完整，试着放进 top-k
                                    if(shouldSendHeap(blockId)) {
                                        if (distanceBuffer[queryOffset + curDistancePosition] < simi[0]) {
                                            heap_replace_top<METRIC_L2>(k, simi, idxi, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v]);
                                        }
                                    } 
                                }
                            }
                            
                            // float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,
                            //                                         codes,
                            //                                         info.block_dim);

                            // distanceBuffer[queryOffset + curDistancePosition] += dis;

                            // if (distanceBuffer[queryOffset + curDistancePosition] > heapTops[q]) {
                            //     distanceBuffer[queryOffset + curDistancePosition] = INFINITY;
                            // } else {
                            //     if(shouldSendHeap(blockId)) {
                            //         if (distanceBuffer[queryOffset + curDistancePosition] < simi[0]) {
                            //             //比堆顶
                            //             heap_replace_top<METRIC_L2>(k, simi, idxi, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v]);
                            //         }
                            //     } 
                            // }
                        }
                    // ---- 不剪枝（--disablePruning）：每个向量都算 ----
                    } else {
                        float dis = calculatedEuclideanDistance(query,  // 自己这段维度的距离
                                                                index->lists[ivfId].get_candidate_codes() + v * info.block_dim,
                                                                info.block_dim);
                        dims += info.block_dim;  // 新: 测量
                        // cout << " " << queryOffset + curDistancePosition  << endl;
                        // assert(queryOffset + curDistancePosition < totalQueryCompareSize);
                        // distanceBuffer[queryOffset + curDistancePosition] += dis;
                        distanceBuffer[queryOffset + curDistancePosition] += dis;
                        // 自己是最后一个 worker：距离已经完整，试着放进 top-k
                        if(shouldSendHeap(blockId)) {
                            dis = distanceBuffer[queryOffset + curDistancePosition];
                            if (dis < simi[0]) {
                                // cout << format("q {} replace {} {} top {}", q, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v], simi[0]) << endl;
                                heap_replace_top<METRIC_L2>(k, simi, idxi, dis, index->lists[ivfId].get_candidate_id()[v]);
                            }
                        }
                    }
                    curDistancePosition++;  // 换到下一个向量
                    
                }
            }
        }
        // cout << curDistancePosition << " " << queryCompareSize[q] << endl;
        // assert(curDistancePosition == queryCompareSize[q]);
        // sort_result(METRIC_L2, k, simi, idxi);
    }

    // W5.3 记录计算时间和剪枝率
    searchTime += searchWatch.watch.elapsedSeconds();
    // Print the search time for this block
    searchWatch.print(format("node({}) search main loop block({}) group({}) skip:{:.1f}%", rank, blockId, groupId,
                             (double)skip / totalQueryCompareSize * 100));

    totalSkip += skip;
    skipRates[blockId] = (double)skip / totalQueryCompareSize * 100;
    totalCompare += totalQueryCompareSize;

    // 新: 测量：按这个 worker 在 block 里排第几，分开记
    const int pos = chainBucket(blockId);
    skipByPos[pos] += (long long)skip;
    prunedByPos[pos] += (long long)pruned;
    compareByPos[pos] += (long long)totalQueryCompareSize;
    dimsEvalByPos[pos] += (long long)dims;

    // W5.4 把结果传出去
    // Print that the data transmission for this block is starting
    uniWatch.print(
        format("worker({}) -> block({}) -> worker({}) transmission started", rank, blockId, getReceiver(groupId, blockId)), false);
    
    MyStopWatch watch(true);  // 传输时间的计时器
    int tag = GroupWorker::getTag(groupId, blockId, info.blockCount);  // 标签：让对方知道这是哪个 group、哪个 block
    // 自己是最后一个 worker：把这个 block 的 top-k 发给 master（对应 master 的 Step M6.1）
    if(shouldSendHeap(blockId)) {
        if (dadeStripe) {
            // 新: --dade-stripe：这里不能用 MPI_Send 停下来等 master 收：stripe 的 block 更多，次序更容易乱，
            // master 可能正在等另一个 block，而那个 block 又需要这个 worker 来算，就会互相等，卡死
            heapRequests.resize(heapRequests.size() + 2);
            MPI_Isend(distanceHeap[groupId].get() + blockId * blockSize * k, blockSize * k, MPI_FLOAT, 0, tag, MPI_COMM_WORLD, &heapRequests[heapRequests.size() - 2]);
            MPI_Isend(idHeap[groupId].get() + blockId * blockSize * k, blockSize * k, MPI_INT64_T, 0, tag, MPI_COMM_WORLD, &heapRequests.back());
        } else {  // 作者原来的发法
            MPI_Send(distanceHeap[groupId].get() + blockId * blockSize * k, blockSize * k, MPI_FLOAT  , 0, tag, MPI_COMM_WORLD);  // 发送 top-k 距离
            MPI_Send(idHeap[groupId].get()       + blockId * blockSize * k, blockSize * k, MPI_INT64_T, 0, tag, MPI_COMM_WORLD);  // 发送 top-k 编号
        }
        // init_result(METRIC_L2, blockSize * k, distanceHeap.get(), idHeap.get());
        // 新: 测量：发给 master 的 top-k 有多少字节
        heapBytesByPos[pos] += (long long)blockSize * (long long)k * (long long)(sizeof(float) + sizeof(idx_t));
    // 不是最后一个：把部分距离传给下一个 worker（不等待）
    } else {
        MPI_Isend(distanceBuffer, totalQueryCompareSize, MPI_FLOAT, getReceiver(groupId, blockId), tag, MPI_COMM_WORLD, &sendRequests[blockId]);  // 发送部分距离
        // 新: 测量：每个向量传一个 float，被剪掉的也传
        bytesFwd += (long long)totalQueryCompareSize * (long long)sizeof(float);
        bytesByPos[pos] += (long long)totalQueryCompareSize * (long long)sizeof(float);
    }
    waitTime += watch.watch.elapsedSeconds();
    watch.print(format("worker({}) -> block({}) -> worker({}) transmission time", rank, blockId, getReceiver(groupId, blockId)));

    // Distance buffer should not be released until transmission is complete
    // distanceBufferPool->releaseBuffer(blockId);
}

// ---- 新: --dade-stripe --stripe_compact ----
// 存放、次序、判断点、结果都和 --dade-stripe 一样，只改了两点：
//   1. 只把没被剪掉的向量传给下一个 worker。原来每个向量都传一个 float，被剪掉的也传
//   2. 先算已经收到的 block，没有收到的时候才开始算自己排第 1 的 block，减少等待
//
// 传的消息由 32 位的数字组成：
//   [每个 query 剩几个向量] [这些向量的位置] [这些向量的距离之和]
// 位置 = 在这个 query 的所有向量里是第几个。
// 如果剩下的太多，这样传反而更长，就按原来的方式传（每个向量一个 float）。收到的人看长度就知道是哪一种。

// 新: 算一个 group，代替 searchGroup
void GroupWorker::searchGroupCompact(idx_t groupId) {
    const size_t V = info.blockCount, T = info.teamSize;  // V = stripe 数 × block 数
    compactOut.resize(V);

    // Step 1：算出每个 block 里，每个 query 的向量从第几个位置开始
    compactOffset.assign(V, vector<idx_t>(blockSize + 1, 0));
#pragma omp parallel for
    for (size_t j = 0; j < V; j++) {
        const idx_t* preSum = blockPreSum(j);
        const size_t q0 = getQueryOffset(groupId, j);
        for (size_t i = 0; i <= blockSize; i++) compactOffset[j][i] = preSum[q0 + i] - preSum[q0];
    }

    // Step 2：先准备好接收所有从别的 worker 来的 block
    vector<MPI_Request> recv(V, MPI_REQUEST_NULL), send(V, MPI_REQUEST_NULL), heapSend;
    for (size_t j = 0; j < V; j++) {
        if (compactOffset[j][blockSize] > (idx_t)blockDistancesSize) {
            cerr << format("Error blockDistancesSize too small {} < {}", blockDistancesSize, compactOffset[j][blockSize]) << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (size_t from = getSender(groupId, j); from != 0)
            MPI_Irecv(distancesForBlocks[groupId][j].get(), (int)compactOffset[j][blockSize], MPI_UINT32_T, (int)from,
                      getTag(groupId, j, V), MPI_COMM_WORLD, &recv[j]);
    }

    vector<char> done(V, 0);  // 哪些 block 算完了
    size_t left = V;          // 还剩几个 block
    MyStopWatch watch(true);
    // 算一个 block，然后传出去。in、words = 收到的消息和长度；自己排第 1 时没有消息
    auto run = [&](size_t j, const uint32_t* in, size_t words) {
        waitTime += watch.watch.elapsedSeconds();
        searchBlockCompact(j, groupId, in, words);
        watch.reset();
        if (!shouldSendHeap(j)) {  // 传给下一个 worker
            MPI_Isend(compactOut[j].data(), (int)compactOut[j].size(), MPI_UINT32_T, (int)getReceiver(groupId, j),
                      getTag(groupId, j, V), MPI_COMM_WORLD, &send[j]);
            bytesFwd += (long long)compactOut[j].size() * 4;
            bytesByPos[chainBucket(j)] += (long long)compactOut[j].size() * 4;
        } else {  // 最后一个 worker：把 top-k 发给 master
            // 不停下来等 master 收，原因见 searchBlock 的最后
            heapSend.resize(heapSend.size() + 2);
            MPI_Isend(distanceHeap[groupId].get() + j * blockSize * k, blockSize * k, MPI_FLOAT, 0, getTag(groupId, j, V), MPI_COMM_WORLD, &heapSend[heapSend.size() - 2]);
            MPI_Isend(idHeap[groupId].get() + j * blockSize * k, blockSize * k, MPI_INT64_T, 0, getTag(groupId, j, V), MPI_COMM_WORLD, &heapSend.back());
            heapBytesByPos[chainBucket(j)] += (long long)blockSize * (long long)k * (long long)(sizeof(float) + sizeof(idx_t));
        }
        done[j] = 1;
        left--;
    };

    // Step 3：一直算到所有 block 都完成
    while (left > 0) {
        bool progress = false;
        for (size_t j = 0; j < V; j++) {  // 先算已经收到的
            if (done[j] || getSender(groupId, j) == 0) continue;
            int here = 0, words = 0;
            MPI_Status st;
            MPI_Test(&recv[j], &here, &st);
            if (!here) continue;
            MPI_Get_count(&st, MPI_UINT32_T, &words);
            run(j, reinterpret_cast<const uint32_t*>(distancesForBlocks[groupId][j].get()), (size_t)words);
            progress = true;
        }
        for (size_t j = 0; j < V && !progress; j++) {  // 没有收到的，就算一个自己排第 1 的
            if (done[j] || getSender(groupId, j) != 0) continue;
            run(j, nullptr, 0);
            progress = true;
        }
        if (!progress) usleep(100);
    }

    // Step 4：等所有消息都发完
    MPI_Waitall((int)V, send.data(), MPI_STATUSES_IGNORE);
    MPI_Waitall((int)heapSend.size(), heapSend.data(), MPI_STATUSES_IGNORE);
    waitTime += watch.watch.elapsedSeconds();
}

// 新: 算一个 block，代替 searchBlock。
//   in、inWords  前一个 worker 传来的消息和长度；自己排第 1 时 in 是 nullptr
// 结果：不是最后一个 worker 时，要传的消息在 compactOut[blockId]；是最后一个时，top-k 在 distanceHeap 和 idHeap
void GroupWorker::searchBlockCompact(size_t blockId, size_t groupId, const uint32_t* in, size_t inWords) {
    MyStopWatch searchWatch(false, "searchBlockCompact");
    const size_t q0 = getQueryOffset(groupId, blockId), stripe = blockId / queryBlocks(), T = info.teamSize;
    const vector<idx_t>& off = compactOffset[blockId];
    const size_t total = off[blockSize];                            // 这个 block 一共有几个向量要比较
    const bool tail = shouldSendHeap(blockId);                      // 是不是最后一个 worker
    const bool dense = in != nullptr && inWords == total;           // 收到的是不是原来的方式（每个向量一个 float）
    if (keptPos.size() < total) keptPos.resize(total), keptRun.resize(total);
    keptCount.assign(blockSize, 0);

    // Step 1：拆开收到的消息
    vector<size_t> inOff(blockSize + 1, 0);  // 每个 query 剩下的向量，在消息里从第几个开始
    const uint32_t* inPos = nullptr;         // 剩下的向量的位置
    const float* inRun = nullptr;            // 距离之和
    if (dense) {
        inRun = reinterpret_cast<const float*>(in);
    } else if (in != nullptr) {
        for (size_t i = 0; i < blockSize; i++) inOff[i + 1] = inOff[i] + in[i];
        inPos = in + blockSize;
        inRun = reinterpret_cast<const float*>(inPos + inOff[blockSize]);
    }

    // Step 2：算距离。seen = 算了几个向量，pruned = 在这里剪掉几个，dims = 一共算了几维
    size_t seen = 0, pruned = 0, dims = 0;
#pragma omp parallel for reduction(+ : seen, pruned, dims)
    for (size_t i = 0; i < blockSize; i++) {
        const size_t q = q0 + i;
        const float* query = index->originalQuery.get() + q * info.d + stripeChunk[stripe] * info.block_dim;
        float* simi = distanceHeap[groupId].get() + k * (i + blockId * blockSize);
        idx_t* idxi = idHeap[groupId].get() + k * (i + blockId * blockSize);
        uint32_t* outPos = keptPos.data() + off[i];
        float* outRun = keptRun.data() + off[i];
        size_t out = 0;         // 这个 query 留下了几个向量
        size_t base = 0;        // 当前的簇从第几个位置开始
        size_t at = inOff[i];   // 读到消息里的第几个向量
        for (size_t p = 0; p < info.nprobe; p++) {
            const size_t ivfId = listidqueries[q * info.nprobe + p];
            if (!owns(ivfId)) continue;
            const size_t n = stripeSize(listSizes[ivfId], T, stripe), first = stripeBegin(listSizes[ivfId], T, stripe);
            const float* codes = index->lists[ivfId].get_candidate_codes() + first * info.block_dim;
            // 算这个 stripe 里的第 v 个向量。run = 前面的 worker 算出的距离之和
            auto one = [&](size_t v, float run) {
                seen++;
                if (ads::scanSlice(run, query, codes + v * info.block_dim, adsTests[blockId], info.block_dim, heapTops[q],
                                   dims, calculatedEuclideanDistance)) {
                    pruned++;
                } else if (tail) {
                    if (run < simi[0]) heap_replace_top<METRIC_L2>(k, simi, idxi, run, index->lists[ivfId].get_candidate_id()[first + v]);
                } else {
                    outPos[out] = (uint32_t)(base + v);
                    outRun[out++] = run;
                }
            };
            if (in == nullptr) {  // 自己排第 1：全部都算
                for (size_t v = 0; v < n; v++) one(v, 0.0f);
            } else if (dense) {   // 每个向量都有一个数，INFINITY 表示已经剪掉
                for (size_t v = 0; v < n; v++)
                    if (float run = inRun[off[i] + base + v]; run != INFINITY) one(v, run);
            } else {              // 只有剩下的向量
                for (; at < inOff[i + 1] && inPos[at] < base + n; at++) one(inPos[at] - base, inRun[at]);
            }
            base += n;
        }
        keptCount[i] = (uint32_t)out;
    }

    // Step 3：写好要传给下一个 worker 的消息
    if (!tail) {
        vector<size_t> o(blockSize + 1, 0);
        for (size_t i = 0; i < blockSize; i++) o[i + 1] = o[i] + keptCount[i];
        const size_t S = o[blockSize];  // 一共留下几个向量
        vector<uint32_t>& msg = compactOut[blockId];
        if (blockSize + 2 * S < total) {  // 只传剩下的
            msg.resize(blockSize + 2 * S);
            std::copy_n(keptCount.data(), blockSize, msg.data());
            for (size_t i = 0; i < blockSize; i++) {
                std::copy_n(keptPos.data() + off[i], keptCount[i], msg.data() + blockSize + o[i]);
                std::copy_n(reinterpret_cast<const uint32_t*>(keptRun.data() + off[i]), keptCount[i], msg.data() + blockSize + S + o[i]);
            }
        } else {  // 剩下的太多，按原来的方式传
            msg.resize(total);
            float* d = reinterpret_cast<float*>(msg.data());
#pragma omp parallel for
            for (size_t i = 0; i < blockSize; i++) {
                std::fill(d + off[i], d + off[i + 1], INFINITY);
                for (size_t s = 0; s < keptCount[i]; s++) d[off[i] + keptPos[off[i] + s]] = keptRun[off[i] + s];
            }
        }
    }

    // 测量：和 searchBlock 记的一样
    searchTime += searchWatch.watch.elapsedSeconds();
    const int pos = chainBucket(blockId);
    totalSkip += total - seen;
    totalCompare += total;
    skipRates[blockId] = total ? (double)(total - seen) / total * 100 : 0;
    skipByPos[pos] += (long long)(total - seen);
    prunedByPos[pos] += (long long)pruned;
    compareByPos[pos] += (long long)total;
    dimsEvalByPos[pos] += (long long)dims;
}

}  // namespace harmony
