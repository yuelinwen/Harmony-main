#include "node.h"

#include "Index.h"
namespace harmony {


void Worker::init(int rank, bool blockSend) {
    // Timer object to measure initialization times.
    MyStopWatch watch(false);

    this->rank = rank;
    this->blockSend = blockSend;

    // Initialize configuration info by broadcasting InitInfo structure from the root (rank 0) process.
    MPI_Bcast(&info, sizeof(InitInfo), MPI_BYTE, 0, MPI_COMM_WORLD);
    // info.print();

    // Initialize the index with parameters from InitInfo.
    index = std::make_unique<Index>(info.d, info.nlist, info.nprobe);

    // Allocate memory for storing the sizes of inverted file lists (IVF) and broadcast the sizes.
    listSizes = std::make_unique<size_t[]>(info.nlist);
    MPI_Bcast(listSizes.get(), info.nlist * sizeof(size_t), MPI_BYTE, 0, MPI_COMM_WORLD);

    // Initialize IVF list structures in parallel using OpenMP.
#pragma omp parallel for
    for (size_t i = 0; i < info.nlist; i++) {
        index->lists[i].reset(listSizes[i], info.block_dim, 0);
    }
    watch.print("lists");

    // Broadcast candidate IDs for each list.
    for (size_t i = 0; i < info.nlist; i++) {
        MPI_Bcast(index->lists[i].candidate_id.get(), listSizes[i] * sizeof(size_t), MPI_BYTE, 0, MPI_COMM_WORLD);
    }

    // Allocate buffers for candidate codes in each list.
    auto listCodesBuffer = std::vector<std::unique_ptr<float[]>>(info.nlist);
    for (size_t i = 0; i < info.nlist; i++) {
        listCodesBuffer[i] = std::make_unique<float[]>(listSizes[i] * info.d);
        MPI_Bcast(listCodesBuffer[i].get(), listSizes[i] * info.d , MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    // listCodes = vector<std::unique_ptr<float[]>>(info.nlist);
    for (size_t i = 0; i < info.nlist; i++) {
        copy_n_partial_vector(listCodesBuffer[i].get(), index->lists[i].candidate_codes.get(), info.d, info.block_dim,
                              (rank - 1) * info.block_dim, listSizes[i]);
    }

    MPI_Bcast(index->centroid_codes.get(), info.nlist * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(index->centroid_ids.get(), info.nlist , MPI_INT64_T, 0, MPI_COMM_WORLD);

    watch.print("listCodes and listIds");

    blockSearchOrder = std::make_unique<idx_t[]>(info.blockCount);   // search block的顺序，第i个元素是第i个要进行search的blockId
    MPI_Recv(blockSearchOrder.get(), info.blockCount, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // printVector(blockSearchOrder.get(), info.blockCount, BLUE);

    // std::unique_ptr<float[]> querysBuffer = std::make_unique<float[]>(presumeNq * info.d);
    index->originalQuery = std::make_unique<float[]>(presumeNq * info.d);
    this->querys = std::make_unique<float[]>(presumeNq * info.block_dim);
    listidqueries = std::make_unique<idx_t[]>(presumeNq * info.nprobe);  // 最近的nprobe个聚类中心的id
    // index->heapTops = std::make_unique<float[]>(presumeNq);
    heapTops = std::make_unique<float[]>(presumeNq);
    queryCompareSize = std::make_unique<idx_t[]>(presumeNq);
    queryCompareSizePreSum = std::make_unique<idx_t[]>(presumeNq + 1);
    sendNextWorker = std::make_unique<idx_t[]>(info.blockCount);
    recvPrevWorker = std::make_unique<idx_t[]>(info.blockCount);
    // distanceHeap = std::make_unique<float[]>(presumeNq * presumeK);
    // idHeap = std::make_unique<idx_t[]>(presumeNq * presumeK);
    distanceHeap = vector<std::unique_ptr<float[]>>(info.blockCount);
    idHeap = vector<std::unique_ptr<idx_t[]>>(info.blockCount);
    for (size_t i = 0; i < info.blockCount; i++) {
        distanceHeap[i] = std::make_unique<float[]>(presumeK * presumeNq);
        idHeap[i] = std::make_unique<idx_t[]>(presumeK * presumeNq);
        init_result(METRIC_L2, presumeNq * presumeK, distanceHeap[i].get(), idHeap[i].get());
    }
    // init_result(METRIC_L2, presumeNq * presumeK, distanceHeap.get(), idHeap.get());
    
    blockDistancesSize = 2 * presumeNq / info.blockCount * info.nb;
    
    // distancesForBlocks = vector<std::unique_ptr<float[]>>(info.blockCount);
    // for (size_t i = 0; i < info.blockCount; i++) {
    //     distancesForBlocks[i] = std::make_unique<float[]>(blockDistancesSize);
    // }
    // blockSize = presumeNq / info.blockCount;
    // presumeBlockDistancesSize = presumeNq / info.blockCount * info.nb * 2;
    // cout << presumeBlockDistancesSize << "blockD" << endl;
    distanceBufferPool = std::make_unique<DistanceBufferPool>(info, this);
    // watch.print(format("node {} distancesForBlocks", rank));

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

    skipRates = vector<double>(info.blockCount, 0);

    // Receive the worker IDs for sending and receiving data.
    MPI_Recv(sendNextWorker.get(), info.blockCount, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(recvPrevWorker.get(), info.blockCount, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);


}
void Worker::search(bool cut) {
    this->cut = cut;

    MPI_Barrier(MPI_COMM_WORLD);  // Corresponds to the barrier at the end of preSearch

    uniWatch = MyStopWatch(false, "uniWatch", MAG);

    uniWatch.print(format("node {} search() start", rank), false);
    // uniWatch.print(format("node {} cross barrier", rank), false);

    // nq, querys
    MPI_Bcast(&nq, sizeof(nq), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, sizeof(k), MPI_BYTE, 0, MPI_COMM_WORLD);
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
    addQuerys(index->originalQuery.get(), nq);
    // addQuerys(querysBuffer.get(), nq);
    uniWatch.print(format("node {} addQuerys", rank), false);

    // Get the nearest nprobe centroids for each query
    // listidqueries = std::make_unique<idx_t[]>(nq * info.nprobe);  // IDs of the nearest nprobe centroids
    MPI_Bcast(listidqueries.get(), nq * info.nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} listidqueries", rank), false);

    // queryCompareSize,queryCompareSizePreSum
    MPI_Bcast(queryCompareSize.get(), nq, MPI_INT64_T, 0, MPI_COMM_WORLD);
    // queryCompareSizePreSum = std::make_unique<size_t[]>(nq + 1);
    MPI_Bcast(queryCompareSizePreSum.get(), (nq + 1), MPI_INT64_T, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} queryCompareSize", rank), false);

    // Maximum heap
    MPI_Bcast(heapTops.get(), nq, MPI_FLOAT, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} heapTops", rank), false);

    // Other initializations
    blockSize = nq / info.blockCount;
    
    // watch.print(format("Node {} Init", rank));
    uniWatch.print(format("node {} finish Receving", rank), false);


    MyStopWatch totalWatch(true, "total search watch");
    
    int searchedBlockCount = 0;
    vector<bool> isBlockSearched = vector<bool>(info.blockCount);

    // Allocate memory for the blocks that can be computed
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        if(recvPrevWorker[blockId] == 0) {
            // Directly mark as used
            distanceBufferPool->use(blockId);
        }
    }
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        if(recvPrevWorker[blockId] != 0) {
            size_t sender = recvPrevWorker[blockId];
            // tag as blockId
            // MPI_Irecv(distancesForBlocks[blockId].get(), getTotalQueryCompareSize(blockId), MPI_FLOAT, sender, blockId, MPI_COMM_WORLD, &disRequests[blockId][0]);
            // MPI_Irecv(distanceBufferPool->getBuffer(blockId), getTotalQueryCompareSize(blockId), MPI_FLOAT, sender, blockId, MPI_COMM_WORLD, &disRequests[blockId]);
            bool suc = distanceBufferPool->IRecv(blockId, getTotalQueryCompareSize(blockId), sender, disRequests[blockId]);
            if(!suc) {
                break;
            }
            // cout << format("node({}) waiting for block({}) from node({})", rank, blockId, sender) << endl;
        } 
    }

    // Continue searching while blocks are not finished
    MyStopWatch watch(true);
    idx_t failCount = 0;
    while(searchedBlockCount < info.blockCount)
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        if(isBlockSearched[blockId]) {
            continue;
        }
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

            if(blockSend && !shouldSendHeap(blockId)) {
                for(auto& req : sendRequests[blockId]) {
                    MPI_Wait(&req, MPI_STATUS_IGNORE);
                }
                // MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);
                waitTime += watch.watch.elapsedSeconds();
                watch.print(format("node({}) block {} MPI_Wait", rank, blockId));
            }

            // }

        } else {
            bool testFail = false;
            for(auto& req : disRequests[blockId]) {
                int isReceived;
                MPI_Status stat;
                MPI_Test(&req, &isReceived, &stat);
                if(!isReceived) {
                    testFail = true;
                    break;
                }
            }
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
            } else {
                failCount++;
                usleep(100);
            }
        }
    }
    double totalTime = totalWatch.watch.elapsedSeconds();
    double otherTime = totalTime - waitTime - searchTime;
    totalWatch.print(format("Search Finished node({}), total skip:{:.1f}%, waitTime {} {:.2f}% searchTime {} {:.2f}% otherTime {} {:.2f}%", 
        rank, (double)totalSkip / totalCompare * 100, waitTime, 100 * waitTime / totalTime, searchTime, 100 * searchTime / totalTime, otherTime, 100 * otherTime / totalTime));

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
void Worker::searchBlock(size_t blockId, bool cut) {
    uniWatch.print(format("searchBlock started: node({}) block({})", rank, blockId), false);
    MyStopWatch searchWatch(true, "searchBlock");


    float* distanceBuffer = distanceBufferPool->getBuffer(blockId);
    // float* distanceBuffer = distancesForBlocks[blockId].get();

    size_t queryStart = blockId * blockSize;
    idx_t totalQueryCompareSize = getTotalQueryCompareSize(blockId);
        
    // cout << RED << rank << "node search: blockId:" << blockId << " totalCompareSize:" << totalQueryCompareSize << RESET
    //      << endl;


    if (totalQueryCompareSize > blockDistancesSize) {
        cerr << "Error blockDistancesSize too small" << endl;
        exit(1);
    }

    size_t skip = 0;
    // index->search(blockSize, querys.get() + queryStart * info.block_dim, 0, distanceBuffer, NULL, 1, &param);

    

    size_t nt = std::min(static_cast<size_t>(omp_get_max_threads()), blockSize);
//     // cout << "node " << rank << " nt = " << nt << endl;
#pragma omp parallel for num_threads(nt) reduction(+:skip)
// #pragma omp parallel for num_threads(nt)
    for (size_t q = queryStart; q < queryStart + blockSize; q++) {
        // cout << "node " << rank << " nt = " << omp_get_num_threads() << endl;
        size_t queryOffset =
            queryCompareSizePreSum[q] - queryCompareSizePreSum[queryStart];  

        float* simi = distanceHeap[blockId].get() + k * (q - queryStart);
        idx_t* idxi = idHeap[blockId].get() + k * (q - queryStart);

        size_t curDistancePosition = 0;  
        for (size_t i = 0; i < info.nprobe; i++) {
            idx_t ivfId = listidqueries[q * info.nprobe + i];
            for (size_t v = 0; v < listSizes[ivfId]; v++) {
                if(cut) {
                    // if(distancesForBlocks[blockId][queryOffset + curDistancePosition] == INFINITY) {
                    if(distanceBuffer[queryOffset + curDistancePosition] == INFINITY) {
                        skip++;
                    } else {
                        float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,
                                                                index->lists[ivfId].get_candidate_codes() + v * info.block_dim,
                                                                info.block_dim);
                        // cout << " " << queryOffset + curDistancePosition  << endl;
                        
                        // assert(queryOffset + curDistancePosition < totalQueryCompareSize);
                        distanceBuffer[queryOffset + curDistancePosition] += dis;
                        if (distanceBuffer[queryOffset + curDistancePosition] > heapTops[q]) {
                            distanceBuffer[queryOffset + curDistancePosition] = INFINITY;
                        } else {
                            if(shouldSendHeap(blockId)) {
                                if (distanceBuffer[queryOffset + curDistancePosition] < simi[0]) {
                                    heap_replace_top<METRIC_L2>(k, simi, idxi, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v]);
                                }
                            } 
                        }
                    }
                } else {
                    float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,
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
                curDistancePosition++;
                
            }
        }
        // cout << curDistancePosition << " " << queryCompareSize[q] << endl;
        assert(curDistancePosition == queryCompareSize[q]);
        sort_result(METRIC_L2, k, simi, idxi);
    }

    totalSkip += skip;
    skipRates[blockId] = (double)skip / totalQueryCompareSize * 100;
    totalCompare += totalQueryCompareSize;

    searchTime += searchWatch.watch.elapsedSeconds();
    searchWatch.print(format("node({}) search main loop block({}) skip:{:.1f}%", rank, blockId, (double)skip / totalQueryCompareSize * 100));

    uniWatch.print(format("worker({}) -> block({}) -> worker({}) transfer started", rank, blockId, sendNextWorker[blockId]), false);
    MyStopWatch watch(true);
    if(shouldSendHeap(blockId)) {
        // cout << "send Heap" << blockId << endl;
        // printVector(idHeap[blockId].get(), blockSize * k, RED);
        // MPI_Isend(distanceHeap[blockId].get(), blockSize * k, MPI_FLOAT, sendNextWorker[blockId], 0, MPI_COMM_WORLD, &sendDistanceRequests[blockId]);
        // MPI_Isend(idHeap[blockId].get(), blockSize * k, MPI_INT64_T, sendNextWorker[blockId], 1, MPI_COMM_WORLD, &sendIdRequests[blockId]);
        MPI_Send(distanceHeap[blockId].get(), blockSize * k, MPI_FLOAT, sendNextWorker[blockId], blockId, MPI_COMM_WORLD);
        MPI_Send(idHeap[blockId].get(), blockSize * k, MPI_INT64_T, sendNextWorker[blockId], blockId, MPI_COMM_WORLD);


        // init_result(METRIC_L2, blockSize * k, distanceHeap.get(), idHeap.get());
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

void BaseWorker::init(int rank) {
        MyStopWatch watch(true);

        this->rank = rank;
        // this->index = index;

        // 1.InitInfo
        MPI_Recv(&info, sizeof(InitInfo), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // info.print();
        // IVF IDs are provided by startIVFid, arranged in order

        index = std::make_unique<Index>(info.d, info.nlist, info.nprobe);

        watch.print("index");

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

        size_t totalNb = 0;
        for(int i = 0; i < info.ivfCount; i++) {
            totalNb += listSizes[i];
        }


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

        MPI_Bcast(index->centroid_codes.get(), info.nlist * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(index->centroid_ids.get(), info.nlist , MPI_INT64_T, 0, MPI_COMM_WORLD);

        // int presumeNq = 1000;
        int presumeK = 100;
        this->querys = std::make_unique<float[]>(presumeNq * info.d);
        listidqueries = std::make_unique<idx_t[]>(presumeNq * info.nprobe);  
        // queryCompareSize = std::make_unique<size_t[]>(presumeNq);
        // queryCompareSizePreSum = std::make_unique<size_t[]>(presumeNq + 1);

        distances = std::make_unique<float[]>(presumeNq * presumeK);
        labels = std::make_unique<idx_t[]>(presumeNq * presumeK);
        init_result(METRIC_L2, presumeNq * presumeK, distances.get(), labels.get());

        MPI_Barrier(MPI_COMM_WORLD);  // Corresponding to the barrier in preSearch

        uniWatch = MyStopWatch(true, "uniWatch", MAG);
        uniWatch.print(format("node {} cross barrier", rank), false);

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

        // IDs of the nearest nprobe clusters for the queries
        MPI_Bcast(listidqueries.get(), nq * info.nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);
        uniWatch.print(format("node {} listidqueries", rank), false);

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

void BaseWorker::search(bool cut) {
    this->cut = cut;
    MyStopWatch watch(true, "search watch");
    MyStopWatch totalWatch(true, "total watch");
    uniWatch.print(format("node {} index search start", rank), false);

    uniWatch.print(format("node {} start search", rank), false);

        size_t nt = std::min(static_cast<size_t>(omp_get_max_threads()), nq);
        size_t batch_size = nq / nt;
        size_t extra = nq % nt;
        // cout << nt << endl;
#pragma omp parallel for num_threads(nt)
        for (size_t i = 0; i < nt; i++) {
            size_t start, end;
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
    MPI_Send(distances.get(), k * nq, MPI_FLOAT, 0, 0, MPI_COMM_WORLD); 
    MPI_Send(labels.get(), k * nq, MPI_INT64_T, 0, 0, MPI_COMM_WORLD); 
    uniWatch.print(format("node {} send", rank), false);

    waitTime += watch.watch.elapsedSeconds();
    watch.print(format("node {} send", rank));

    double totalTime = totalWatch.watch.elapsedSeconds();
    totalWatch.print(format("Search Finished node({}), waitTime {} {:.2f}% searchTime {} {:.2f}%",
            rank, waitTime, 100 * waitTime / totalTime, searchTime, 100 * searchTime / totalTime));
            
    int count = 0;
    for(int i = 0; i < nq * info.nprobe; i++) {
        auto ivfId = listidqueries[i];
        if((ivfId >= info.startIVFId && ivfId < info.startIVFId + info.ivfCount)) {
            count++;
        }
    }
    cout << format("node {} counted {}%", rank, 100.0 * count / nq / info.nprobe) << endl;
}

void BaseWorker::single_thread_search_simple(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, idx_t* listidqueries, float* heapTops) {
    float* simi = distances; 
    idx_t* idxi = labels; 
    idx_t* listids = listidqueries;             
    size_t cutCount = 0, totalCount = 0;
    // MyStopWatch w;
    for (size_t i = 0; i < n; i++) {
        // scaner->set_query(queries + i * info.d);
        // printVector(listids, info.nprobe, GREEN);
        for (size_t j = 0; j < info.nprobe; j++) {

            idx_t ivfId = listids[j];
            if(!(ivfId >= info.startIVFId && ivfId < info.startIVFId + info.ivfCount)) {
                continue;
            }
            // idx_t index = ivfId - info.startIVFId;
            IVF& list = index->lists[ivfId - info.startIVFId];
            // size_t listSize = listSize[index];
            // float* codes = listCodes[index].get();
            // size_t* ids = listIds[index].get();
            size_t listSize = list.get_list_size();
            totalCount += listSize;
            float* codes = list.candidate_codes.get();
            size_t* ids = list.candidate_id.get();

            // MyStopWatch wa;
            // scaner->lite_scan_codes(listSize, codes, ids, simi, idxi);

            if(cut) {
                for (size_t v = 0; v < list.get_list_size(); v++) {
                    const float* candicate = list.get_candidate_codes() + v * index->d;
                    float dis = 0;
                    // dis = calculatedEuclideanDistance(queries + i * index->d, candicate, index->d);
                    int numCheck = 4;
                    size_t checkDim = index->d / numCheck; 
                    const float* query = queries + i * index->d;
                    for(int check = 0; check < numCheck; check++) {
                        if(check == numCheck - 1) {
                            dis += calculatedEuclideanDistance(query + checkDim * check, candicate + checkDim * check, index->d - check * checkDim);
                        } else {
                            dis += calculatedEuclideanDistance(query + checkDim * check, candicate + checkDim * check, checkDim);
                            if(dis > heapTops[i]) {
                                dis = INFINITY;
                                cutCount += numCheck - check - 1;
                                break;
                            }
                        }
                    }
                    if (dis < simi[0]) {
                        heap_replace_top<METRIC_L2>(k, simi, idxi, dis, list.get_candidate_id()[v]);
                    }
                }
            } else {
                for (size_t v = 0; v < list.get_list_size(); v++) {
                    const float* candicate = list.get_candidate_codes() + v * index->d;
                    float dis = 0;
                    dis = calculatedEuclideanDistance(queries + i * index->d, candicate, index->d);
                    if (dis < simi[0]) {
                        heap_replace_top<METRIC_L2>(k, simi, idxi, dis, list.get_candidate_id()[v]);
                    }
                }
            }

           
        }
        simi += k;
        idxi += k;
        listids += info.nprobe;
        
        // w.print(format("q {}", i));
    }
    // cout << RED << format("{}%", double(cutCount) * 25 / totalCount)<< RESET << endl;
}
void GroupWorker::init(int rank, bool blockSend) {
    MyStopWatch watch(false);

    this->rank = rank;
    this->blockSend = blockSend;

    // InitInfo: Receive initial configuration
    MPI_Recv(&info, sizeof(InitInfo), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    info.print();
    if (loadAware) {  // 每个簇属于哪个 team
        listTeam.resize(info.nlist);
        MPI_Recv(listTeam.data(), (int)info.nlist, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    index = std::make_unique<Index>(info.d, info.nlist, info.nprobe);

    // IVF size and vector representation
    listSizes = std::make_unique<size_t[]>(info.nlist);
    MPI_Recv(listSizes.get(), info.nlist * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

#pragma omp parallel for
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 只处理自己 team 的簇
        index->lists[i].reset(listSizes[i], info.block_dim, 0);
    }
    watch.print("lists");
        
    vector<std::unique_ptr<size_t[]>> stripeIds(info.nlist);  // --dade-stripe：先收到这里，placeStripes 再放好
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 只处理自己 team 的簇
        if (dadeStripe) stripeIds[i] = std::make_unique<size_t[]>(listSizes[i]);
        MPI_Recv(dadeStripe ? stripeIds[i].get() : index->lists[i].candidate_id.get(), listSizes[i] * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    // for (size_t i = info.startIVFId; i < info.startIVFId + info.ivfCount; i++) {
    //     MPI_Recv(index->lists[i].candidate_codes.get(), listSizes[i] * info.block_dim , MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // }

    auto listCodesBuffer = vector<std::unique_ptr<float[]>>(info.nlist);
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 只处理自己 team 的簇
        listCodesBuffer[i] = std::make_unique<float[]>(listSizes[i] * info.d);
        MPI_Recv(listCodesBuffer[i].get(), listSizes[i] * info.d , MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    for (size_t i = 0; i < info.nlist; i++) {
        if (!owns(i)) continue;  // 只处理自己 team 的簇
        if (dadeStripe) break;  // 由下面的 placeStripes 来存
        copy_n_partial_vector(listCodesBuffer[i].get(), index->lists[i].candidate_codes.get(), info.d, info.block_dim,
                              (info.rankInsideTeam - 1) * info.block_dim, listSizes[i]);
    }

    groupSearchOrder = SearchOrder(info.teamCount, info.groupCount, true);
    blockSearchOrder = makeBlockOrder(info.teamSize, queryBlocks());  // 没有 stripe 时和作者的一样
    if (dadeStripe) placeStripes(stripeIds, listCodesBuffer);

    // Allocating memory
    index->originalQuery = std::make_unique<float[]>(presumeNq * info.d);
    this->querys = std::make_unique<float[]>(presumeNq * info.block_dim);
    listidqueries = std::make_unique<idx_t[]>(presumeNq * info.nprobe);  // IDs of the nearest nprobe cluster centers
    heapTops = std::make_unique<float[]>(presumeNq);
    queryCompareSize = std::make_unique<idx_t[]>(presumeNq);
    queryCompareSizePreSum = std::make_unique<idx_t[]>(presumeNq + 1);

    distanceHeap = vector<std::unique_ptr<float[]>>(info.groupCount);
    idHeap = vector<std::unique_ptr<idx_t[]>>(info.groupCount);
    for (size_t i = 0; i < info.groupCount; i++) {
        distanceHeap[i] = std::make_unique<float[]>(presumeK * presumeNq);
        idHeap[i] = std::make_unique<idx_t[]>(presumeK * presumeNq);
        init_result(METRIC_L2, presumeNq * presumeK, distanceHeap[i].get(), idHeap[i].get());
    }
    
    blockDistancesSize = 2 * presumeNq / info.blockCount / info.groupCount * info.nb * info.nprobe / info.nlist;
    // blockDistancesSize = 2 * presumeNq / info.blockCount / info.groupCount * info.nb / info.teamSize * info.nprobe / info.nlist;
    distancesForBlocks = vector<vector<std::unique_ptr<float[]>>>(info.groupCount);
    for (size_t i = 0; i < distancesForBlocks.size(); i++) {
        distancesForBlocks[i] = vector<std::unique_ptr<float[]>>(info.blockCount);
        for (size_t j = 0; j < distancesForBlocks[i].size(); j++) {
            distancesForBlocks[i][j] = std::make_unique<float[]>(blockDistancesSize);
        }
    }
    if (presumeNqOverridden) {
        cout << format("presume_nq {}: {} distance buffers of {} floats ({:.2f} GB)", presumeNq,
                       info.groupCount * info.blockCount, blockDistancesSize,
                       info.groupCount * info.blockCount * blockDistancesSize * 4.0 / 1e9) << endl;
    }


    disRequests = vector<vector<MPI_Request>>(info.blockCount);
    for(int i = 0; i < disRequests.size(); i++) {
        disRequests[i] = vector<MPI_Request>(1);
    }
    sendRequests = vector<MPI_Request>(info.blockCount);
    sendDistanceRequests = vector<MPI_Request>(info.blockCount);
    sendIdRequests = vector<MPI_Request>(info.blockCount);

    skipRates = vector<double>(info.blockCount, 0);

    // cout << "finish init" << endl;


}

// --dade-stripe：存好这个 worker 的数据（为什么这样存，见 order.h）。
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

void GroupWorker::receiveQuery() {

    MPI_Barrier(MPI_COMM_WORLD); // Corresponds to the barrier at the end of preSearch

    uniWatch = MyStopWatch(false, "uniWatch", MAG);
    uniWatch.print(format("node {} cross barrier", rank), false);
    // nq, querys
    MPI_Bcast(&nq, sizeof(nq), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, sizeof(k), MPI_BYTE, 0, MPI_COMM_WORLD);
    if((double)nq * k > presumeK * presumeNq) {
        cerr << "presumeNq * k is too small" << endl;
        exit(1);
    }
    if(nq > presumeNq) {
        cerr << "presumeNq is too small" << endl;
        exit(1);
    }
    // uniWatch.print(format("node {} nq k {} ", rank, k), false);

    MPI_Bcast(index->originalQuery.get(), nq * info.d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    // stripe 时每个 stripe 用的维度不同，所以直接用完整的 query（originalQuery），不取自己那段
    if (!dadeStripe) addQuerys(index->originalQuery.get(), nq);

    // uniWatch.print(format("node {} querys", rank), false);

    MPI_Bcast(listidqueries.get(), nq * info.nprobe, MPI_INT64_T, 0, MPI_COMM_WORLD);

    // uniWatch.print(format("node {} listidqueries", rank), false);

    // queryCompareSize,queryCompareSizePreSum
    MPI_Recv(queryCompareSize.get(), nq, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // queryCompareSizePreSum = std::make_unique<size_t[]>(nq + 1);
    MPI_Recv(queryCompareSizePreSum.get(), (nq + 1), MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // uniWatch.print(format("node {} queryCompareSize", rank), false);
    // printVector(queryCompareSize.get(), nq, BLUE);
    // printVector(queryCompareSizePreSum.get(), nq + 1, GREEN);

    groupSize = nq / info.groupCount;        
    blockSize = groupSize / queryBlocks();

    if (dadeStripe) {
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
void GroupWorker::search(bool cut, bool minorCut) {

    this->cut = cut;
    this->minorCut = minorCut;

    MyStopWatch totalWatch(true, "Total Watch");

    // Initialize max heap
    MPI_Bcast(heapTops.get(), nq, MPI_FLOAT, 0, MPI_COMM_WORLD);
    uniWatch.print(format("node {} received initial heapTops", rank), false);

    for(int i = 0; i < info.groupCount; i++) {
        size_t groupId = groupSearchOrder.workerSearchOrder[info.teamId][i];
        // If an updated heapTop needs to be received
        size_t sender = groupSearchOrder.recvPrevWorker[info.teamId][groupId];
        if(sender != 0) {
            MyStopWatch waitWatch(true, "Wait time between master and worker");
            MPI_Recv(heapTops.get() + groupId * groupSize, groupSize, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // MPI_Recv(listSizes.get(), info.nlist * sizeof(size_t), MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(distanceHeap[groupId].get(), groupSize * k, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(idHeap[groupId].get()      , groupSize * k, MPI_INT64_T, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            
            waitTime += waitWatch.watch.elapsedSeconds();
            waitWatch.print(format("node {} received group {} Heap", rank, groupId));  // Record time for receiving heap
            uniWatch.print(format("node {} received group {}", rank, groupId), false);
            
        }

        if (stripeCompact)
            searchGroupCompact(groupId);  // --stripe_compact
        else
            searchGroup(groupId);

        reset();
    }

    // totalWatch.print(format("node {} finished all group searches", rank));
    double totalTime = totalWatch.watch.elapsedSeconds();
    double otherTime = totalTime - waitTime - searchTime;
    totalWatch.print(format("node({}) finished all group searches, waitTime {:.3f}s {:.2f}% searchTime {:.3f}s {:.2f}% otherTime {:.3f}s {:.2f}%", 
        rank, waitTime, 100 * waitTime / totalTime, searchTime, 100 * searchTime / totalTime, otherTime, 100 * otherTime / totalTime));

    // 测量：上面的打印是关着的，所以把数字发给 master（对应 Index::postSearch）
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
size_t GroupWorker::getSender(idx_t groupId, idx_t blockId) {
    if(blockSearchOrder.getRecvPrevWorker(info.rankInsideTeam, blockId) == 0) {
        return 0;
    }
    return blockSearchOrder.getRecvPrevWorker(info.rankInsideTeam, blockId) + (info.teamId - 1) * info.teamSize;
}
size_t GroupWorker::getReceiver(idx_t groupId, idx_t blockId) {
    if(blockSearchOrder.getSendNextWorker(info.rankInsideTeam, blockId) == 0) {
        return 0;
    }
    return blockSearchOrder.getSendNextWorker(info.rankInsideTeam, blockId) + (info.teamId - 1) * info.teamSize;
}

void GroupWorker::searchGroup(idx_t groupId) 
{
    // cout << format("node {} groupid {}", rank, groupId) << endl;
    uniWatch.print(format("node {} starting searchGroup {}", rank, groupId), false);
    MyStopWatch groupWatch(true, "Group search watch");
   
    int searchedBlockCount = 0;
    vector<bool> isBlockSearched = vector<bool>(info.blockCount);


    //TODO FIX DISQUEST
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        size_t sender = getSender(groupId, blockId);
        if(sender != 0) {
            if (presumeNqOverridden && getBlockQueryCompareSize(groupId, blockId) > (idx_t)blockDistancesSize) {
                cerr << format("--presume_nq {} too small: group {} block {} needs {} floats, buffer holds {}",
                               presumeNq, groupId, blockId, getBlockQueryCompareSize(groupId, blockId),
                               blockDistancesSize) << endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            MPI_Irecv(distancesForBlocks[groupId][blockId].get(), getBlockQueryCompareSize(groupId, blockId), MPI_FLOAT, sender, getTag(groupId, blockId, info.blockCount), MPI_COMM_WORLD, &disRequests[blockId][0]);
            // MPI_Irecv(distanceBufferPool->getBuffer(blockId), getTotalQueryCompareSize(blockId), MPI_FLOAT, sender, blockId, MPI_COMM_WORLD, &disRequests[blockId]);
            // bool suc = distanceBufferPool->IRecv(blockId, getTotalQueryCompareSize(blockId), sender, disRequests[blockId]);
            // if(!suc) {
            //     break;
            // }
            // cout << format("node({}) waiting for block({}) from node({})", rank, blockId, sender) << endl;
        } 
    }

    MyStopWatch watch(true);
    idx_t failCount = 0;
    while(searchedBlockCount < info.blockCount)
    for (size_t blockId = 0; blockId < info.blockCount; blockId++) {
        if(isBlockSearched[blockId]) {
            continue;
        }
        size_t sender = getSender(groupId, blockId);
        if(sender == 0) {

            searchBlock(blockId, groupId);
            isBlockSearched[blockId] = true;
            searchedBlockCount++;

            watch.reset();
            if(blockSend && !shouldSendHeap(blockId)) {
                MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);
                waitTime += watch.watch.elapsedSeconds();
                watch.print(format("node({}) block {} MPI_Wait", rank, blockId));
                watch.reset();  // 测量：归零，不然这段等待下次会再算一遍
            }

        } else {
            int isReceived;
            MPI_Status stat;
            bool testFail = false;
            for(auto& req : disRequests[blockId]) {
                MPI_Test(&req, &isReceived, &stat);
                if(!isReceived) {
                    testFail = true;
                    break;
                }
            }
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
                    MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);
                    waitTime += watch.watch.elapsedSeconds();
                    watch.print(format("node({}) block {} MPI_Wait", rank, blockId));
                    watch.reset();  // 测量：归零，不然这段等待下次会再算一遍
                }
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

    if(!blockSend) {
        for(size_t blockId = 0; blockId < info.blockCount; blockId++) {
            if(!shouldSendHeap(blockId)) {
                MPI_Wait(&sendRequests[blockId], MPI_STATUS_IGNORE);
            }
        }
    }
    if (!heapRequests.empty()) {  // --dade-stripe：等 top-k 都发完
        MPI_Waitall((int)heapRequests.size(), heapRequests.data(), MPI_STATUSES_IGNORE);
        heapRequests.clear();
    }
}

void GroupWorker::single_thread_searchBlock(size_t n, size_t blockId, size_t groupId, float* queries, float* distanceBuffer, float* simi, idx_t* idxi, idx_t* listidqueries) {

    size_t curDistancePosition = 0;  // Position within the result of a query vector
    size_t skip = 0;
    for (size_t q = 0; q < n; q++) {
        for (size_t i = 0; i < info.nprobe; i++) {
            idx_t ivfId = listidqueries[q * info.nprobe + i];

            if(owns(ivfId)) {

                IVF& list = index->lists[ivfId];

                for (size_t v = 0; v < listSizes[ivfId]; v++) {

                    const float* codes = list.get_candidate_codes() + v * info.block_dim;

                    if(cut) {
                        // if(distancesForBlocks[blockId][queryOffset + curDistancePosition] == INFINITY) {
                        if(distanceBuffer[curDistancePosition] == INFINITY) {
                            skip++;
                        } else {
                            float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,
                                                                    codes,
                                                                    info.block_dim);

                            distanceBuffer[curDistancePosition] += dis;

                            if (distanceBuffer[curDistancePosition] > heapTops[q]) {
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
                        float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,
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
void GroupWorker::searchBlock(size_t blockId, size_t groupId) {
    // Print that the search for a block has started
    // uniWatch.print(format("node({}) start searching block({}), group({})", rank, blockId, groupId), false);


    // float* distanceBuffer = distanceBufferPool->getBuffer(blockId);
    float* distanceBuffer = distancesForBlocks[groupId][blockId].get();

    size_t queryStart = getQueryOffset(groupId, blockId);
    idx_t totalQueryCompareSize = getBlockQueryCompareSize(groupId,blockId);
        
    // cout << RED << rank << "node search: blockId:" << blockId << " totalCompareSize:" << totalQueryCompareSize << RESET
    //      << endl;


    if (totalQueryCompareSize > blockDistancesSize) {
        
        cerr << format("Error blockDistancesSize too small {} < {}", blockDistancesSize , totalQueryCompareSize) << endl;
        exit(1);
    }

    MyStopWatch searchWatch(false, "searchBlock");

    size_t skip = 0;
    size_t pruned = 0;  // 测量：在这里被剪掉的数量
    size_t dims = 0;      // 测量：真正算了几维

    const size_t stripe = dadeStripe ? blockId / queryBlocks() : 0;  // --dade-stripe：这个 blockId 是哪个 stripe
    const idx_t* queryCompareSizePreSum = blockPreSum(blockId);      // 没有 stripe 时就是原来的 queryCompareSizePreSum

    size_t nt = std::min(static_cast<size_t>(omp_get_max_threads()), blockSize);
#pragma omp parallel for reduction(+:skip,pruned,dims)
    for (size_t q = queryStart; q < queryStart + blockSize; q++) {
        size_t queryOffset =
            queryCompareSizePreSum[q] - queryCompareSizePreSum[queryStart];  // Offset for storing the result of query q

        // stripe 时，取这个 stripe 对应的那段维度
        float* query = dadeStripe ? index->originalQuery.get() + q * info.d + stripeChunk[stripe] * info.block_dim
                                  : querys.get() + q * info.block_dim;
        float* simi = distanceHeap[groupId].get() + k * (q - queryStart + blockId * blockSize);
        idx_t* idxi = idHeap[groupId].get()       + k * (q - queryStart + blockId * blockSize);
        size_t curDistancePosition = 0;  /// Position within the result of a query vector

        for (size_t i = 0; i < info.nprobe; i++) {

            idx_t ivfId = listidqueries[q * info.nprobe + i];

            if(owns(ivfId)) {

                IVF& list = index->lists[ivfId];

                // 算这个簇的第 vBegin 到 vEnd 个向量：原来是全部，stripe 时只算这个 stripe 的
                size_t vBegin = 0, vEnd = listSizes[ivfId];
                if (dadeStripe) {
                    vBegin = stripeBegin(listSizes[ivfId], info.teamSize, stripe);
                    vEnd = vBegin + stripeSize(listSizes[ivfId], info.teamSize, stripe);
                }
                for (size_t v = vBegin; v < vEnd; v++) {

                    const float* codes = list.get_candidate_codes() + v * info.block_dim;

                    if(cut) {
                        // if(distancesForBlocks[blockId][queryOffset + curDistancePosition] == INFINITY) {
                        if(distanceBuffer[queryOffset + curDistancePosition] == INFINITY) {
                            skip++;
                        } else {

                            if(adsOn) {
                                // ADSampling 或 DADE：边算边判断，太远就标成 INFINITY，和原来的剪枝一样传下去。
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

                                float dis = distanceBuffer[queryOffset + curDistancePosition];
                                auto candicate = codes;
                                auto query = querys.get() + q * info.block_dim;
                                int numCheck = 4;
                                size_t checkDim = info.block_dim / numCheck; 

                                for(int check = 0; check < numCheck; check++) {
                                    if(check == numCheck - 1) {
                                        dis += calculatedEuclideanDistance(query + checkDim * check, candicate + checkDim * check, info.block_dim- check * checkDim);
                                        dims += info.block_dim - check * checkDim;
                                    } else {
                                        dis += calculatedEuclideanDistance(query + checkDim * check, candicate + checkDim * check, checkDim);
                                        dims += checkDim;
                                        if(dis > heapTops[q]) {
                                            dis = INFINITY;
                                            // cutCount += numCheck - check - 1;
                                            break;
                                        }
                                    }
                                }

                                distanceBuffer[queryOffset + curDistancePosition] = dis;

                                if (distanceBuffer[queryOffset + curDistancePosition] > heapTops[q]) {
                                    distanceBuffer[queryOffset + curDistancePosition] = INFINITY;
                                    pruned++;
                                } else {
                                    if(shouldSendHeap(blockId)) {
                                        if (distanceBuffer[queryOffset + curDistancePosition] < simi[0]) {
                                            heap_replace_top<METRIC_L2>(k, simi, idxi, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v]);
                                        }
                                    } 
                                }
                            } else {
                                float dis = calculatedEuclideanDistance(querys.get() + q * info.block_dim,
                                                                        codes,
                                                                        info.block_dim);
                                dims += info.block_dim;

                                distanceBuffer[queryOffset + curDistancePosition] += dis;

                                if (distanceBuffer[queryOffset + curDistancePosition] > heapTops[q]) {
                                    distanceBuffer[queryOffset + curDistancePosition] = INFINITY;
                                    pruned++;
                                } else {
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
                    } else {
                        float dis = calculatedEuclideanDistance(query,
                                                                index->lists[ivfId].get_candidate_codes() + v * info.block_dim,
                                                                info.block_dim);
                        dims += info.block_dim;
                        // cout << " " << queryOffset + curDistancePosition  << endl;
                        // assert(queryOffset + curDistancePosition < totalQueryCompareSize);
                        // distanceBuffer[queryOffset + curDistancePosition] += dis;
                        distanceBuffer[queryOffset + curDistancePosition] += dis;
                        if(shouldSendHeap(blockId)) {
                            dis = distanceBuffer[queryOffset + curDistancePosition];
                            if (dis < simi[0]) {
                                // cout << format("q {} replace {} {} top {}", q, distanceBuffer[queryOffset + curDistancePosition], index->lists[ivfId].get_candidate_id()[v], simi[0]) << endl;
                                heap_replace_top<METRIC_L2>(k, simi, idxi, dis, index->lists[ivfId].get_candidate_id()[v]);
                            }
                        }
                    }
                    curDistancePosition++;
                    
                }
            }
        }
        // cout << curDistancePosition << " " << queryCompareSize[q] << endl;
        // assert(curDistancePosition == queryCompareSize[q]);
        // sort_result(METRIC_L2, k, simi, idxi);
    }

    searchTime += searchWatch.watch.elapsedSeconds();
    // Print the search time for this block
    searchWatch.print(format("node({}) search main loop block({}) group({}) skip:{:.1f}%", rank, blockId, groupId,
                             (double)skip / totalQueryCompareSize * 100));

    totalSkip += skip;
    skipRates[blockId] = (double)skip / totalQueryCompareSize * 100;
    totalCompare += totalQueryCompareSize;

    // 测量：按这个 worker 在 block 里排第几，分开记
    const int pos = chainBucket(blockId);
    skipByPos[pos] += (long long)skip;
    prunedByPos[pos] += (long long)pruned;
    compareByPos[pos] += (long long)totalQueryCompareSize;
    dimsEvalByPos[pos] += (long long)dims;

    // Print that the data transmission for this block is starting
    uniWatch.print(
        format("worker({}) -> block({}) -> worker({}) transmission started", rank, blockId, getReceiver(groupId, blockId)), false);
    
    MyStopWatch watch(true);
    int tag = GroupWorker::getTag(groupId, blockId, info.blockCount);
    if(shouldSendHeap(blockId)) {
        if (dadeStripe) {
            // 这里不能用 MPI_Send 停下来等 master 收：stripe 的 block 更多，次序更容易乱，
            // master 可能正在等另一个 block，而那个 block 又需要这个 worker 来算，就会互相等，卡死
            heapRequests.resize(heapRequests.size() + 2);
            MPI_Isend(distanceHeap[groupId].get() + blockId * blockSize * k, blockSize * k, MPI_FLOAT, 0, tag, MPI_COMM_WORLD, &heapRequests[heapRequests.size() - 2]);
            MPI_Isend(idHeap[groupId].get() + blockId * blockSize * k, blockSize * k, MPI_INT64_T, 0, tag, MPI_COMM_WORLD, &heapRequests.back());
        } else {
            MPI_Send(distanceHeap[groupId].get() + blockId * blockSize * k, blockSize * k, MPI_FLOAT  , 0, tag, MPI_COMM_WORLD);
            MPI_Send(idHeap[groupId].get()       + blockId * blockSize * k, blockSize * k, MPI_INT64_T, 0, tag, MPI_COMM_WORLD);
        }
        // init_result(METRIC_L2, blockSize * k, distanceHeap.get(), idHeap.get());
        // 测量：发给 master 的 top-k 有多少字节
        heapBytesByPos[pos] += (long long)blockSize * (long long)k * (long long)(sizeof(float) + sizeof(idx_t));
    } else {
        MPI_Isend(distanceBuffer, totalQueryCompareSize, MPI_FLOAT, getReceiver(groupId, blockId), tag, MPI_COMM_WORLD, &sendRequests[blockId]);
        // 测量：每个向量传一个 float，被剪掉的也传
        bytesFwd += (long long)totalQueryCompareSize * (long long)sizeof(float);
        bytesByPos[pos] += (long long)totalQueryCompareSize * (long long)sizeof(float);
    }
    waitTime += watch.watch.elapsedSeconds();
    watch.print(format("worker({}) -> block({}) -> worker({}) transmission time", rank, blockId, getReceiver(groupId, blockId)));

    // Distance buffer should not be released until transmission is complete
    // distanceBufferPool->releaseBuffer(blockId);
}

// ---- --dade-stripe --stripe_compact ----
// 存放、次序、判断点、结果都和 --dade-stripe 一样，只改了两点：
//   1. 只把没被剪掉的向量传给下一个 worker。原来每个向量都传一个 float，被剪掉的也传
//   2. 先算已经收到的 block，没有收到的时候才开始算自己排第 1 的 block，减少等待
//
// 传的消息由 32 位的数字组成：
//   [每个 query 剩几个向量] [这些向量的位置] [这些向量的距离之和]
// 位置 = 在这个 query 的所有向量里是第几个。
// 如果剩下的太多，这样传反而更长，就按原来的方式传（每个向量一个 float）。收到的人看长度就知道是哪一种。

// 算一个 group，代替 searchGroup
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

// 算一个 block，代替 searchBlock。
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
