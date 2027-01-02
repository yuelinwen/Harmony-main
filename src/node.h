// ============================================================================
// node.h：三种 worker 的声明。每种切法对应一种 worker：
//
//   类名          切法（--mode）    每个 worker 手里有什么
//   Worker        block（只按维度）  全部向量，但只有自己那段维度
//   BaseWorker    base（只按向量）   一部分簇，维度是完整的
//   GroupWorker   group（混合切）    一部分簇，而且只有自己那段维度   ← Harmony 的主要方法
//
// 具体实现在 node.cpp。看源码时建议先看 GroupWorker。
// ============================================================================
#ifndef NODE_H
#define NODE_H
#include <mpi.h>
#include <numeric>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <vector>

#include "IVF.h"
#include "adsampling.h"  // 新: ADSampling 和 DADE 的判断点
#include "cassert"
#include "utils.h"  // 工具函数
#include "heap.hpp"  // 堆：保存 top-k
#include "IVFScan.hpp"  // 逐个算距离
#include "load_aware.h"  // 新: --load-aware
#include "order.h"  // 次序表：先算哪个 block，算完发给谁
#include "runstats.h"  // 新: 测量

namespace harmony {

class Index;  // 先声明有 Index 这个类，避免两个头文件互相包含

using namespace std;

// 新: 作者原来固定是 10000，--presume_nq 可以改小。预设最多有几个 query，用来提前分配空间
inline int presumeNq = 10000;
inline bool presumeNqOverridden = false;

// ============================ Worker：只按维度切 ============================
// 每个 worker 有全部向量，但只有一段维度。算完自己那段，把“部分距离”传给下一个 worker。
class Worker {
private:
public:
    // InitInfo：master 一开始广播给所有 worker 的基本信息
    struct InitInfo {
        size_t d, block_dim, workerCount;  // 总维度；每个 worker 管几维；worker 数
        size_t nlist;  // 簇的数量
        size_t blockCount, nprobe, nb;  // block 数；每个 query 搜几个簇；向量总数
        idx_t presumeBlockDistancesSize;  // 估计一个 block 需要多大的距离空间
        InitInfo(size_t d, size_t block_dim, size_t workerCount, size_t nlist, size_t blockCount, size_t nprobe,  // 构造函数：逐个填好
                 size_t nb, idx_t presumeBlockDistancesSize)
            : d(d),
              block_dim(block_dim),
              workerCount(workerCount),
              nlist(nlist),
              blockCount(blockCount),
              nprobe(nprobe),
              nb(nb),
              presumeBlockDistancesSize(presumeBlockDistancesSize)
              {}
        InitInfo() : d(0), block_dim(0), workerCount(0), nlist(0), blockCount(0), nprobe(0), nb(0), presumeBlockDistancesSize(0)  {}  // 默认构造：全部填 0
        void print() {  // 打印这些信息
            cout << GREEN << "InitInfo:[";
            cout << "d:" << d;
            cout << ",nlist:" << nlist;
            cout << ",nprobe:" << nprobe;
            cout << ",worker:" << workerCount;
            cout << ",block_dim:" << block_dim;
            cout << ",nb:" << nb;
            cout << ",presume:" << presumeBlockDistancesSize / 1000000000 << "GB";
            cout << "]";
            cout << endl;
        }
    };
    // Represents the information that needs to be included in a search request

    size_t rank = 0;  // 自己的编号，从 1 开始
    size_t blockSize = 0;  // 每个 block 有几个 query
    size_t nq = 0;  // query 的总数
    size_t k = 0;  // top-k 里的 k

    std::unique_ptr<size_t[]> listSizes;         // Number of vectors in each of the nlist clusters  // 每个簇有几个向量

    std::unique_ptr<float[]> querys;             // nq query vectors, each with block_dim dimensions  // 所有 query，只保留自己那段维度

    std::unique_ptr<idx_t[]> blockSearchOrder;   // Order of blocks to search, element i is the blockId to search at the i-th step  // 计划的 block 次序（收到了，但搜索时没有直接用它）

    std::unique_ptr<idx_t[]> listidqueries;      // nq * nprobe query vectors' corresponding cluster IDs  // 每个 query 要搜的簇编号

    std::unique_ptr<idx_t[]> queryCompareSize;   // Number of base vectors to compare for each query vector  // 每个 query 一共要比较几个向量

    // 前缀和：用来找到“第 q 个 query 的距离从哪里开始存”
    // 例子：三个 query 要比较 3、5、2 个向量，前缀和就是 0、3、8、10
    // The prefix sum of queryCompareSize is stored in queryCompareSizePreSum to calculate offset for each query
    std::unique_ptr<idx_t[]> queryCompareSizePreSum;

    vector<std::unique_ptr<float[]>> distanceHeap;  // 每个 block 的 top-k 距离（堆）
    vector<std::unique_ptr<idx_t[]>> idHeap;  // 每个 block 的 top-k 编号（堆）

    // std::unique_ptr<float[]> heapTops;
    vector<std::unique_ptr<float[]>> distancesForBlocks;  // 旧的距离空间（已改用 DistanceBufferPool）
    size_t blockDistancesSize;  // 每个 block 的距离空间的上限，超过就报错

    double waitTime = 0;  // 花在等待和传输上的总时间
    double searchTime = 0;  // 花在算距离上的总时间

    // size_t presumeNq = 370, presumeK = 100;
    size_t presumeK = 100;  // 预设 k 最大是 100

      // DistanceBufferPool：管理存“部分距离”的内存。
      // 内存够时，每个 block 一块空间；内存不够时，几个 block 轮流使用少量空间。
      // Temporary storage for each block's computation result
    class DistanceBufferPool {
        vector<std::unique_ptr<float[]>> distancesForBlocks; // Actual storage buffer  // 真正的空间
        vector<int> blockIds; // The blockId corresponding to each entry in distancesForBlocks  // 第 i 块空间现在给哪个 block 用，-1 表示空着
        vector<bool> used; // Whether each distancesForBlocks entry is currently in use  // 第 i 块空间是否正在使用
        size_t spareBlock = 0; // Number of available buffers  // 还剩几块空的
        bool useDynamicAlloc = false; // If true, the index of distancesForBlocks does not represent blockId; otherwise, it does  // false = 内存够，一个 block 一块；true = 内存不够，轮流用
        int MAXCHUNKSIZE;  // 一次 MPI 最多传几个数，超过就要拆开传

        // Action：内存不够时排队等待的一件事
        struct Action {
            bool use;  // true = 只要空间；false = 要空间并接收数据
            size_t blockId;  // 哪个 block
            idx_t compareSize;  // 要接收几个距离
            size_t sender;  // 从哪个 worker 接收
            Action(size_t blockId) : blockId(blockId) {  // 构造“只要空间”的请求
                use = true;
            }
            Action(size_t blockId, idx_t compareSize, size_t sender)   // 构造“要空间并接收”的请求
            : blockId(blockId), compareSize(compareSize), sender(sender) {
                use = false;
            }
        };
        queue<Action> waitList; // Whether the action is use or receive  // 排队等空间的请求，先来先得

        // generateChunkTag：给每一小段数据一个不重复的标签（tag），这样收发双方能对上。
        //   blockId：block 编号；chunkIndex：这是该 block 的第几小段。标签 = blockId × 10000 + chunkIndex
        int generateChunkTag(size_t blockId, int chunkIndex) {
            // Use a large enough multiplier to avoid collision of chunkIndex within a block
            // Also ensure it doesn't exceed MPI_TAG_UB (usually minimum 32767)
            const int chunkMultiplier = 10000;  // 每个 block 最多 10000 小段
            int tag = static_cast<int>(blockId) * chunkMultiplier + chunkIndex;  // 最后的标签
            if (chunkMultiplier < chunkIndex) {
                cerr << "Error: chunkMultiplier < chunkIndex" << chunkMultiplier<< " < " << chunkIndex << endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            // MPI 的标签有上限，超过就报错退出
            // Optional: check if tag exceeds MPI_TAG_UB (max supported tag)
            int tag_ub;  // MPI 允许的最大标签
            int found;  // 是否查到了这个上限
            MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &tag_ub, &found);
            if (found && tag > tag_ub) {
                cerr << "Error: MPI tag exceeds MPI_TAG_UB: " << tag << " > " << tag_ub << endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            return tag;
        }

        // IRecvSplit：开始接收一个 block 的部分距离（不等待，马上返回）。数据太大就分几段接收。
        //   buffer：放到哪里；compareSize：有几个距离；sender：谁发来的；reqs：输出，用来查询“收到没有”
        void IRecvSplit(float* buffer, size_t blockId, idx_t compareSize, size_t sender, vector<MPI_Request>& reqs) {
            if(reqs.size() != 0) {
                cerr << "what the fuck" << endl;
            }
            if (compareSize > MAXCHUNKSIZE) {
                cout << YELLOW << format("WARNING: block {} compare size {} too big, split into {}", blockId, compareSize, (compareSize + MAXCHUNKSIZE - 1) / MAXCHUNKSIZE) << RESET << endl;

                idx_t sizeToReceive = compareSize;  // 还剩多少没安排接收
                int chunkIndex = 0;  // 第几小段
                int offset = 0;  // 这一小段放在 buffer 的什么位置

                while (sizeToReceive > MAXCHUNKSIZE) {
                    MPI_Request req;  // 这一小段的接收请求
                    int tag = generateChunkTag(blockId, chunkIndex);  // 标签

                    MPI_Irecv(buffer + offset, MAXCHUNKSIZE, MPI_FLOAT, sender, tag, MPI_COMM_WORLD, &req);
                    // cout << format("IRecvSplit worker {} tag {}", worker->rank, tag) << endl; 
                    reqs.push_back(req);

                    sizeToReceive -= MAXCHUNKSIZE;
                    offset += MAXCHUNKSIZE;
                    chunkIndex++;
                }

                // Last chunk
                MPI_Request req;  // 这一小段的接收请求
                int tag = generateChunkTag(blockId, chunkIndex);  // 标签
                MPI_Irecv(buffer + offset, sizeToReceive, MPI_FLOAT, sender, tag, MPI_COMM_WORLD, &req);
                // cout << format("IRecvSplit worker {} last tag {}", worker->rank, tag) << endl; 
                reqs.push_back(req);

            // 数据不大：一次收完
            } else {
                MPI_Request req;  // 接收请求
                int tag = generateChunkTag(blockId, 0);  // 标签
                MPI_Irecv(buffer, compareSize, MPI_FLOAT, sender, tag, MPI_COMM_WORLD, &req);
                reqs.push_back(req);
            }
        }

        Worker* worker;  // 这块空间属于哪个 worker

    public:
        // 构造函数：先试着给每个 block 分一块空间；内存不够就改成“轮流用”
        DistanceBufferPool(const InitInfo& info, Worker* worker) : worker(worker) {
            MAXCHUNKSIZE = INT_MAX;  // 最多一次传 INT_MAX 个数（MPI 的限制）
            distancesForBlocks = vector<std::unique_ptr<float[]>>();
            waitList = queue<Action>();
            try {
                for (size_t i = 0; i < info.blockCount; i++) {
                    distancesForBlocks.push_back(std::make_unique<float[]>(info.presumeBlockDistancesSize));
                }
                cout << YELLOW << format("use Normal Alloc") << RESET << endl;
            // 内存不够：分到几块算几块
            } catch (const std::bad_alloc& e) { 
                useDynamicAlloc = true;
                blockIds = vector<int>(distancesForBlocks.size(), -1);
                used = vector<bool>(distancesForBlocks.size(), false);
                spareBlock = distancesForBlocks.size();
                cout << YELLOW << format("use Dynamic Alloc") << RESET << endl;
            }
            cout << format("buffer size {}", distancesForBlocks.size()) << endl;
        }

        // getBuffer：拿到 block blockId 的那块空间；找不到返回空指针
        float* getBuffer(size_t blockId) { // Get the buffer for a specific blockId
            if(!useDynamicAlloc) {
                return distancesForBlocks[blockId].get();
            }
            for (int i = 0; i < distancesForBlocks.size(); i++) {
                if(used[i] && (blockIds[i] == blockId)) {
                    return distancesForBlocks[i].get();
                }
            }
            cerr << RED << format("getBuffer {} not found", blockId) << RESET << endl;
            return nullptr;
        }

        // IRecv：给 block 找一块空间并开始接收。返回 false 表示暂时没空间，已排队
        bool IRecv(size_t blockId, idx_t compareSize, size_t sender, vector<MPI_Request>& reqs) {
            if(!useDynamicAlloc) {
                IRecvSplit(distancesForBlocks[blockId].get(), blockId, compareSize, sender, reqs);
                return true;
            } else {
                if(spareBlock <= 0) {
                    waitList.push(Action(blockId, compareSize, sender));
                    return false;
                } else {
                    for (int i = 0; i < distancesForBlocks.size(); i++) {
                        if(used[i] == false) {
                            used[i] = true;
                            blockIds[i] = blockId;
                            IRecvSplit(distancesForBlocks[i].get(), blockId, compareSize, sender, reqs);
                            cout << format("Irecv {}", blockId) << endl;
                            spareBlock--;
                            return true;
                        }
                    }
                }
                return false;
            }
        }

        // ISendSplit：把一个 block 的部分距离发给 receiver（不等待）。数据太大就分几段发
        void ISendSplit(const float* buffer, size_t blockId, idx_t compareSize, size_t receiver, std::vector<MPI_Request>& reqs) {
            cout << YELLOW << format("WARNING: block {} ISendSplit, split into {}", blockId, (compareSize + MAXCHUNKSIZE - 1) / MAXCHUNKSIZE) << RESET << endl;
            idx_t sizeLeft = compareSize;  // 还剩多少没发
            idx_t offset = 0;  // 从哪里开始发
            int chunkIndex = 0;  // 第几小段

            while (sizeLeft > 0) {
                int chunkSize = static_cast<int>(std::min<idx_t>(sizeLeft, MAXCHUNKSIZE));  // 这一小段有几个数
                int tag = generateChunkTag(blockId, chunkIndex);  // 标签
                MPI_Request req;  // 这一小段的发送请求

                MPI_Isend(buffer + offset, chunkSize, MPI_FLOAT, receiver, tag, MPI_COMM_WORLD, &req);
                // cout << format("ISendSplit worker {} tag {}", worker->rank, tag) << endl; 
                reqs.push_back(req);

                offset += chunkSize;
                sizeLeft -= chunkSize;
                chunkIndex++;
            }
        }

        // use：给 block 占一块空间（不接收数据）。返回 false 表示没空间，已排队
        bool use(size_t blockId) { // Request allocation of buffer for blockId, return whether successful
            if(!useDynamicAlloc) {
                return true;
            } else {
                if(spareBlock <= 0) {
                    waitList.push(Action(blockId));
                    return false;
                } 
                for (int i = 0; i < distancesForBlocks.size(); i++) {
                    if(used[i] == false) {
                        used[i] = true;
                        blockIds[i] = blockId;
                        cout << format("use {}", blockId) << endl;
                        spareBlock--;
                        return true;
                    }
                }
                return false;
            }
        }

        // releaseBuffer：还回 block 的空间，并让排队的第一个请求继续（目前没被调用）
        bool releaseBuffer(size_t blockId) { // Release the buffer for a given blockId
            if(!useDynamicAlloc) {
                return true;
            } else {
                for (int i = 0; i < distancesForBlocks.size(); i++) {
                    if(used[i] && (blockIds[i] == blockId)) {
                        used[i] = false;
                        blockIds[i] = -1;
                        cout << format("release {}", blockId) << endl;
                        spareBlock++;
                        // 有人在排队：处理第一个
                        if(!waitList.empty()) {
                            auto action = waitList.front();  // 排在最前面的请求
                            if(action.use) {
                                use(action.blockId);
                            } else {
                                IRecv(action.blockId, action.compareSize, action.sender, worker->disRequests[action.blockId]);
                            }
                            waitList.pop();
                        }
                        return true;
                    }
                }
                return false;
            }
        }
    };

    std::unique_ptr<DistanceBufferPool> distanceBufferPool;  // 距离空间的管理器


    // idx_t presumeBlockDistancesSize;
    InitInfo info;  // master 发来的基本信息

    void addIVFs(vector<std::unique_ptr<float[]>>& listCodesBuffer);  // 只有声明，没有实现

    // MPI_Comm worker_comm;

    // Each entry in the vector corresponds to a block
    // vector<MPI_Request> infoRequests;
    vector<vector<MPI_Request>> disRequests;  // 接收请求：disRequests[b] 用来查 block b 的部分距离收到没有
    vector<vector<MPI_Request>> sendRequests;  // 发送请求：sendRequests[b] 用来查 block b 发完没有
    // vector<MPI_Request> sendRequests;
    vector<MPI_Request> sendDistanceRequests;  // 目前没用到
    vector<MPI_Request> sendIdRequests;  // 目前没用到
    
    // vector<MPI_Status> statuses;

    // sendNextWorker[b]：block b 算完发给谁，0 = 自己是最后一个，结果发给 master
    // recvPrevWorker[b]：block b 从谁那里收，0 = 自己是第一个，直接算
    std::unique_ptr<idx_t[]> sendNextWorker; // When blockId i is received, send it to the worker with rank sendNextWorker[i]; sendNextWorker[i] = 0 means send it to the master
    std::unique_ptr<idx_t[]> recvPrevWorker; // BlockId i should be received from the worker with rank recvPrevWorker[i]; recvPrevWorker[i] = 0 means no need to receive, and calculation can be done directly

    MyStopWatch uniWatch;  // 总计时器

    std::unique_ptr<Index> index;  // 用来存自己那部分向量

    bool blockSend = false;  // 是否用阻塞式发送
    bool cut = false;  // 是否剪枝
    std::unique_ptr<float[]> heapTops;  // 每个 query 的阈值：部分距离超过它，这个向量就不用再算了
    vector<double> skipRates;  // 每个 block 的剪枝率（%）


    // 初始化：接收向量等数据，分配空间
    void init(int rank, bool blockSend);
    // 自己是不是这个 block 的最后一个 worker。是的话距离已经完整，要更新 top-k 并发给 master
    bool shouldSendHeap(size_t blockId) {
        return  sendNextWorker[blockId] == 0;
    }
   
    // 从完整的 query 里，只取自己那段维度存下来。querys：完整 query；nq：query 数
    void addQuerys(const float* querys, size_t nq) {
        // this->querys = std::make_unique<float[]>(nq * info.block_dim);
        copy_n_partial_vector(querys, this->querys.get(), info.d, info.block_dim, info.block_dim * (rank - 1), nq);
    }

    // 搜索的主循环。cut：是否剪枝
    void search(bool cut);

    // 一个 block 里所有 query 一共要比较几个向量 = 这个 block 有几个部分距离
    idx_t getTotalQueryCompareSize(size_t blockId) {
        size_t queryStart = blockId * blockSize;  // 这个 block 的第一个 query
        idx_t totalQueryCompareSize = queryCompareSizePreSum[queryStart + blockSize] - queryCompareSizePreSum[queryStart];  // 总数 = 前缀和的结尾 - 开头
        // if(totalQueryCompareSize > INT_MAX) {
        //     // cerr << RED << "increase block size" << RESET << endl;
        //     cerr << YELLOW << "warning : totalQueryCompareSize > INT_MAX" << RESET << endl;
        //     // cout << totalQueryCompareSize << endl;
        //     // throw std::invalid_argument("increase block size");
        // }
        return totalQueryCompareSize;
    }

    // 搜索结束后，把剪枝率发给 master
    void postSearch() {
        if(cut) {
            MPI_Send(skipRates.data(), info.blockCount, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD); 
        }
    }

    idx_t totalSkip = 0;  // 一共跳过了几个向量
    idx_t totalCompare = 0;  // 一共要比较几个向量

    // 搜索一个 block：算自己那段维度，然后传给下一个 worker 或发给 master
    void searchBlock(size_t blockId, bool cut);
    
};

// ============================ BaseWorker：只按向量切 ============================
// 每个 worker 管一部分簇，维度完整，所以 worker 之间不用传数据，各算各的。
class BaseWorker {
private:
public:
    // InitInfo：master 发给每个 worker 的基本信息
    struct InitInfo {
        size_t d, workerCount;  // 维度；worker 数
        size_t nlist;  // 簇的数量
        size_t nprobe, nb;  // 每个 query 搜几个簇；向量总数
        size_t startIVFId, ivfCount;  // 自己管的簇：从第几个开始、有几个
        InitInfo(size_t d, size_t workerCount, size_t nlist, size_t nprobe,
                 size_t nb, size_t beginIVF, size_t ivfCount)
            : d(d),
              workerCount(workerCount),
              nlist(nlist),
              nprobe(nprobe),
              nb(nb),
              startIVFId(beginIVF),
              ivfCount(ivfCount)
              {}
        InitInfo() : d(0), workerCount(0), nlist(0), nprobe(0), nb(0), startIVFId(0),  // 默认构造：全部填 0
              ivfCount(0) {}
        void print() {  // 打印这些信息
            cout << GREEN << "InitInfo:[";
            cout << "d:" << d;
            cout << ",nlist:" << nlist;
            cout << ",nprobe:" << nprobe;
            cout << ",worker:" << workerCount;
            cout << ",nb:" << nb;
            cout << ",startIVFId:" << startIVFId;
            cout << ",ivfCount:" << ivfCount;
            cout << "]";
            cout << endl;
        }
    };
    // Represents the information needed in a single search request

    size_t rank = 0;  // 自己的编号，从 1 开始
    size_t nq = 0;  // query 的总数
    size_t k = 0;  // top-k 里的 k
    std::unique_ptr<size_t[]> listSizes;         // Number of vectors in each of the nlist clusters  // 自己管的每个簇有几个向量
    vector<std::unique_ptr<float[]>> listCodes;  // Vectors in each of the nlist clusters  // 自己管的每个簇的向量
    vector<std::unique_ptr<size_t[]>> listIds;  // IDs of the vectors in each of the nlist clusters  // 自己管的每个簇的向量编号
    std::unique_ptr<float[]> querys;             // nq query vectors, each with a dimension of block_dim  // 所有 query（完整维度）
    std::unique_ptr<idx_t[]> listidqueries;      // nq * nprobe cluster IDs corresponding to similar query vectors  // 每个 query 要搜的簇编号
    
    std::unique_ptr<float[]> distances;  // 每个 query 的 top-k 距离（只在自己的簇里找）
    std::unique_ptr<idx_t[]> labels;  // 每个 query 的 top-k 编号
    std::unique_ptr<float[]> heapTops;  // 每个 query 的阈值

    InitInfo info;  // master 发来的基本信息

    MyStopWatch uniWatch;  // 总计时器

    std::unique_ptr<Index> index;  // 用来存自己那部分向量
    // Index* index;

    double waitTime = 0, searchTime = 0;  // 等待时间；算距离的时间

    bool cut = false;  // 是否剪枝

    // void init(int rank, tribase::Index* index) {
    // 初始化：接收自己的簇，再接收 query
    void init(int rank);
    
    
    // 单线程搜索 n 个 query，只看自己管的簇
    void single_thread_search_simple(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, idx_t* listidqueries, float* heapTops);
    void single_thread_search_fast(size_t n, const float* queries, size_t k, float* distances, idx_t* labels, idx_t* listidqueries);  // 只有声明，没有实现
    
    // 搜索，然后把结果发给 master
    void search(bool cut);

    
};


// ============================ GroupWorker：混合切（重点）============================
// worker 先分成几个 team：不同 team 管不同的簇；同一个 team 里的 worker 管同样的簇、不同的维度。
// 例子 2×4、960 维：team 1 = worker 1~4，team 2 = worker 5~8。
//   worker 1 和 5 管第 1 段维度（第 1~240 维），worker 2 和 6 管第 2 段，依此类推。
class GroupWorker {
private:
public:
    // InitInfo：master 发给每个 worker 的基本信息（每个 worker 收到的不一样）
    struct InitInfo {
        const size_t d, block_dim, workerCount;  // 总维度；自己管几维；worker 总数
        const size_t nlist;  // 簇的数量
        const size_t blockCount, nprobe, nb;  // 每个 group 有几个 block；每个 query 搜几个簇；向量总数
        const idx_t presumeBlockDistancesSize;  // 估计一个 block 需要多大的距离空间
        const size_t groupCount, teamCount, teamSize;  // group 数；team 数；每个 team 的 worker 数
        const size_t startIVFId, ivfCount;  // 自己的 team 管的簇：从第几个开始、有几个
        const size_t teamId, rankInsideTeam;  // 自己在第几个 team；自己是 team 里的第几个（都从 1 开始）

        // 构造函数：逐个填好，没给的就是 0
        // Constructor with default values for all fields
        InitInfo(size_t d = 0, size_t block_dim = 0, size_t workerCount = 0, size_t nlist = 0, size_t blockCount = 0,
                size_t nprobe = 0, size_t nb = 0, idx_t presumeBlockDistancesSize = 0, size_t groupCount = 0,
                size_t teamCount = 0, size_t teamSize = 0, size_t startIVFId = 0, size_t ivfCount = 0, 
                size_t teamId = 0, size_t rankInsideTeam = 0)
            : d(d), block_dim(block_dim), workerCount(workerCount), nlist(nlist), blockCount(blockCount), 
            nprobe(nprobe), nb(nb), presumeBlockDistancesSize(presumeBlockDistancesSize), groupCount(groupCount), 
            teamCount(teamCount), teamSize(teamSize), startIVFId(startIVFId), ivfCount(ivfCount), 
            teamId(teamId), rankInsideTeam(rankInsideTeam) {}

        // Default constructor with all values set to zero
        // InitInfo()
        //     : d(0), block_dim(0), workerCount(0), nlist(0), blockCount(0), nprobe(0), nb(0),
        //     presumeBlockDistancesSize(0), groupCount(0), teamCount(0), teamSize(0), 
        //     startIVFId(0), ivfCount(0), teamId(0), rankInsideTeam(0) {}

        // 打印这些信息
        // Print method
        void print() const {
            cout << GREEN << "InitInfo: [";
            cout << "d:" << d;
            cout << ", nlist:" << nlist;
            cout << ", nprobe:" << nprobe;
            cout << ", worker:" << workerCount;
            cout << ", block_dim:" << block_dim;
            cout << ", nb:" << nb;
            cout << ", presume:" << presumeBlockDistancesSize / 1000000000 << "GB"; // Presumed size in GB
            cout << ", groupCount:" << groupCount;
            cout << ", teamCount:" << teamCount;
            cout << ", teamSize:" << teamSize;
            cout << ", startIVFId:" << startIVFId;
            cout << ", ivfCount:" << ivfCount;
            cout << ", teamId:" << teamId;
            cout << ", rankInsideTeam:" << rankInsideTeam;
            cout << "]";
            cout << "\033[0m" << endl;  // Reset color after printing
        }
    };
    
    struct Group {  // 空的，目前没用到
    };
    // getTag：给每个 (group, block) 一个不重复的标签，收发双方靠它对上
    static int getTag(size_t groupId, size_t blockId, size_t blockCount) {
        return groupId * blockCount + blockId;
    }
    // 目前没用到
    static int getDistanceHeapTag(size_t groupId) {
        return groupId * 2;
    }
    // 目前没用到
    static int getIdHeapTag(size_t groupId) {
        return groupId * 2 + 1;
    }

    size_t rank = 0;  // 自己的编号，从 1 开始
    size_t blockSize = 0;  // 每个 block 有几个 query
    size_t groupSize = 0;  // 每个 group 有几个 query
    size_t nq = 0, k = 0;  // query 总数；top-k 里的 k

    std::unique_ptr<size_t[]> listSizes;         // Number of vectors in nlist clusters  // 每个簇有几个向量（包括别的 team 的簇）
    std::unique_ptr<float[]> querys;             // nq query vectors, dimension is block_dim  // 所有 query，只保留自己那段维度
    std::unique_ptr<idx_t[]> listidqueries;      // nq * nprobe query vectors' corresponding cluster IDs  // 每个 query 要搜的簇编号，从近到远
    std::unique_ptr<idx_t[]> queryCompareSize;   // nq * nprobe query vectors' corresponding cluster IDs  // 每个 query 在“自己 team 的簇”里要比较几个向量
    std::unique_ptr<idx_t[]> queryCompareSizePreSum; // Used to calculate the offset of distancesForQueries for the q-th vector  // 前缀和：第 q 个 query 的距离从哪里开始存

    vector<std::unique_ptr<float[]>> distanceHeap; // Each pointer in the vector represents the heap of all blocks in a group  // distanceHeap[g]：group g 里所有 query 的 top-k 距离（堆）
    vector<std::unique_ptr<idx_t[]>> idHeap;  // Heap of IDs for each group  // idHeap[g]：对应的 top-k 编号

    vector<vector<std::unique_ptr<float[]>>> distancesForBlocks;  // distancesForBlocks[g][b]：group g、block b 的部分距离
    size_t blockDistancesSize;  // 一个 block 的距离空间的上限，超过就报错
    double waitTime = 0, searchTime = 0;  // 花在等待和传输上的时间；花在算距离上的时间
    size_t presumeK = 100;  // 预设 k 最大是 100
    // size_t presumeNq = 370, presumeK = 100;
    

    // idx_t presumeBlockDistancesSize;
    InitInfo info;  // master 发来的基本信息

    void addIVFs(vector<std::unique_ptr<float[]>>& listCodesBuffer);  // 只有声明，没有实现

    vector<vector<MPI_Request>> disRequests; // Each element in the vector corresponds to a block  // disRequests[b]：用来查 block b 的部分距离收到没有
    vector<MPI_Request> sendRequests;  // sendRequests[b]：用来查 block b 发完没有
    vector<MPI_Request> sendDistanceRequests;  // 目前没用到
    vector<MPI_Request> sendIdRequests;  // 目前没用到
    
    SearchOrder groupSearchOrder, blockSearchOrder;  // team 之间的次序（先算哪个 group）；team 内部的次序（先算哪个 block）

    MyStopWatch uniWatch;  // 总计时器

    std::unique_ptr<Index> index;  // 用来存自己那部分向量

    bool blockSend = false;  // 是否用阻塞式发送
    bool cut = false;  // 是否剪枝
    bool minorCut = false;  // 是否做段内细剪枝

    std::unique_ptr<float[]> heapTops;  // 每个 query 的阈值：部分距离超过它就剪掉

    vector<double> skipRates;  // 每个 block 的剪枝率（%）


    // 初始化：接收自己的簇，切出自己那段维度，分配空间
    void init(int rank, bool blockSend);

    // ---- 新: --load-aware（load_aware.h） ----
    std::vector<int> listTeam;  // 每个簇属于哪个 team（从 1 开始），master 发来的。没打开时是空的
    // 新: 这个 worker 的 team 有没有这个簇。没打开 load-aware 时，和作者的一样按编号的范围判断
    bool owns(size_t ivfId) const {
        return loadAware ? listTeam[ivfId] == (int)info.teamId
                         : ivfId >= info.startIVFId && ivfId < info.startIVFId + info.ivfCount;
    }

    // 自己是不是这个 block 在 team 里的最后一个 worker。是的话距离已经完整，要更新 top-k 并发给 master
    bool shouldSendHeap(size_t blockId) {
        return blockSearchOrder.sendNextWorker[info.rankInsideTeam][blockId] == 0;
    }
    // 接收所有 query
    void receiveQuery();
   
    // 从完整的 query 里，只取自己那段维度存下来
    void addQuerys(const float* querys, size_t nq) {
        // this->querys = std::make_unique<float[]>(nq * info.block_dim);
        copy_n_partial_vector(querys, this->querys.get(), info.d, info.block_dim, info.block_dim * (info.rankInsideTeam - 1), nq);
    }

    // 搜索的主循环：一轮一个 group
    void search(bool cut, bool minorCut);
    

    // ---- 新: ADSampling 和 DADE：算到一半就判断要不要剪（adsampling.h、dade_plug.h） ----
    bool adsOn = false;                            // 有没有打开
    std::vector<std::vector<ads::Test>> adsTests;  // 每个 block 的判断点
    // 在 init 和 fillChainPos 之后调用
    void setTests(std::vector<std::vector<ads::Test>> tests) {
        adsOn = true;
        adsTests = std::move(tests);
    }

    // ---- 新: --dade-stripe（order.h）。没打开时，下面的函数和原来的 Harmony 一样 ----
    std::vector<size_t> stripeChunk;               // 每个 stripe，这个 worker 存的是第几段维度
    std::vector<std::vector<idx_t>> stripePreSum;  // 每个 stripe 自己的 queryCompareSizePreSum
    // query 分成几个 block。stripe 时 info.blockCount 是 stripe 数 × block 数，所以要除回来
    size_t queryBlocks() const { return dadeStripe ? info.blockCount / info.teamSize : info.blockCount; }
    // blockId 对应的"前 q 个 query 一共要比较几个向量"。stripe 时只算这个 stripe 里的向量
    const idx_t* blockPreSum(size_t blockId) const {
        return dadeStripe ? stripePreSum[blockId / queryBlocks()].data() : queryCompareSizePreSum.get();
    }
    std::vector<MPI_Request> heapRequests;  // stripe 时发给 master 的 top-k，searchGroup 最后一起等
    // 按 stripe 存好每个簇的向量，init 里调用
    void placeStripes(const vector<std::unique_ptr<size_t[]>>& ids, const vector<std::unique_ptr<float[]>>& codes);

    // 一个 (group, block) 里所有 query 一共要比较几个向量 = 有几个部分距离
    idx_t getBlockQueryCompareSize(size_t groupId, size_t blockId) {
        size_t queryStart = getQueryOffset(groupId, blockId);  // 这个 block 的第一个 query
        const idx_t* queryCompareSizePreSum = blockPreSum(blockId);  // 新: stripe 时只算这个 stripe 里的向量
        idx_t totalQueryCompareSize = queryCompareSizePreSum[queryStart + blockSize] - queryCompareSizePreSum[queryStart];  // 总数 = 前缀和的结尾 - 开头
        // if((double)queryCompareSizePreSum[queryStart + blockSize] - queryCompareSizePreSum[queryStart] > INT_MAX) {
        //     cerr << RED << "increase block size" << RESET << endl;
        //     throw std::invalid_argument("increase block size");
        // }
        return totalQueryCompareSize;
    }
    // 一个 (group, block) 的第一个 query 是第几个。例：group 1、block 3 → 1 × 500 + 3 × 125 = 875
    idx_t getQueryOffset(size_t groupId, size_t blockId) {
        return groupId * groupSize + (blockId % queryBlocks()) * blockSize;  // 新: 原来是 blockId * blockSize
    }

    // 把剪枝率发给 master（目前没被调用）
    void postSearch() {
        if(cut) {
            MPI_Send(skipRates.data(), info.blockCount, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD); 
        }
    }

    // ---- 新: 测量 ----
    // 记下这个 worker 在每个 block 里排第几（从 0 开始）。每个 block 的次序不同，所以要分开记。在 init 之后调用
    void fillChainPos() {
        chainPos.assign(info.blockCount, 0);
        for (size_t block = 0; block < info.blockCount; block++) {
            const auto& chain = blockSearchOrder.searchedWorkerOrder[block];
            for (size_t i = 0; i < chain.size(); i++) {
                if ((size_t)chain[i] == info.rankInsideTeam) {
                    chainPos[block] = (int)i;
                    break;
                }
            }
        }
    }
    // 这个 worker 在 blockId 里排第几（太大就算进最后一格）
    int chainBucket(size_t blockId) const {
        int pos = chainPos[blockId];
        return (pos >= kMaxChainPos) ? kMaxChainPos - 1 : pos;
    }
    std::vector<int> chainPos;  // 每个 block 里排第几
    // 下面按位置分开统计，意思见 runstats.h 的 WorkerStat
    long long skipByPos[kMaxChainPos] = {0};
    long long compareByPos[kMaxChainPos] = {0};
    long long prunedByPos[kMaxChainPos] = {0};
    long long dimsEvalByPos[kMaxChainPos] = {0};
    long long bytesByPos[kMaxChainPos] = {0};
    long long heapBytesByPos[kMaxChainPos] = {0};
    long long bytesFwd = 0;

    idx_t totalSkip = 0;  // 一共跳过了几个向量
    idx_t totalCompare = 0;  // 一共要比较几个向量

private:
    // 搜索一个 group（一轮）：把里面的 block 全部算完
    void searchGroup(idx_t groupId);
    // 搜索一个 block（一步）
    void searchBlock(size_t blockId, size_t groupId);
    // ---- 新: --stripe_compact：代替上面两个函数，只传没被剪掉的向量（node.cpp） ----
    void searchGroupCompact(idx_t groupId);
    void searchBlockCompact(size_t blockId, size_t groupId, const uint32_t* in, size_t inWords);
    vector<vector<idx_t>> compactOffset;    // 每个 block：每个 query 的向量从第几个位置开始
    vector<vector<uint32_t>> compactOut;    // 每个 block：要传给下一个 worker 的消息
    vector<uint32_t> keptPos, keptCount;    // 正在算的 block：没被剪掉的向量的位置，每个 query 剩几个
    vector<float> keptRun;                  // 正在算的 block：没被剪掉的向量的距离之和
    // 每轮结束后，清空接收请求，给下一轮用
    void reset() {
        // for (size_t i = 0; i < info.blockCount; i++) {
        //     init_result(METRIC_L2, blockSize * k, distanceHeap[i].get(), idHeap[i].get());
        // }
        //distancefornblocks
        disRequests = vector<vector<MPI_Request>>(info.blockCount);
        for(int i = 0; i < disRequests.size(); i++) {
            disRequests[i] = vector<MPI_Request>(1);
        }
        // waitTime = searchTime = 0;
    }
    // 这个 block 从哪个 worker 收；返回 0 = 不用收，直接算
    size_t getSender(idx_t groupId, idx_t blockId);
    // 这个 block 算完发给哪个 worker；返回 0 = 自己是最后一个
    size_t getReceiver(idx_t groupId, idx_t blockId);
    // 单线程搜索一个 block 的旧版本（目前没被调用）
    void single_thread_searchBlock(size_t n, size_t blockId, size_t groupId, float* queries, float* distanceBuffer, float* simi, idx_t* idxi, idx_t* listidqueries);
};



}  // namespace tribase
#endif