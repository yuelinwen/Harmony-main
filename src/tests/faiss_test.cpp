// faiss 官方的入门例子，用来确认 faiss 能正常使用。目前没有编译
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <random>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <gtest/gtest.h>

// 用随机数据建一个 faiss 索引，搜索并打印结果
TEST(FaissTest, Basic) {
    using idx_t = faiss::idx_t;  // 编号类型
    int d = 64;       // dimension  // 维度
    int nb = 100000;  // database size  // 向量数
    int nq = 10000;   // nb of queries  // query 数

    std::mt19937 rng;  // 随机数生成器
    std::uniform_real_distribution<> distrib;  // 0 到 1 之间的随机数

    float* xb = new float[d * nb];  // 随机生成的向量
    float* xq = new float[d * nq];  // 随机生成的 query

    for (int i = 0; i < nb; i++) {
        for (int j = 0; j < d; j++)
            xb[d * i + j] = distrib(rng);
        xb[d * i] += i / 1000.;
    }

    for (int i = 0; i < nq; i++) {
        for (int j = 0; j < d; j++)
            xq[d * i + j] = distrib(rng);
        xq[d * i] += i / 1000.;
    }

    int nlist = 100;  // 簇的数量
    int k = 4;  // top-k 里的 k

    faiss::IndexFlatL2 quantizer(d);  // the other index  // 用来找最近簇中心的索引
    faiss::IndexIVFFlat index(&quantizer, d, nlist);  // IVF 索引
    assert(!index.is_trained);
    index.train(nb, xb);
    assert(index.is_trained);
    index.add(nb, xb);

    {  // search xq
        idx_t* I = new idx_t[k * nq];  // 搜到的编号
        float* D = new float[k * nq];  // 搜到的距离

        index.search(nq, xq, k, D, I);

        // 打印最后 5 个 query 的结果（默认只搜 1 个簇）
        printf("I=\n");
        for (int i = nq - 5; i < nq; i++) {
            for (int j = 0; j < k; j++)
                printf("%5zd ", I[i * k + j]);
            printf("\n");
        }

        index.nprobe = 10;  // 改成搜 10 个簇，再搜一次
        index.search(nq, xq, k, D, I);

        printf("I=\n");
        for (int i = nq - 5; i < nq; i++) {
            for (int j = 0; j < k; j++)
                printf("%5zd ", I[i * k + j]);
            printf("\n");
        }

        delete[] I;
        delete[] D;
    }

    delete[] xb;
    delete[] xq;
}
