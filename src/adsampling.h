#pragma once
// 新: 整个文件都是新加的。ADSampling（Gao 和 Long，SIGMOD 2023）：只算一部分维度，就判断一个向量是不是太远。
// 用 --adsampling 打开。作者的 Harmony 没有这部分。
//
// 原来的 Harmony：每个 worker 把自己那段维度全部算完，才和阈值 r 比一次。
// 加上 ADSampling 以后：
//   1. 搜索前，把所有向量乘同一个随机正交矩阵。距离不变，但每一维的重要程度变得差不多
//   2. 每算 delta_d 维就判断一次：已经算出的距离 >= r × ratio，就剪掉，后面的维度不用算
// team、group、block 怎么分，worker 之间怎么传，都和 Harmony 一样。
//
// --dade-stripe 也用这里的 Test、buildTests、scanSlice、rotateRows，
// 只是旋转矩阵和 ratio 不同，见 dade_plug.h。

#include <mkl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace harmony {
namespace ads {

// 运行设置，来自命令行参数
struct Config {
    float epsilon0 = 2.1f;  // --ads_eps0：越大越保守（剪得少，recall 高）
    size_t deltaD = 32;     // --ads_delta_d：每算几维判断一次
    unsigned seed = 0;      // --ads_seed：随机正交矩阵的种子，相同的种子得到相同的矩阵
};

// 判断时 r 要乘的系数：只算了 D 维里的 i 维，距离应该有多大才算"太远"。
//   i / D                          按比例，i 维应该占总距离的多少
//   (1 + epsilon0 / sqrt(i))^2     留的余地。算得越少越不准，余地就越大
// 公式和 ADSampling-main/src/adsampling.h 的 ratio 一样，只是 epsilon0 改成参数传进来
inline float ratio(const int& D, const int& i, float epsilon0) {
    if (i == D) return 1.0;  // 全部算完了，就是真实距离，直接和 r 比
    return 1.0 * i / D * (1.0 + epsilon0 / std::sqrt(i)) * (1.0 + epsilon0 / std::sqrt(i));
}

// 一个判断点：这个 worker 算到自己那段的第 end 维时，和 r × scale 比一次
struct Test {
    size_t end;   // 在自己那段里算了几维
    float scale;  // r 要乘的系数
};

// 列出一个 worker 在一个 block 里的所有判断点。
//   before     前面的 worker 已经算了几维
//   sliceLen   这个 worker 自己有几维
//   chainDims  全部 worker 加起来有几维
//   delta      每几维判断一次
//   scaleOf    scaleOf(全部维数, 已算维数) = r 要乘的系数
// 维数按整条链来数，所以切给几个 worker 都在同样的位置判断。
// 例：delta = 32，第 2 个 worker 前面已经算了 240 维，它的第一个判断点在第 256 维，也就是自己的第 16 维
template <typename ScaleFn>
inline std::vector<Test> buildTests(size_t before, size_t sliceLen, size_t chainDims, size_t delta, ScaleFn scaleOf) {
    std::vector<Test> tests;
    for (size_t g = before + 1; g <= before + sliceLen; g++) {
        if (g % delta == 0 || g == chainDims) {
            tests.push_back({g - before, scaleOf((int)chainDims, (int)g)});
        }
    }
    return tests;
}

// 算一个向量在这个 worker 这段维度上的距离，边算边判断。
//   run     传进来：前面的 worker 算出的距离之和；传出去：加上自己这段之后的和
//   r       阈值，现在第 k 近的距离
//   dims    累计真正算了几维（测量用）
//   distFn  算一小段距离的函数，和原来的 Harmony 用同一个
// 返回 true = 太远，剪掉
template <typename DistFn>
inline bool scanSlice(float& run, const float* query, const float* codes, const std::vector<Test>& tests,
                      size_t sliceLen, float r, size_t& dims, DistFn distFn) {
    size_t at = 0;  // 自己这段已经算到第几维
    for (const Test& t : tests) {
        run += distFn(query + at, codes + at, t.end - at);
        dims += t.end - at;
        at = t.end;
        if (run >= r * t.scale) {
            return true;
        }
    }
    if (at < sliceLen) {  // 最后一个判断点之后还剩几维：算完，留给下一个 worker 判断
        run += distFn(query + at, codes + at, sliceLen - at);
        dims += sliceLen - at;
    }
    return false;
}

// 随机正交矩阵，D × D，一行一行存。
// 做法和 ADSampling 的 randomized.py 一样：先随机生成，再用 Gram-Schmidt 让每一列互相垂直、长度为 1。
// 用 double 做两遍，减少误差
inline std::vector<float> randomOrthogonal(size_t D, unsigned seed) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> a(D * D);  // 第 j 列存在 a[j*D ... j*D+D)
    for (double& v : a) v = normal(gen);
    for (size_t j = 0; j < D; j++) {
        double* cj = a.data() + j * D;
        for (int pass = 0; pass < 2; pass++) {
            for (size_t i = 0; i < j; i++) {  // 减掉在前面每一列方向上的部分
                const double* ci = a.data() + i * D;
                double dot = 0;
                for (size_t t = 0; t < D; t++) dot += ci[t] * cj[t];
                for (size_t t = 0; t < D; t++) cj[t] -= dot * ci[t];
            }
        }
        double norm = 0;
        for (size_t t = 0; t < D; t++) norm += cj[t] * cj[t];
        norm = std::sqrt(norm);
        for (size_t t = 0; t < D; t++) cj[t] /= norm;
    }
    std::vector<float> P(D * D);
    for (size_t row = 0; row < D; row++)
        for (size_t col = 0; col < D; col++) P[row * D + col] = (float)a[col * D + row];
    return P;
}

// 旋转 n 个向量：X = X × P，结果直接写回 X。每次做 4096 个，少占内存
inline void rotateRows(float* X, size_t n, size_t D, const std::vector<float>& P) {
    const size_t chunk = 4096;
    std::vector<float> tmp(chunk * D);
    for (size_t s = 0; s < n; s += chunk) {
        size_t m = std::min(chunk, n - s);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (MKL_INT)m, (MKL_INT)D, (MKL_INT)D, 1.0f,
                    X + s * D, (MKL_INT)D, P.data(), (MKL_INT)D, 0.0f, tmp.data(), (MKL_INT)D);
        std::copy_n(tmp.data(), m * D, X + s * D);
    }
}

}  // namespace ads
}  // namespace harmony
