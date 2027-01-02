#pragma once
// 新: 整个文件都是新加的。DADE（Deng 等人，VLDB 2025）接到 Harmony 上，用 --dade-stripe 打开。作者的 Harmony 没有这部分。
//
// DADE 和 ADSampling 的步骤一样（见 adsampling.h），只有两处不同：
//   1. 旋转矩阵：用 PCA，不是随机矩阵。旋转后最前面的维度最重要，算几维就能看出远近
//   2. ratio：用每一维的重要程度（特征值）和误差表 epsilon 来算
// 公式和参数都保持 DADE 论文的做法。ratio 直接用 vendor/dade.h，它是 DADE-main/src/dade.h 的原样拷贝。
//
// stripe 是我们改的部分：只改数据放在哪个 worker，见 order.h。
//
// 要先运行两个脚本，准备好 <数据集>/dade/ 里的文件：
//   python3 scripts/dade/pca.py 数据总目录 数据集           → P.fvecs（旋转矩阵）、LMD.fvecs（特征值）
//   python3 scripts/dade/getEpsilon.py 数据总目录 数据集    → E/0.10.fvecs 等（误差表，每个 ps 一个文件）
//
// 注意：vendor/dade.h 里有全局变量，只能被一个 .cpp 包含，所以这个文件只给 query.cpp 用。

#include <mpi.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "adsampling.h"
#include "vendor/dade.h"

namespace harmony {
namespace dadeplug {

// 运行设置，来自命令行参数
struct Config {
    float ps = 0.1f;     // --dade_ps：允许判断错的比例，决定用哪个误差表
    size_t deltaD = 32;  // --dade_delta_d：每算几维判断一次
    std::string dir;     // --dade_dir：放 P、LMD、E 的文件夹，默认 <数据集>/dade
};

// worker 算 ratio 需要的两张表，master 读好以后发给所有 worker
struct Tables {
    std::vector<float> lmd;  // 每一维的特征值（重要程度），大致从大到小
    std::vector<float> eps;  // eps[i]：只算前 i+1 维时，误差最大有多少
};

// ---------- 读文件（只有 master 做） ----------

// fvecs 格式：每一行先是一个 int32 写维数，后面是这么多个 float
struct Fvecs {
    size_t rows = 0, dim = 0;
    std::vector<float> data;
};

inline Fvecs readFvecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path + " (run scripts/dade/pca.py and getEpsilon.py first)");
    Fvecs f;
    int32_t dim = 0;
    while (in.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
        if (dim <= 0 || (f.dim != 0 && (size_t)dim != f.dim)) throw std::runtime_error("bad row in " + path);
        f.dim = (size_t)dim;
        size_t at = f.data.size();
        f.data.resize(at + f.dim);
        if (!in.read(reinterpret_cast<char*>(f.data.data() + at), f.dim * sizeof(float)))
            throw std::runtime_error("truncated " + path);
        f.rows++;
    }
    return f;
}

// 读旋转矩阵 P（返回值）和两张表（写进 t）。d 是数据集的维数，文件对不上就报错
inline std::vector<float> loadFiles(const Config& cfg, size_t d, Tables& t) {
    char ps[32];
    snprintf(ps, sizeof(ps), "%.2f", cfg.ps);  // getEpsilon.py 用两位小数做文件名，例如 E/0.10.fvecs
    Fvecs P = readFvecs(cfg.dir + "/P.fvecs");
    Fvecs L = readFvecs(cfg.dir + "/LMD.fvecs");
    Fvecs E = readFvecs(cfg.dir + "/E/" + ps + ".fvecs");
    if (P.rows != d || P.dim != d || L.dim != d || E.dim != d)
        throw std::runtime_error(cfg.dir + " was not made for this dataset (d=" + std::to_string(d) + ")");
    t.lmd = L.data;
    t.eps = E.data;
    return P.data;
}

// ---------- master 把两张表发给所有 worker ----------
// 每个进程都要调用一次。master 传进填好的 t，worker 传进空的 t
inline void bcastTables(Tables& t) {
    unsigned long long d = t.lmd.size();
    MPI_Bcast(&d, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    t.lmd.resize(d);
    t.eps.resize(d);
    MPI_Bcast(t.lmd.data(), (int)d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(t.eps.data(), (int)d, MPI_FLOAT, 0, MPI_COMM_WORLD);
}

// ---------- worker 算出判断点 ----------

// 填好 DADE 的全局变量，和 DADE-main/src/search_ivf.cpp 启动时做的一样。
// 之后 dade::ratio(D, i) 就能用了：前 i 维的特征值占多少 × (1 + epsilon[i])^2
inline void setDadeGlobals(const Tables& t, size_t deltaD) {
    dade::D = (unsigned)t.lmd.size();
    dade::delta_d = (unsigned)deltaD;
    dade::lmds = t.lmd;
    dade::epsilon.clear();
    dade::epsilon.push_back(1.0e10);  // 占位，让 epsilon[i] 正好对应"算了 i 维"
    dade::epsilon.insert(dade::epsilon.end(), t.eps.begin(), t.eps.end());
    dade::USE_PCA = true;
    dade::FIX_DIM = false;
    dade::cdf_lmd.clear();  // compute_cdf_lmd 是往后追加的，所以先清空
    dade::compute_cdf_lmd();
}

// 每个 block 的判断点。chainPos[block] = 这个 worker 在这个 block 里排第几（从 0 开始）。
// stripe 保证排第 s 的 worker 存的就是第 s 段 PCA 维度，所以只看排第几就够了
inline std::vector<std::vector<ads::Test>> stripeTests(const Tables& t, const std::vector<int>& chainPos,
                                                       size_t blockDim, size_t deltaD) {
    setDadeGlobals(t, deltaD);
    std::vector<std::vector<ads::Test>> tests;
    for (int pos : chainPos)
        tests.push_back(ads::buildTests((size_t)pos * blockDim, blockDim, t.lmd.size(), deltaD,
                                        [](int D, int i) { return dade::ratio(D, i); }));
    return tests;
}

}  // namespace dadeplug
}  // namespace harmony
