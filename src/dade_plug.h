#pragma once
// DADE (Deng et al., VLDB 2025) as a DCO plug-in for Harmony's group search.
// Added for the experiments; not part of the authors' Harmony code. Used only
// when the run is launched with --dade, --dade-vector (the same, but only in
// the vector layout, team size 1) or --dade-cross (PCA dims interleaved across
// the slices, see crossPerm below).
//
// Same hook as --adsampling (adsampling.h): each worker scans its slice in
// delta_d chunks and tests the running sum against r * scale; the scan, the
// forwarding of INFINITY and the heap are ads::scanSlice and node.cpp,
// unchanged. DADE differs in two inputs only:
//   - the rotation: PCA, P.fvecs written by scripts/dade/pca.py;
//   - the scale at each test: DADE's own dade::ratio from vendor/dade.h,
//     which is DADE-main/src/dade.h byte for byte.
//
// Why per chain: worker r of a team holds dims [(r-1)B, rB). order.h staggers
// each block's chain, so a candidate's dims are walked slice by slice in chain
// order, not 0..D-1. DADE's cdf and epsilon are functions of the walk, so they
// are built per distinct chain: cdf by dade::compute_cdf_lmd over the
// eigenvalues in walk order, epsilon by getEpsilon.py's loop on the walk
// (epsilonForWalk below). For the natural chain 1..T (and for teamSize 1) the
// walk is DADE's own order and epsilon is getEpsilon.py's E file, unchanged.
//
// vendor/dade.h defines globals at namespace scope, so it may be compiled in
// one translation unit only: include this header from query.cpp alone.

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <format>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "adsampling.h"
#include "common.h"
#include "order.h"
#include "vendor/dade.h"

namespace harmony {
namespace dadeplug {

// Run settings, parsed from the same argv on every rank.
struct Config {
    float ps = 0.1f;      // significance level Ps; selects E/<ps>.fvecs
    size_t deltaD = 32;   // dimensions between two tests
    std::string dir;      // P.fvecs, LMD.fvecs, E/, pairs.i32
    bool check = false;
    std::string variant = "dade";  // dade, dade-vector or dade-cross
    bool cross = false;            // --dade-cross: interleave PCA dims across the team's slices
};

// What every worker needs, built by the master and broadcast once.
struct Tables {
    size_t T = 0, blockDim = 0, chainDims = 0;
    std::vector<std::vector<idx_t>> chains;   // distinct chains: worker ranks (1..T) in visit order
    std::vector<std::vector<float>> lmdWalk;  // eigenvalues in walk order, chainDims each
    std::vector<std::vector<float>> epsWalk;  // epsilon for 1..chainDims walked dims, chainDims each
    std::vector<int> epsFromFile;             // 1: getEpsilon.py's E file, 0: epsilonForWalk
};

// The dimensions a chain visits, in order: slice of chain[0], then chain[1], ...
inline std::vector<size_t> walkDims(const std::vector<idx_t>& chain, size_t blockDim) {
    std::vector<size_t> walk;
    walk.reserve(chain.size() * blockDim);
    for (idx_t rank : chain)
        for (size_t j = 0; j < blockDim; j++) walk.push_back((size_t)(rank - 1) * blockDim + j);
    return walk;
}

inline bool isNatural(const std::vector<idx_t>& chain) {
    for (size_t i = 0; i < chain.size(); i++)
        if (chain[i] != (idx_t)(i + 1)) return false;
    return true;
}

// The distinct chains of a block order (order.h staggers them, so at most T).
inline std::vector<std::vector<idx_t>> distinctChains(const SearchOrder& order) {
    std::vector<std::vector<idx_t>> out;
    for (const auto& chain : order.searchedWorkerOrder)
        if (std::find(out.begin(), out.end(), chain) == out.end()) out.push_back(chain);
    return out;
}

inline int findChain(const Tables& t, const std::vector<idx_t>& chain) {
    for (size_t c = 0; c < t.chains.size(); c++)
        if (t.chains[c] == chain) return (int)c;
    return -1;
}

// Point DADE's globals at one walk, the way DADE-main/src/search_ivf.cpp sets
// them up at start-up: lmds and epsilon[1..D] from the files (epsilon[0] is a
// 1e10 placeholder so that epsilon[i] belongs to i dimensions), USE_PCA, then
// compute_cdf_lmd(). cdf_lmd is cleared first because compute_cdf_lmd appends.
inline void loadWalk(const Tables& t, size_t c, size_t deltaD) {
    dade::D = (unsigned)t.chainDims;
    dade::delta_d = (unsigned)deltaD;
    dade::lmds = t.lmdWalk[c];
    dade::epsilon.clear();
    dade::epsilon.push_back(1.0e10);
    for (float e : t.epsWalk[c]) dade::epsilon.push_back(e);
    dade::USE_PCA = true;
    dade::FIX_DIM = false;
    dade::cdf_lmd.clear();
    dade::compute_cdf_lmd();
}

// dade::compute_cdf_lmd for a list of eigenvalues (no epsilon needed).
inline std::vector<float> vendorCdf(const std::vector<float>& lmd) {
    dade::D = (unsigned)lmd.size();
    dade::lmds = lmd;
    dade::cdf_lmd.clear();
    dade::compute_cdf_lmd();
    return dade::cdf_lmd;
}

// The tests one worker makes on one block, with loadWalk() done for the
// block's chain. `before` = dims its predecessors in the chain summed. A test
// sits at every walked d that is a multiple of delta_d and at d == D, the
// points dade::dist_comp tests at, against r * dade::ratio(D, d).
inline std::vector<ads::Test> buildTests(size_t before, size_t sliceLen, size_t chainDims, size_t delta) {
    std::vector<ads::Test> tests;
    for (size_t g = before + 1; g <= before + sliceLen; g++) {
        if (g % delta == 0 || g == chainDims) {
            tests.push_back({g - before, dade::ratio((int)chainDims, (int)g)});
        }
    }
    return tests;
}

// Per-block tests for this worker. Aborts if a block's chain is not in the
// tables (the master builds them from the same SearchOrder).
inline std::vector<std::vector<ads::Test>> workerTests(const Tables& t, const SearchOrder& order,
                                                       const std::vector<int>& chainPos, size_t deltaD,
                                                       std::vector<int>& chainOfBlock) {
    size_t blockCount = order.searchedWorkerOrder.size();
    std::vector<std::vector<ads::Test>> tests(blockCount);
    chainOfBlock.assign(blockCount, -1);
    for (size_t b = 0; b < blockCount; b++) {
        chainOfBlock[b] = findChain(t, order.searchedWorkerOrder[b]);
        if (chainOfBlock[b] < 0) {
            fprintf(stderr, "--dade: block %zu has a chain the master did not build tables for\n", b);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    for (size_t c = 0; c < t.chains.size(); c++) {
        loadWalk(t, c, deltaD);
        for (size_t b = 0; b < blockCount; b++)
            if (chainOfBlock[b] == (int)c)
                tests[b] = buildTests((size_t)chainPos[b] * t.blockDim, t.blockDim, t.chainDims, deltaD);
    }
    return tests;
}

// ---- --dade-cross: PCA dims interleaved across the team's slices ----
// Harmony change, not in DADE. With --dade, worker r holds PCA dims
// [(r-1)B, rB), so a chain that starts at r > 1 first walks low-variance dims,
// where DADE's random-pair epsilon wrongly rejects near neighbours. With
// --dade-cross, worker r holds PCA dims r-1, r-1+T, r-1+2T, ... instead, so
// every slice -- and so the head of every chain -- holds high-variance dims.
// Done by permuting P's columns (and LMD the same way) before the rotation:
// physical dim j of every rotated vector is PCA dim perm[j]. Everything else
// (walks, cdf, epsilon by epsilonForWalk, tests, scan) is unchanged and works
// on the physical dims. Dims past T * B (d not divisible by T) keep their place.
inline std::vector<size_t> crossPerm(size_t d, size_t T) {
    size_t B = d / T;
    std::vector<size_t> perm(d);
    for (size_t r = 0; r < T; r++)
        for (size_t i = 0; i < B; i++) perm[r * B + i] = i * T + r;
    for (size_t j = T * B; j < d; j++) perm[j] = j;
    return perm;
}

// P is d x d row-major and rotates rows as x' = x P (ads::rotateRows), so
// permuting its columns gives (x P')_j = (x P)_{perm[j]}.
inline std::vector<float> permuteColumns(const std::vector<float>& P, size_t d, const std::vector<size_t>& perm) {
    std::vector<float> out(d * d);
    for (size_t i = 0; i < d; i++)
        for (size_t j = 0; j < d; j++) out[i * d + j] = P[i * d + perm[j]];
    return out;
}

inline std::vector<float> permuteVec(const std::vector<float>& v, const std::vector<size_t>& perm) {
    std::vector<float> out(perm.size());
    for (size_t j = 0; j < perm.size(); j++) out[j] = v[perm[j]];
    return out;
}

// Share of the total eigenvalue mass in the first n walked dims of a walk.
inline double headShare(const std::vector<float>& lmdWalk, size_t n) {
    double head = 0, tot = 0;
    for (size_t j = 0; j < lmdWalk.size(); j++) {
        tot += lmdWalk[j];
        if (j < n) head += lmdWalk[j];
    }
    return tot > 0 ? head / tot : 0;
}

// ---- master -> workers, once, right after the barrier before preSearch ----
inline void bcastTables(Tables& t, int rank) {
    unsigned long long head[4] = {t.T, t.blockDim, t.chainDims, t.chains.size()};
    MPI_Bcast(head, 4, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    size_t nc = head[3];
    if (rank != 0) {
        t.T = head[0];
        t.blockDim = head[1];
        t.chainDims = head[2];
        t.chains.assign(nc, std::vector<idx_t>(t.T));
        t.lmdWalk.assign(nc, std::vector<float>(t.chainDims));
        t.epsWalk.assign(nc, std::vector<float>(t.chainDims));
        t.epsFromFile.assign(nc, 0);
    }
    for (size_t c = 0; c < nc; c++) {
        MPI_Bcast(t.chains[c].data(), (int)t.T, MPI_INT64_T, 0, MPI_COMM_WORLD);
        MPI_Bcast(t.lmdWalk[c].data(), (int)t.chainDims, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(t.epsWalk[c].data(), (int)t.chainDims, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }
    MPI_Bcast(t.epsFromFile.data(), (int)nc, MPI_INT, 0, MPI_COMM_WORLD);
}

// ---- files ----
struct Fvecs {
    size_t rows = 0, dim = 0;
    std::vector<float> data;
};

// The format DADE's to_fvecs writes: per row an int32 length, then floats.
inline Fvecs readFvecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("--dade: cannot open " + path);
    Fvecs f;
    int32_t dim = 0;
    while (in.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
        if (dim <= 0 || (f.dim != 0 && (size_t)dim != f.dim)) throw std::runtime_error("--dade: bad row in " + path);
        f.dim = (size_t)dim;
        size_t at = f.data.size();
        f.data.resize(at + f.dim);
        if (!in.read(reinterpret_cast<char*>(f.data.data() + at), f.dim * sizeof(float)))
            throw std::runtime_error("--dade: truncated " + path);
        f.rows++;
    }
    return f;
}

// pairs.i32 from getEpsilon.py: np.random.randint(0, N, (2, N_s)) as int32,
// row 0 then row 1.
inline std::vector<int32_t> readPairs(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("--dade: cannot open " + path);
    size_t bytes = (size_t)in.tellg();
    std::vector<int32_t> p(bytes / sizeof(int32_t));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(p.data()), p.size() * sizeof(int32_t));
    if (p.empty() || p.size() % 2 != 0) throw std::runtime_error("--dade: bad pairs file " + path);
    return p;
}

// "{:.2f}" of the significance, as getEpsilon.py names E/<sig>.fvecs.
inline std::string epsilonFile(const std::string& dir, float ps) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.2f", ps);
    return dir + "/E/" + buf + ".fvecs";
}

// ---- getEpsilon.py's loop, for one walk ----
// x0[i], x1[i]: the i-th sampled pair, already rotated by P (full d-dim rows).
// walk: dims in visit order (chainDims of them). cdf: dade::compute_cdf_lmd
// over the eigenvalues in walk order (cdf[0] = 0, cdf[j] = first j).
// Returns EP[j] = epsilon for j+1 walked dims. Same arithmetic as the script:
//     sumP += (XP0[:, d] - XP1[:, d]) * (XP0[:, d] - XP1[:, d])     (float32 term, float64 sum)
//     DP_SQR[:, d] = sumP * CDF_LMD[D-1] / CDF_LMD[d]
//     EP = sort(DP_SQR / DT_SQR - 1, descending)[int(N_s * significance)]
// with DT_SQR = DP_SQR[:, D-1]. A pair at distance 0 gives 0/0 = NaN there,
// which a descending numpy sort puts first; `zeroPairs` counts them and the
// pick is shifted the same way (NaN itself is never returned: it would only be
// picked if more than N_s * significance pairs had distance 0).
inline std::vector<float> epsilonForWalk(const std::vector<const float*>& x0, const std::vector<const float*>& x1,
                                         const std::vector<size_t>& walk, const std::vector<float>& cdf,
                                         double significance, size_t* zeroPairs = nullptr) {
    size_t ns = x0.size(), D = walk.size();
    // (XP0[:, d] - XP1[:, d])^2 as float32, laid out dimension-major like the
    // script's column access; filled 64 pairs at a time so the rows stay in cache.
    std::vector<float> t2(D * ns);
    for (size_t i0 = 0; i0 < ns; i0 += 64) {
        size_t i1 = std::min(ns, i0 + 64);
        for (size_t j = 0; j < D; j++)
            for (size_t i = i0; i < i1; i++) {
                float t = x0[i][walk[j]] - x1[i][walk[j]];
                t2[j * ns + i] = t * t;
            }
    }
    std::vector<double> sumP(ns, 0.0), dt(ns, 0.0);
    for (size_t j = 0; j < D; j++)
        for (size_t i = 0; i < ns; i++) dt[i] += (double)t2[j * ns + i];
    for (size_t i = 0; i < ns; i++) dt[i] = dt[i] * (double)cdf[D] / (double)cdf[D];
    size_t zero = 0;
    for (size_t i = 0; i < ns; i++)
        if (dt[i] == 0) zero++;
    if (zeroPairs) *zeroPairs = zero;
    size_t pick = (size_t)(ns * significance);
    std::vector<float> ep(D, 0.0f);
    std::vector<double> r;
    r.reserve(ns);
    for (size_t j = 0; j < D; j++) {
        r.clear();
        for (size_t i = 0; i < ns; i++) {
            sumP[i] += (double)t2[j * ns + i];
            if (dt[i] != 0) r.push_back(sumP[i] * (double)cdf[D] / (double)cdf[j + 1] / dt[i] - 1.0);
        }
        if (pick < zero) {
            ep[j] = std::nanf("");
            continue;
        }
        size_t at = pick - zero;
        std::nth_element(r.begin(), r.begin() + at, r.end(), std::greater<double>());
        ep[j] = (float)r[at];
    }
    return ep;
}

}  // namespace dadeplug
}  // namespace harmony
