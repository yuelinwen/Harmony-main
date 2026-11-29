#pragma once
// ADSampling (Gao & Long, SIGMOD'23) as an IVF+ plug-in for Harmony's group search.
// Added for the experiments; not part of the authors' Harmony code. Used only
// when the run is launched with --adsampling.
//
// What it replaces: the distance comparison (DCO) each worker makes on its
// slice. Baseline sums the whole slice and prunes if partial > r. Here the
// partial sum is tested at every global multiple of delta_d dimensions (and at
// D, the full chain), against r scaled by ratio(D, d), on randomly rotated
// vectors -- exactly ADSampling's dist_comp, cut at the workers' slice
// boundaries.

#include <mkl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <random>
#include <vector>

namespace harmony {
namespace ads {

// The hypothesis test rejects H0 (dis <= r) when partial >= r * ratio(D, d),
// with partial the squared distance over the first d of D rotated dimensions.
// Same expression as adsampling::ratio in ADSampling-main/src/adsampling.h,
// with epsilon0 passed in instead of read from a global.
inline float ratio(const int& D, const int& i, float epsilon0) {
    if (i == D) return 1.0;
    return 1.0 * i / D * (1.0 + epsilon0 / std::sqrt(i)) * (1.0 + epsilon0 / std::sqrt(i));
}

// One test inside a worker's slice: after summing the slice up to `end`
// (offset within the slice), compare against r * scale.
struct Test {
    size_t end;
    float scale;
};

// The tests one worker makes on one block. `before` is the number of
// dimensions its predecessors in this block's chain already summed
// (chainPos * sliceLen), chainDims is D for the whole chain. A test sits at
// every global d that is a multiple of delta, and at d == chainDims -- the
// same points ADSampling's dist_comp tests at when it walks the D dimensions
// in chain order. A slice with no such point inside it makes no test and
// forwards every candidate.
//
// cap (--ads_cap, off by default): use min(ratio, 1). ratio exceeds 1 late in
// the chain (e.g. D=128, d=96, eps0=2.1 gives 1.11), where r * ratio is looser
// than the exact test partial >= r that a partial sum always supports. With
// the cap, a test rejects iff ADSampling's test or that exact test does; since
// partial sums only grow and ADSampling's last test (d == D) is the exact one,
// every candidate gets the same verdict as without the cap -- only possibly at
// an earlier hop, i.e. with fewer dimensions summed.
inline float scaleAt(size_t chainDims, size_t d, float epsilon0, bool cap) {
    float s = ratio((int)chainDims, (int)d, epsilon0);
    return (cap && s > 1.0f) ? 1.0f : s;
}

inline std::vector<Test> buildTests(size_t before, size_t sliceLen, size_t chainDims, size_t delta,
                                    float epsilon0, bool cap = false) {
    std::vector<Test> tests;
    for (size_t g = before + 1; g <= before + sliceLen; g++) {
        if (g % delta == 0 || g == chainDims) {
            tests.push_back({g - before, scaleAt(chainDims, g, epsilon0, cap)});
        }
    }
    return tests;
}

// This worker's part of one DCO. `run` comes in as the partial sum the
// predecessors forwarded (0 at the chain head) and goes out as the partial sum
// over this slice too. Returns true when H0 is rejected, i.e. the candidate is
// judged farther than r and should be dropped. `dims` grows by the dimensions
// actually summed. distFn is the same per-chunk squared distance the baseline
// uses (calculatedEuclideanDistance).
template <typename DistFn>
inline bool scanSlice(float& run, const float* query, const float* codes, const std::vector<Test>& tests,
                      size_t sliceLen, float r, size_t& dims, DistFn distFn) {
    size_t at = 0;
    for (const Test& t : tests) {
        run += distFn(query + at, codes + at, t.end - at);
        dims += t.end - at;
        at = t.end;
        if (run >= r * t.scale) {
            return true;
        }
    }
    if (at < sliceLen) {  // the slice ends between two tests: sum the rest, no test
        run += distFn(query + at, codes + at, sliceLen - at);
        dims += sliceLen - at;
    }
    return false;
}

// ---- --adsampling-single ----
// Each worker splits its own slice into 4 parts and looks only at the first,
// d1 = sliceLen - 3 * floor(sliceLen / 4) dimensions (the remainder goes to
// d1). Its slice's distance is estimated by scaling that part up,
// (sliceLen / d1) * partial_d1, and added to the running sum. The rest of
// the slice is never summed. The running sum (an estimate from here on) is
// compared to r: >= r is pruned, otherwise forwarded. The chain tail does the
// same and puts the estimate into the heap.
inline size_t singleD1(size_t sliceLen) { return sliceLen - 3 * (sliceLen / 4); }

template <typename DistFn>
inline bool scanSliceSingle(float& run, const float* query, const float* codes, size_t sliceLen, float r,
                            size_t& dims, DistFn distFn) {
    const size_t d1 = singleD1(sliceLen);
    const float scale = (float)sliceLen / (float)d1;
    run += scale * distFn(query, codes, d1);
    dims += d1;
    return run >= r;
}

// Random orthogonal D x D matrix, row-major: Gaussian entries orthonormalised
// by Gram-Schmidt (twice, in double), the construction randomized.py uses
// (np.linalg.qr of a Gaussian). Deterministic for a given seed.
inline std::vector<float> randomOrthogonal(size_t D, unsigned seed) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> a(D * D);  // column j = a[j*D ... j*D+D)
    for (double& v : a) v = normal(gen);
    for (size_t j = 0; j < D; j++) {
        double* cj = a.data() + j * D;
        for (int pass = 0; pass < 2; pass++) {
            for (size_t i = 0; i < j; i++) {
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
    std::vector<float> P(D * D);  // P[row][col], columns orthonormal
    for (size_t row = 0; row < D; row++)
        for (size_t col = 0; col < D; col++) P[row * D + col] = (float)a[col * D + row];
    return P;
}

// X <- X * P for n row vectors of length D, in place (as np.dot(X, P) and
// Matrix::mul do in ADSampling-main).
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

// One --ads_check line from a worker (the master's lines come from ads_check.h).
inline void workerCheckLine(long long rank, const char* name, bool pass, const std::string& detail) {
    printf("CHECK %s %s node %lld: %s\n", name, pass ? "PASS" : "FAIL", rank, detail.c_str());
    fflush(stdout);
}

// Run settings, parsed from the same argv on every rank.
struct Config {
    float epsilon0 = 2.1f;
    size_t deltaD = 32;
    unsigned seed = 0;
    bool cap = false;
    bool single = false;  // --adsampling-single
    bool check = false;
};

}  // namespace ads
}  // namespace harmony
