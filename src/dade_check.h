#pragma once
// --dade_check: checks that the DADE path added to Harmony is correct.
// Read-only: nothing here changes a search result. Same line format as
// --ads_check:
//     CHECK <name> PASS|FAIL <details>
// plus INFO lines for facts that are reported, not judged (e.g. DADE's PCA
// does not sort its eigenvalues; we keep its order). Included from query.cpp
// only: through dade_plug.h it compiles vendor/dade.h.
// Added for the experiments; not part of the authors' Harmony code.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <random>
#include <vector>

#include "Index.h"
#include "ads_check.h"
#include "dade_plug.h"
#include "node.h"

namespace harmony {
namespace dadeplug {

using ads::checkLine;

inline void infoLine(const char* name, const std::string& detail) {
    printf("INFO %s %s\n", name, detail.c_str());
    fflush(stdout);
}

// -Ofast assumes finite math, so std::isfinite may fold to true: test the bits.
inline bool finiteBits(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    return (b & 0x7f800000u) != 0x7f800000u;
}

// base id -> its rotated row inside index.lists (every base vector is in one list)
inline std::vector<const float*> rowsById(const Index& index, size_t nb) {
    std::vector<const float*> byId(nb, nullptr);
    for (size_t c = 0; c < index.nlist; c++)
        for (size_t i = 0; i < index.lists[c].get_list_size(); i++) {
            size_t id = index.lists[c].get_candidate_id(i);
            if (id < nb) byId[id] = index.lists[c].get_candidate_codes(i);
        }
    return byId;
}

// ---- dade.files: shapes and values of what scripts/dade/ wrote ----
inline void checkFiles(const Fvecs& P, const Fvecs& L, const Fvecs& E, const std::vector<int32_t>& pairs,
                       size_t d, size_t nb, const std::string& dir, float ps) {
    bool shapes = P.rows == d && P.dim == d && L.rows == 1 && L.dim == d && E.rows == 1 && E.dim == d;
    size_t nonFinite = 0;
    for (const Fvecs* f : {&P, &L, &E})
        for (float x : f->data)
            if (!finiteBits(x)) nonFinite++;
    size_t badIds = 0;
    for (int32_t id : pairs)
        if (id < 0 || (size_t)id >= nb) badIds++;
    // A covariance has no negative eigenvalue, but pca.py computes it in float32,
    // so an eigenvalue near 0 can come out slightly below 0 (Tiny5M: -1.4 and
    // -0.36 of a total 2.5e6). Only a negative eigenvalue beyond 1e-6 of the
    // total is an error; the small ones are reported.
    double lsum = 0;
    for (float x : L.data) lsum += std::abs((double)x);
    size_t negLmd = 0, negTiny = 0;
    for (float x : L.data)
        if (x < 0) (-(double)x > 1e-6 * lsum ? negLmd : negTiny)++;
    checkLine("dade.files", shapes && nonFinite == 0 && badIds == 0 && negLmd == 0,
              std::format("{}: P {}x{}, LMD {}x{}, E(ps {:.2f}) {}x{}, d={}; non-finite {}, negative eigenvalues "
                          "beyond 1e-6 of the total {} (float32 rounding below that: {}), {} pairs with ids outside "
                          "[0,{}) {}",
                          dir, P.rows, P.dim, L.rows, L.dim, ps, E.rows, E.dim, d, nonFinite, negLmd, negTiny,
                          pairs.size() / 2, nb, badIds));
}

// ---- dade.pca.order (INFO): DADE's pca.py does not sort np.linalg.eig's output ----
inline void infoOrder(const std::vector<float>& lmd) {
    size_t D = lmd.size(), inv = 0;
    for (size_t i = 1; i < D; i++)
        if (lmd[i] > lmd[i - 1]) inv++;
    std::vector<float> s = lmd;
    std::sort(s.begin(), s.end(), std::greater<float>());
    double tot = 0, first = 0, firstSorted = 0;
    size_t k = std::max<size_t>(1, D / 10);
    for (size_t i = 0; i < D; i++) tot += lmd[i];
    for (size_t i = 0; i < k; i++) {
        first += lmd[i];
        firstSorted += s[i];
    }
    infoLine("dade.pca.order",
             std::format("kept as pca.py wrote it: adjacent inversions {}, variance in first 10% of dims {:.2f}% "
                         "(sorted would be {:.2f}%)",
                         inv, 100 * first / tot, 100 * firstSorted / tot));
}

// ---- dade.pca.lambda: P and LMD belong to this base ----
// pca.py centres the data and takes eig(x x^T), so eigenvalue i is the sum
// of squared deviations of the base along column i of P: N * var_i of the
// rotated base. Computed over the rotated vectors in index.lists.
inline void checkLambda(const Index& index, const std::vector<float>& lmd) {
    size_t D = index.d, n = 0;
    std::vector<double> sum(D, 0.0), sq(D, 0.0);
    for (size_t c = 0; c < index.nlist; c++)
        for (size_t i = 0; i < index.lists[c].get_list_size(); i++) {
            const float* x = index.lists[c].get_candidate_codes(i);
            for (size_t j = 0; j < D; j++) sum[j] += x[j];
            n++;
        }
    for (size_t j = 0; j < D; j++) sum[j] /= (double)n;
    for (size_t c = 0; c < index.nlist; c++)
        for (size_t i = 0; i < index.lists[c].get_list_size(); i++) {
            const float* x = index.lists[c].get_candidate_codes(i);
            for (size_t j = 0; j < D; j++) {
                double t = x[j] - sum[j];
                sq[j] += t * t;
            }
        }
    double err = 0, tot = 0, worstTop = 0;
    for (size_t j = 0; j < D; j++) {
        err += std::abs(sq[j] - lmd[j]);
        tot += lmd[j];
    }
    for (size_t j = 0; j < D; j++)
        if (lmd[j] > 1e-3 * tot) worstTop = std::max(worstTop, std::abs(sq[j] - lmd[j]) / lmd[j]);
    // pca.py computes the covariance x * x.T in float32 (as DADE does), so its
    // eigenvalues carry float32 accumulation error that grows with N: measured
    // against the float64 variances, sum error 4e-7 (SIFT), 1.6e-3 (GloVe, 2.2M)
    // and 5.4e-3 (Tiny5M, 5M), worst top dim 1.8e-2 (Tiny5M); LMD itself matches
    // the float32 computation to 2.1e-8 (GloVe) and 2.6e-8 (Tiny5M). Files of
    // another base miss by far more, so the bounds are 2e-2 and 5e-2.
    checkLine("dade.pca.lambda", err / tot < 2e-2 && worstTop < 5e-2,
              std::format("{} base vectors: sum|N*var_i - lambda_i| / sum lambda = {:.3e}, worst relative error on "
                          "dims holding >0.1% of the variance {:.3e}",
                          n, err / tot, worstTop));
}

// ---- dade.walk: the chains the tables were built for ----
inline void checkWalk(const Tables& t, const SearchOrder& order, size_t d) {
    size_t bad = 0;
    for (size_t c = 0; c < t.chains.size(); c++) {
        std::vector<idx_t> s = t.chains[c];
        std::sort(s.begin(), s.end());
        for (size_t i = 0; i < s.size(); i++)
            if (s[i] != (idx_t)(i + 1)) bad++;
        std::vector<size_t> w = walkDims(t.chains[c], t.blockDim);
        std::vector<size_t> ws = w;
        std::sort(ws.begin(), ws.end());
        for (size_t i = 0; i < ws.size(); i++)
            if (ws[i] != i) bad++;
    }
    size_t missing = 0;
    for (const auto& chain : order.searchedWorkerOrder)
        if (findChain(t, chain) < 0) missing++;
    std::string list;
    for (size_t c = 0; c < t.chains.size(); c++) {
        list += "[";
        for (size_t i = 0; i < t.chains[c].size(); i++) list += std::format("{}{}", i ? " " : "", t.chains[c][i]);
        list += t.epsFromFile[c] ? "]:E-file " : "]:ported ";
    }
    checkLine("dade.walk", bad == 0 && missing == 0 && t.chains.size() <= t.T,
              std::format("teamSize {}, blockDim {}, D(chain) {} of d {}; {} distinct chains {}; blocks without a "
                          "table {}; chains not a permutation {}",
                          t.T, t.blockDim, t.chainDims, d, t.chains.size(), list, missing, bad));
}

// ---- dade.eps.prefix: the ported loop reproduces getEpsilon.py ----
// Same sampled pairs (pairs.i32), natural walk, against E/<ps>.fvecs.
inline void checkEpsPrefix(const std::vector<float>& ported, const std::vector<float>& file, size_t zeroPairs) {
    double worst = 0;
    size_t worstAt = 0;
    for (size_t j = 0; j < file.size(); j++) {
        double e = std::abs((double)ported[j] - (double)file[j]);
        if (e > worst) {
            worst = e;
            worstAt = j + 1;
        }
    }
    checkLine("dade.eps.prefix", ported.size() == file.size() && worst < 1e-4,
              std::format("{} dims, max |eps(C++ port) - eps(getEpsilon.py)| = {:.3e} at d={}; zero-distance pairs {}",
                          file.size(), worst, worstAt, zeroPairs));
}

// ---- dade.eps.coverage and dade.unbiased, on held-out pairs ----
// For fresh uniformly drawn pairs and every chain, at each test point d < D:
//   coverage: the share of pairs with dis'^2/dis^2 - 1 > eps_d should be Ps
//             (that is how getEpsilon.py picks eps_d); also reported: the
//             share above the threshold dade.h tests with, (1 + eps_d)^2.
//   unbiased: mean(dis'^2) / mean(dis^2) should be 1 (Lemma 3: the partial
//             sum scaled by Lambda_D / Lambda_d is unbiased). The ratio of two
//             sample means has a sampling error (large on heavy-tailed data:
//             MSong walking low-variance dims first), so a point passes when
//             |ratio - 1| <= max(0.02, 4 standard errors), the standard error
//             by the delta method: sd(dis'^2 - ratio * dis^2) / sqrt(n) / mean(dis^2).
inline void checkHeldOut(const Tables& t, const std::vector<const float*>& byId, float ps, size_t deltaD) {
    std::mt19937_64 gen(4242);
    std::vector<size_t> ids;
    for (size_t i = 0; i < byId.size(); i++)
        if (byId[i]) ids.push_back(i);
    const size_t ns = 100000;
    std::vector<const float*> a(ns), b(ns);
    for (size_t i = 0; i < ns; i++) {
        a[i] = byId[ids[gen() % ids.size()]];
        b[i] = byId[ids[gen() % ids.size()]];
    }
    double worstCov = 0, sumCov = 0, sumSrc = 0, worstBias = 0, worstBiasSe = 0, worstZ = 0;
    size_t points = 0, biasBad = 0;
    for (size_t c = 0; c < t.chains.size(); c++) {
        std::vector<size_t> walk = walkDims(t.chains[c], t.blockDim);
        std::vector<float> cdf = vendorCdf(t.lmdWalk[c]);
        size_t D = walk.size();
        std::vector<size_t> pts;  // test points d < D (at D the test is exact)
        for (size_t g = deltaD; g < D; g += deltaD) pts.push_back(g);
        std::vector<size_t> over(pts.size(), 0), overSrc(pts.size(), 0);
        std::vector<double> sumDp(pts.size(), 0.0), sumDp2(pts.size(), 0.0), sumDpDt(pts.size(), 0.0);
        double sumDt = 0, sumDt2 = 0;
        size_t used = 0;
        std::vector<double> part(pts.size());
        for (size_t i = 0; i < ns; i++) {  // pair by pair: each row is read front to back
            double s = 0;
            size_t p = 0;
            for (size_t j = 0; j < D; j++) {
                double x = (double)a[i][walk[j]] - (double)b[i][walk[j]];
                s += x * x;
                if (p < pts.size() && j + 1 == pts[p]) part[p++] = s;
            }
            double dt = s;
            sumDt += dt;
            sumDt2 += dt * dt;
            for (size_t q = 0; q < pts.size(); q++) {
                double dp = part[q] * (double)cdf[D] / (double)cdf[pts[q]];
                sumDp[q] += dp;
                sumDp2[q] += dp * dp;
                sumDpDt[q] += dp * dt;
                if (dt == 0) continue;
                double eps = t.epsWalk[c][pts[q] - 1];
                if (dp / dt - 1.0 > eps) over[q]++;
                if (dp / dt > (1.0 + eps) * (1.0 + eps)) overSrc[q]++;
            }
            if (dt != 0) used++;
        }
        for (size_t q = 0; q < pts.size(); q++) {
            double cov = (double)over[q] / used, src = (double)overSrc[q] / used;
            worstCov = std::max(worstCov, std::abs(cov - ps));
            sumCov += cov;
            sumSrc += src;
            double n = (double)ns, mx = sumDt / n, my = sumDp[q] / n, R = sumDp[q] / sumDt;
            double vx = sumDt2 / n - mx * mx, vy = sumDp2[q] / n - my * my, cxy = sumDpDt[q] / n - my * mx;
            double se = std::sqrt(std::max(0.0, vy - 2 * R * cxy + R * R * vx) / n) / mx;
            double bias = std::abs(R - 1.0);
            if (bias > std::max(0.02, 4 * se)) biasBad++;
            if (bias > worstBias) {
                worstBias = bias;
                worstBiasSe = se;
            }
            if (se > 0) worstZ = std::max(worstZ, bias / se);
            points++;
        }
    }
    checkLine("dade.eps.coverage", points > 0 && worstCov <= 0.01,
              std::format("{} held-out pairs, {} test points over {} chains: share above (1+eps) mean {:.4f}, max "
                          "|share - Ps| {:.4f} (Ps {:.2f}); share above (1+eps)^2 as dade.h tests: mean {:.4f}",
                          ns, points, t.chains.size(), points ? sumCov / points : 0.0, worstCov, ps,
                          points ? sumSrc / points : 0.0));
    checkLine("dade.unbiased", points > 0 && biasBad == 0,
              std::format("{} held-out pairs, {} test points: max |mean(dis'^2)/mean(dis^2) - 1| = {:.4f} (standard "
                          "error there {:.4f}); largest |ratio - 1| / standard error {:.2f}; points beyond max(0.02, "
                          "4 standard errors) {}",
                          ns, points, worstBias, worstBiasSe, worstZ, biasBad));
}

// ---- dade.dco: Harmony's sliced DCO against DADE's dist_comp ----
// As ads.dco: for sampled (query, candidate) pairs and each block's chain the
// vector is laid out in walk order; DADE's dist_comp (vendor/dade.h, globals
// loaded for that chain) walks it front to back, Harmony's scanSlice hop by
// hop with the tables the workers build. Decisions must agree and an
// accepted candidate's distance must match; a disagreement is tolerated only
// where the partial sum ties r*ratio within 1e-5 at some test (-Ofast may sum
// in another order). Pairs on the natural chain are Harmony vs DADE's
// single-machine DCO exactly.
inline void checkDco(const Index& index, const float* query, size_t nq, size_t k, const float* resultDistances,
                     const Tables& t, size_t blockCount, size_t deltaD) {
    size_t D = index.d, B = t.blockDim, CD = t.chainDims;
    std::mt19937_64 gen(777);
    size_t pairs = 0, naturalPairs = 0, rejected = 0, mismatch = 0, borderline = 0, distBad = 0, estBad = 0;
    std::vector<float> qp(CD), xp(CD);
    size_t step = std::max<size_t>(1, nq / 64);
    for (size_t q = 0; q < nq; q += step) {
        float r = resultDistances[q * k + k - 1];
        if (!(r < 1e30f) || r <= 0) continue;
        const idx_t* probes = index.listidqueries.get() + q * index.nprobe;
        for (size_t b = 0; b < blockCount; b++) {
            const auto& chain = index.blockSearchOrder.searchedWorkerOrder[b];
            int c = findChain(t, chain);
            if (c < 0) continue;  // dade.walk reports it
            loadWalk(t, (size_t)c, deltaD);
            std::vector<std::vector<ads::Test>> hops(t.T);
            for (size_t p = 0; p < t.T; p++) hops[p] = buildTests(p * B, B, CD, deltaD);
            for (size_t p = 0; p < t.T; p++) std::copy_n(query + q * D + (chain[p] - 1) * B, B, qp.data() + p * B);
            for (int s = 0; s < 64; s++) {
                const IVF& list = index.lists[probes[gen() % index.nprobe]];
                if (list.get_list_size() == 0) continue;
                const float* x = list.get_candidate_codes(gen() % list.get_list_size());
                for (size_t p = 0; p < t.T; p++) std::copy_n(x + (chain[p] - 1) * B, B, xp.data() + p * B);
                float run = 0;
                size_t dims = 0;
                bool ours = false;
                for (size_t p = 0; p < t.T && !ours; p++)
                    ours = ads::scanSlice(run, qp.data() + p * B, xp.data() + p * B, hops[p], B, r, dims,
                                          calculatedEuclideanDistance);
                float ref = dade::dist_comp(r, xp.data(), qp.data());
                bool refRejected = std::signbit(ref);
                pairs++;
                if (isNatural(chain)) naturalPairs++;
                if (refRejected) rejected++;
                if (ours != refRejected) {
                    mismatch++;
                    double sum = 0, nearest = 1e300;
                    for (size_t g = 1; g <= CD; g++) {
                        double u = (double)xp[g - 1] - (double)qp[g - 1];
                        sum += u * u;
                        if (g % deltaD == 0 || g == CD) {
                            double thr = (double)r * dade::ratio((int)CD, (int)g);
                            nearest = std::min(nearest, std::abs(sum - thr) / thr);
                        }
                    }
                    if (nearest < 1e-5) borderline++;
                } else if (!ours) {
                    if (std::abs((double)run - (double)ref) > 1e-5 * std::max((double)ref, 1e-12)) distBad++;
                } else {
                    // rejected by both: dist_comp's estimate -res*cdf[D]/cdf[i] at the same i
                    double est = (double)run * dade::cdf_lmd[CD] / dade::cdf_lmd[dims];
                    if (std::abs(est + (double)ref) > 1e-4 * std::max(-(double)ref, 1e-12)) estBad++;
                }
            }
        }
    }
    checkLine("dade.dco", pairs > 0 && mismatch == borderline && distBad == 0 && estBad == 0,
              std::format("{} pairs ({} on the natural chain), rejected {:.1f}%, decision mismatches {} (borderline "
                          "ties {}), accepted-distance mismatches {}, rejected at a different d {}",
                          pairs, naturalPairs, pairs ? 100.0 * rejected / pairs : 0.0, mismatch, borderline, distBad,
                          estBad));
}

// ---- dade.vector.layout: --dade-vector runs DADE in its own order only ----
// Team size 1: one chain [1], walking all d dims 0..d-1, with getEpsilon.py's E file.
inline void checkVectorLayout(const Tables& t, size_t d) {
    bool ok = t.T == 1 && t.chainDims == d && t.chains.size() == 1 && t.chains[0].size() == 1 &&
              t.chains[0][0] == 1 && t.epsFromFile.size() == 1 && t.epsFromFile[0] == 1;
    checkLine("dade.vector.layout", ok,
              std::format("team size {}, {} chain(s), D(chain) {} of d {}, epsilon from the E file: {}", t.T,
                          t.chains.size(), t.chainDims, d, !t.epsFromFile.empty() && t.epsFromFile[0] == 1));
}

// ---- dade.cross.layout: --dade-cross permuted exactly P's columns and LMD ----
// perm is a permutation; slice r (0-based) position i holds PCA dim i*T + r;
// P' and LMD' are P and LMD with columns / entries moved by perm, bit for bit.
// (That the base rows and queries were rotated with this P' is dade.rotate.*;
// that the rows agree with perm is dade.eps.prefix, which walks PCA order
// through the permuted rows and must reproduce getEpsilon.py's E file.)
inline void checkCross(const std::vector<float>& P, const std::vector<float>& Pc, const std::vector<float>& L,
                       const std::vector<float>& Lc, const std::vector<size_t>& perm, size_t d, size_t T) {
    std::vector<size_t> s = perm;
    std::sort(s.begin(), s.end());
    bool isPerm = s.size() == d;
    for (size_t j = 0; isPerm && j < d; j++) isPerm = s[j] == j;
    size_t B = d / T, sliceBad = 0, pBad = 0, lBad = 0;
    for (size_t r = 0; r < T; r++)
        for (size_t i = 0; i < B; i++)
            if (perm[r * B + i] != i * T + r) sliceBad++;
    for (size_t j = T * B; j < d; j++)
        if (perm[j] != j) sliceBad++;
    for (size_t i = 0; i < d; i++)
        for (size_t j = 0; j < d; j++)
            if (std::memcmp(&Pc[i * d + j], &P[i * d + perm[j]], sizeof(float)) != 0) pBad++;
    for (size_t j = 0; j < d; j++)
        if (std::memcmp(&Lc[j], &L[perm[j]], sizeof(float)) != 0) lBad++;
    double tot = 0;
    for (float x : L) tot += x;
    std::string shares;
    for (size_t r = 0; r < T; r++) {
        double plain = 0, cross = 0;
        for (size_t i = 0; i < B; i++) {
            plain += L[r * B + i];
            cross += Lc[r * B + i];
        }
        shares += std::format("{}slice {}: {:.1f}% -> {:.1f}%", r ? ", " : "", r + 1, 100 * plain / tot,
                              100 * cross / tot);
    }
    checkLine("dade.cross.layout", isPerm && sliceBad == 0 && pBad == 0 && lBad == 0,
              std::format("d {}, team size {}: permutation {}, slice dims off the interleave {}, P entries not "
                          "moved bit-exactly {}, LMD entries not moved bit-exactly {}; variance per slice "
                          "(--dade -> --dade-cross): {}",
                          d, T, isPerm, sliceBad, pBad, lBad, shares));
}

// ---- dade.head (INFO): eigenvalue mass a chain has seen at its first test ----
// The quantity behind DADE's sensitivity to the walk: at the first test the
// partial distance is scaled by 1 / this share.
inline void infoHead(const Tables& t, size_t deltaD) {
    std::string s;
    for (size_t c = 0; c < t.chains.size(); c++) {
        s += c ? ", [" : "[";
        for (size_t i = 0; i < t.chains[c].size(); i++) s += std::format("{}{}", i ? " " : "", t.chains[c][i]);
        s += std::format("]: {:.2f}%", 100 * headShare(t.lmdWalk[c], deltaD));
    }
    infoLine("dade.head", std::format("share of the eigenvalue mass in the first {} walked dims: {}", deltaD, s));
}

// ---- worker side: chain positions, test tables, chain tail ----
inline void workerChecks(GroupWorker& w, const Tables& t, const std::vector<std::vector<ads::Test>>& tests,
                         const std::vector<int>& chainOfBlock, size_t deltaD) {
    size_t B = w.info.block_dim, CD = t.chainDims, blocks = w.info.blockCount;
    size_t posBad = 0, scaleBad = 0, tailBad = 0, testCount = 0;
    double worst = 0;
    for (size_t b = 0; b < blocks; b++) {
        const auto& chain = w.blockSearchOrder.searchedWorkerOrder[b];
        bool head = w.blockSearchOrder.getRecvPrevWorker(w.info.rankInsideTeam, b) == 0;
        bool tail = w.shouldSendHeap(b);
        size_t pos = (size_t)w.chainPos[b];
        if (chain[pos] != (idx_t)w.info.rankInsideTeam || head != (pos == 0) || tail != (pos == t.T - 1)) posBad++;
        const std::vector<float>& lmd = t.lmdWalk[chainOfBlock[b]];
        const std::vector<float>& eps = t.epsWalk[chainOfBlock[b]];
        std::vector<double> cum(CD + 1, 0.0);
        for (size_t j = 0; j < CD; j++) cum[j + 1] = cum[j] + lmd[j];
        size_t before = pos * B;
        size_t at = 0;
        for (const ads::Test& x : tests[b]) {
            size_t g = before + x.end;
            testCount++;
            if (x.end <= at || x.end > B || !(g % deltaD == 0 || g == CD)) scaleBad++;
            double expect = (g == CD) ? 1.0 : cum[g] / cum[CD] * (1.0 + eps[g - 1]) * (1.0 + eps[g - 1]);
            double rel = std::abs((double)x.scale - expect) / expect;
            worst = std::max(worst, rel);
            if (rel > 1e-4 || (g == CD && x.scale != 1.0f)) scaleBad++;
            at = x.end;
        }
        // every test point inside the slice is present
        size_t want = 0;
        for (size_t g = before + 1; g <= before + B; g++)
            if (g % deltaD == 0 || g == CD) want++;
        if (want != tests[b].size()) scaleBad++;
        if (tail && (tests[b].empty() || tests[b].back().end != B || tests[b].back().scale != 1.0f ||
                     before + B != CD)) {
            tailBad++;
        }
    }
    ads::workerCheckLine(w.rank, "dade.logic.chainpos", posBad == 0,
                         std::format("{} blocks, chainPos disagreeing with the chain or send/receive order {}", blocks,
                                     posBad));
    ads::workerCheckLine(w.rank, "dade.scale", scaleBad == 0,
                         std::format("{} tests over {} blocks: off a multiple of delta_d / D, missing, or scale != "
                                     "cdf[d]/cdf[D]*(1+eps_d)^2 (1 at D) recomputed in double: {}; worst relative "
                                     "difference {:.2e}",
                                     testCount, blocks, scaleBad, worst));
    ads::workerCheckLine(w.rank, "dade.logic.tail", tailBad == 0,
                         std::format("tail blocks not ending on the exact test (d == D, scale 1): {}", tailBad));
}

}  // namespace dadeplug
}  // namespace harmony
