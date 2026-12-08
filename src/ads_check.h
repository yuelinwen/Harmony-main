#pragma once
// --ads_check: master-side checks that the ADSampling path added to Harmony
// is correct. Read-only: nothing here changes a search result. Each check
// prints one line
//     CHECK <name> PASS|FAIL <details>
// so a run can be judged with `grep CHECK`. Worker-side checks (scale table,
// chain positions, forwarding, branch) print the same way from node.h/node.cpp.
// Added for the experiments; not part of the authors' Harmony code.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <random>
#include <set>
#include <vector>

#include "Index.h"
#include "adsampling.h"
#include "utils.h"
#include "vendor/adsampling_ref.h"

namespace harmony {
namespace ads {

inline void checkLine(const char* name, bool pass, const std::string& detail) {
    printf("CHECK %s %s %s\n", name, pass ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
}

// ---- ads.ratio: our ratio() against ADSampling's, for every d ----
inline void checkRatio(size_t D, float epsilon0) {
    size_t bad = 0;
    for (size_t i = 1; i <= D; i++) {
        if (ratio((int)D, (int)i, epsilon0) != adsampling_ref::ratio((int)D, (int)i, epsilon0)) bad++;
    }
    bool one = ratio((int)D, (int)D, epsilon0) == 1.0f;
    checkLine("ads.ratio", bad == 0 && one,
              std::format("D={} eps0={} mismatches={} ratio(D,D)==1:{}", D, epsilon0, bad, one));
}

// Squared L2 in double, the yardstick for the checks below.
inline double sqDist(const float* a, const float* b, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) {
        double t = (double)a[i] - (double)b[i];
        s += t * t;
    }
    return s;
}

// What ads.rotate compares against: taken before the rotation.
struct RotateSnapshot {
    std::vector<size_t> pairQuery;          // sampled (query, base vector) pairs
    std::vector<const float*> pairVector;   // base vector inside index.lists (rotated in place later)
    std::vector<double> pairDist;           // their squared distance before
    std::vector<size_t> probeQuery;         // sampled queries
    std::vector<std::vector<size_t>> probe; // their nearest centroids before
    size_t probeCount = 0;
};

inline std::vector<size_t> nearestCentroids(const Index& index, const float* q, size_t count) {
    std::vector<std::pair<double, size_t>> all(index.nlist);
    for (size_t c = 0; c < index.nlist; c++) all[c] = {sqDist(q, index.centroid_codes.get() + c * index.d, index.d), c};
    std::partial_sort(all.begin(), all.begin() + count, all.end());
    std::vector<size_t> ids(count);
    for (size_t i = 0; i < count; i++) ids[i] = all[i].second;
    return ids;
}

inline RotateSnapshot snapshotBeforeRotate(const Index& index, const float* query, size_t nq) {
    RotateSnapshot s;
    std::mt19937_64 gen(12345);
    std::vector<size_t> nonEmpty;
    for (size_t c = 0; c < index.nlist; c++)
        if (index.lists[c].get_list_size() > 0) nonEmpty.push_back(c);
    for (int i = 0; i < 1000; i++) {
        size_t q = gen() % nq;
        const IVF& list = index.lists[nonEmpty[gen() % nonEmpty.size()]];
        const float* v = list.get_candidate_codes(gen() % list.get_list_size());
        s.pairQuery.push_back(q);
        s.pairVector.push_back(v);
        s.pairDist.push_back(sqDist(query + q * index.d, v, index.d));
    }
    s.probeCount = std::min<size_t>(16, index.nlist);
    for (int i = 0; i < 100; i++) {
        size_t q = gen() % nq;
        s.probeQuery.push_back(q);
        s.probe.push_back(nearestCentroids(index, query + q * index.d, s.probeCount));
    }
    return s;
}

// ---- ads.rotate: P orthogonal, distances kept, nearest clusters kept ----
inline void checkRotate(const Index& index, const float* query, const RotateSnapshot& s,
                        const std::vector<float>& P, const std::string& prefix = "ads") {
    size_t D = index.d;
    double orth = 0;  // max |P^T P - I|
    for (size_t i = 0; i < D; i++)
        for (size_t j = i; j < D; j++) {
            double dot = 0;
            for (size_t t = 0; t < D; t++) dot += (double)P[t * D + i] * P[t * D + j];
            orth = std::max(orth, std::abs(dot - (i == j ? 1.0 : 0.0)));
        }
    checkLine((prefix + ".rotate.orth").c_str(), orth < 1e-5, std::format("max|P^T P - I|={:.3e}", orth));

    double worst = 0;
    for (size_t i = 0; i < s.pairQuery.size(); i++) {
        double after = sqDist(query + s.pairQuery[i] * D, s.pairVector[i], D);
        double rel = std::abs(after - s.pairDist[i]) / std::max(s.pairDist[i], 1e-12);
        worst = std::max(worst, rel);
    }
    checkLine((prefix + ".rotate.dist").c_str(), worst < 1e-5,
              std::format("{} query/base pairs, max relative change={:.3e}", s.pairQuery.size(), worst));

    size_t changed = 0;
    for (size_t i = 0; i < s.probeQuery.size(); i++) {
        auto after = nearestCentroids(index, query + s.probeQuery[i] * D, s.probeCount);
        std::set<size_t> a(after.begin(), after.end()), b(s.probe[i].begin(), s.probe[i].end());
        if (a != b) changed++;
    }
    checkLine((prefix + ".rotate.probe").c_str(), changed == 0,
              std::format("{} queries, nearest {} clusters changed for {}", s.probeQuery.size(), s.probeCount,
                          changed));
}

// ---- ads.dco: Harmony's sliced DCO against ADSampling's dist_comp ----
// For sampled (query, candidate) pairs and each block's chain order, the
// vector is laid out in the order the chain visits the slices; the reference
// dist_comp walks it front to back, Harmony's scanSlice walks it slice by
// slice with the per-block test tables the workers build. Decisions must
// agree, and an accepted candidate's distance must match. -Ofast may sum in a
// different order, so a disagreement is tolerated only where the partial sum
// sits within 1e-5 of r*ratio at some test (a tie in exact arithmetic).
inline void checkDco(const Index& index, const float* query, size_t nq, size_t k, const float* resultDistances,
                     size_t teamSize, size_t blockCount, const Config& cfg) {
    size_t D = index.d;
    size_t blockDim = D / teamSize;
    size_t chainDims = teamSize * blockDim;
    std::mt19937_64 gen(777);
    size_t pairs = 0, rejected = 0, mismatch = 0, borderline = 0, distBad = 0;
    // --ads_cap: the capped walk must give the uncapped verdict, never sum more
    size_t capVerdictBad = 0, capMoreDims = 0, capEarlier = 0;
    std::vector<float> qp(chainDims), xp(chainDims);
    size_t step = std::max<size_t>(1, nq / 64);
    for (size_t q = 0; q < nq; q += step) {
        float r = resultDistances[q * k + k - 1];  // the final k-th distance: a realistic threshold
        if (!(r < 1e30f) || r <= 0) continue;  // unfilled heap slot; -Ofast folds isfinite
        const idx_t* probes = index.listidqueries.get() + q * index.nprobe;
        for (size_t b = 0; b < blockCount; b++) {
            const auto& order = index.blockSearchOrder.searchedWorkerOrder[b];
            for (size_t p = 0; p < teamSize; p++) {
                size_t slice = order[p] - 1;
                std::copy_n(query + q * D + slice * blockDim, blockDim, qp.data() + p * blockDim);
            }
            for (int c = 0; c < 64; c++) {
                const IVF& list = index.lists[probes[gen() % index.nprobe]];
                if (list.get_list_size() == 0) continue;
                const float* x = list.get_candidate_codes(gen() % list.get_list_size());
                for (size_t p = 0; p < teamSize; p++) {
                    size_t slice = order[p] - 1;
                    std::copy_n(x + slice * blockDim, blockDim, xp.data() + p * blockDim);
                }
                // Harmony: hop by hop, as the workers do.
                float run = 0;
                size_t dims = 0;
                bool ours = false;
                for (size_t p = 0; p < teamSize && !ours; p++) {
                    auto tests = buildTests(p * blockDim, blockDim, chainDims, cfg.deltaD, cfg.epsilon0, cfg.cap);
                    ours = scanSlice(run, qp.data() + p * blockDim, xp.data() + p * blockDim, tests, blockDim, r,
                                     dims, calculatedEuclideanDistance);
                }
                if (cfg.cap) {
                    float run0 = 0;
                    size_t dims0 = 0;
                    bool uncapped = false;
                    for (size_t p = 0; p < teamSize && !uncapped; p++) {
                        auto tests = buildTests(p * blockDim, blockDim, chainDims, cfg.deltaD, cfg.epsilon0, false);
                        uncapped = scanSlice(run0, qp.data() + p * blockDim, xp.data() + p * blockDim, tests,
                                             blockDim, r, dims0, calculatedEuclideanDistance);
                    }
                    if (uncapped != ours) capVerdictBad++;
                    if (dims > dims0) capMoreDims++;
                    if (dims < dims0) capEarlier++;
                }
                // Reference: ADSampling's dist_comp over the same D dimensions.
                float ref = adsampling_ref::dist_comp(r, xp.data(), qp.data(), 0, 0, (unsigned)chainDims,
                                                      cfg.epsilon0, (unsigned)cfg.deltaD);
                bool refRejected = ref < 0 || std::signbit(ref);
                pairs++;
                if (refRejected) rejected++;
                if (ours != refRejected) {
                    mismatch++;
                    // borderline: some test point where the exact partial sum ties r*ratio
                    double s = 0, nearest = 1e300;
                    for (size_t g = 1; g <= chainDims; g++) {
                        double t = (double)xp[g - 1] - (double)qp[g - 1];
                        s += t * t;
                        if (g % cfg.deltaD == 0 || g == chainDims) {
                            double thr = (double)r * ratio((int)chainDims, (int)g, cfg.epsilon0);
                            nearest = std::min(nearest, std::abs(s - thr) / thr);
                        }
                    }
                    if (nearest < 1e-5) borderline++;
                } else if (!ours) {
                    if (std::abs((double)run - (double)ref) > 1e-5 * std::max((double)ref, 1e-12)) distBad++;
                }
            }
        }
    }
    checkLine("ads.dco", pairs > 0 && mismatch == borderline && distBad == 0,
              std::format("{} pairs, rejected {:.1f}%, decision mismatches {} (borderline ties {}), "
                          "accepted-distance mismatches {}",
                          pairs, pairs ? 100.0 * rejected / pairs : 0.0, mismatch, borderline, distBad));
    if (cfg.cap) {
        checkLine("ads.cap", pairs > 0 && capVerdictBad == 0 && capMoreDims == 0,
                  std::format("{} pairs, verdict differs from uncapped {}, summed more dims than uncapped {}, "
                              "rejected earlier (saved work) {}",
                              pairs, capVerdictBad, capMoreDims, capEarlier));
    }
}

// ---- ads.logic.result: the chain's sums are the exact rotated distances ----
inline void checkResult(const Index& index, const float* query, size_t nq, size_t k, const float* distances,
                        const idx_t* labels, size_t teamSize, const std::string& prefix = "ads") {
    size_t D = index.d;
    size_t chainDims = teamSize * (D / teamSize);
    size_t maxId = 0;
    for (size_t c = 0; c < index.nlist; c++)
        for (size_t i = 0; i < index.lists[c].get_list_size(); i++)
            maxId = std::max(maxId, index.lists[c].get_candidate_id(i));
    std::vector<const float*> byId(maxId + 1, nullptr);
    for (size_t c = 0; c < index.nlist; c++)
        for (size_t i = 0; i < index.lists[c].get_list_size(); i++)
            byId[index.lists[c].get_candidate_id(i)] = index.lists[c].get_candidate_codes(i);
    size_t checked = 0, bad = 0;
    double worst = 0;
    for (size_t q = 0; q < nq; q++)
        for (size_t j = 0; j < k; j++) {
            idx_t id = labels[q * k + j];
            if (id < 0 || (size_t)id > maxId || byId[id] == nullptr) continue;
            double exact = sqDist(query + q * D, byId[id], chainDims);
            double rel = std::abs(exact - distances[q * k + j]) / std::max(exact, 1e-12);
            worst = std::max(worst, rel);
            if (rel > 1e-4) bad++;
            checked++;
        }
    checkLine((prefix + ".logic.result").c_str(), checked > 0 && bad == 0,
              std::format("{} results, distance off by >1e-4: {}, worst relative error={:.3e}", checked, bad, worst));
}

// ---- --adsampling-single ----
// Independent double-precision reference of the single-look rule: walking
// the chain, each hop adds (B/d1) * (squared distance over the first d1
// dimensions of its slice) and the candidate is dropped once the total
// reaches r. Order of slices follows the block's chain.
inline double singleRefSlice(const float* q, const float* x, size_t blockDim) {
    size_t d1 = singleD1(blockDim);
    return (double)blockDim / (double)d1 * sqDist(q, x, d1);
}

// ads.single.dco: the worker's scanSliceSingle against that reference.
inline void checkDcoSingle(const Index& index, const float* query, size_t nq, size_t k,
                           const float* resultDistances, size_t teamSize, size_t blockCount) {
    size_t D = index.d;
    size_t blockDim = D / teamSize;
    std::mt19937_64 gen(777);
    size_t pairs = 0, rejected = 0, mismatch = 0, borderline = 0, distBad = 0, dimsBad = 0;
    size_t step = std::max<size_t>(1, nq / 64);
    for (size_t q = 0; q < nq; q += step) {
        float r = resultDistances[q * k + k - 1];
        if (!(r < 1e30f) || r <= 0) continue;
        const idx_t* probes = index.listidqueries.get() + q * index.nprobe;
        for (size_t b = 0; b < blockCount; b++) {
            const auto& order = index.blockSearchOrder.searchedWorkerOrder[b];
            for (int c = 0; c < 64; c++) {
                const IVF& list = index.lists[probes[gen() % index.nprobe]];
                if (list.get_list_size() == 0) continue;
                const float* x = list.get_candidate_codes(gen() % list.get_list_size());
                const float* qv = query + q * D;
                float run = 0;
                size_t dims = 0, hops = 0;
                bool ours = false;
                for (size_t p = 0; p < teamSize && !ours; p++) {
                    size_t off = (order[p] - 1) * blockDim;
                    ours = scanSliceSingle(run, qv + off, x + off, blockDim, r, dims, calculatedEuclideanDistance);
                    hops++;
                }
                double est = 0, nearest = 1e300;
                bool ref = false;
                size_t refHops = 0;
                for (size_t p = 0; p < teamSize && !ref; p++) {
                    size_t off = (order[p] - 1) * blockDim;
                    est += singleRefSlice(qv + off, x + off, blockDim);
                    nearest = std::min(nearest, std::abs(est - r) / r);
                    ref = est >= r;
                    refHops++;
                }
                pairs++;
                if (ref) rejected++;
                if (ours != ref) {
                    mismatch++;
                    if (nearest < 1e-5) borderline++;
                } else {
                    if (!ours && std::abs((double)run - est) > 1e-5 * std::max(est, 1e-12)) distBad++;
                    if (dims != refHops * singleD1(blockDim)) dimsBad++;  // exactly d1 per hop visited
                }
            }
        }
    }
    checkLine("ads.single.dco", pairs > 0 && mismatch == borderline && distBad == 0 && dimsBad == 0,
              std::format("{} pairs, rejected {:.1f}%, decision mismatches {} (borderline ties {}), "
                          "accepted-estimate mismatches {}, dims != d1 per hop {}",
                          pairs, pairs ? 100.0 * rejected / pairs : 0.0, mismatch, borderline, distBad, dimsBad));
}

// ads.single.result: every returned distance is the single-look estimate
// summed over all slices (no exact distance anywhere in this variant).
inline void checkResultSingle(const Index& index, const float* query, size_t nq, size_t k, const float* distances,
                              const idx_t* labels, size_t teamSize) {
    size_t D = index.d;
    size_t blockDim = D / teamSize;
    size_t maxId = 0;
    for (size_t c = 0; c < index.nlist; c++)
        for (size_t i = 0; i < index.lists[c].get_list_size(); i++)
            maxId = std::max(maxId, index.lists[c].get_candidate_id(i));
    std::vector<const float*> byId(maxId + 1, nullptr);
    for (size_t c = 0; c < index.nlist; c++)
        for (size_t i = 0; i < index.lists[c].get_list_size(); i++)
            byId[index.lists[c].get_candidate_id(i)] = index.lists[c].get_candidate_codes(i);
    size_t checked = 0, bad = 0;
    double worst = 0;
    for (size_t q = 0; q < nq; q++)
        for (size_t j = 0; j < k; j++) {
            idx_t id = labels[q * k + j];
            if (id < 0 || (size_t)id > maxId || byId[id] == nullptr) continue;
            double est = 0;
            for (size_t s = 0; s < teamSize; s++)
                est += singleRefSlice(query + q * D + s * blockDim, byId[id] + s * blockDim, blockDim);
            double rel = std::abs(est - distances[q * k + j]) / std::max(est, 1e-12);
            worst = std::max(worst, rel);
            if (rel > 1e-4) bad++;
            checked++;
        }
    checkLine("ads.single.result", checked > 0 && bad == 0,
              std::format("{} results, off the single-look estimate by >1e-4: {}, worst relative error={:.3e}",
                          checked, bad, worst));
}

// FNV-1a over a float buffer: rotate_once compares the query buffer against
// the one right after rotation.
inline unsigned long long checksum(const float* x, size_t n) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(x);
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < n * sizeof(float); i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace ads
}  // namespace harmony
