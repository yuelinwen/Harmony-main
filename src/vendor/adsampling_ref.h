#pragma once
// Reference copy of ADSampling's DCO, from ADSampling-main/src/adsampling.h
// (Gao & Long, SIGMOD'23). Used ONLY by --ads_check to verify Harmony's
// ADSampling path against the original; the search never calls it.
//
// Changes from the original, none of them to the logic:
//   - D, epsilon0 and delta_d are parameters instead of globals;
//   - the COUNT_DIMENSION counters are dropped;
//   - wrapped in a namespace so it cannot clash with ads::ratio.
// The loop, the >= test and the return convention (-dis' for a rejected
// candidate, the exact distance otherwise) are verbatim.

#include <algorithm>
#include <cmath>

namespace adsampling_ref {

inline float ratio(const int& D, const int& i, float epsilon0) {
    if (i == D) return 1.0;
    return 1.0 * i / D * (1.0 + epsilon0 / std::sqrt(i)) * (1.0 + epsilon0 / std::sqrt(i));
}

inline float dist_comp(const float& dis, const void* data, const void* query, float res, int i, unsigned int D,
                       float epsilon0, unsigned int delta_d) {
    // If the algorithm starts a non-zero dimensionality (i.e., the case of IVF++), we conduct the hypothesis testing immediately.
    if (i && res >= dis * ratio(D, i, epsilon0)) {
        return -res * D / i;
    }
    float* q = (float*)query;
    float* d = (float*)data;

    while (i < (int)D) {
        // It continues to sample additional delta_d dimensions.
        int check = std::min(delta_d, D - i);
        i += check;
        for (int j = 1; j <= check; j++) {
            float t = *d - *q;
            d++;
            q++;
            res += t * t;
        }
        // Hypothesis tesing
        if (res >= dis * ratio(D, i, epsilon0)) {
            // If the null hypothesis is reject, we return the approximate distance.
            // We return -dis' to indicate that it's a negative object.
            return -res * D / i;
        }
    }
    // We return the exact distance when we have sampled all the dimensions.
    return res;
}

}  // namespace adsampling_ref
