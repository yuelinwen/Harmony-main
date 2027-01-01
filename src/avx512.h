// ============================================================================
// avx512.h：用 AVX-512 指令一次算 16 个浮点数。
// 目前没有被使用（utils.h 里的引入已注释掉）。
// ============================================================================
#pragma once

#include <immintrin.h>
#include <cmath>
#include <cstddef>

namespace harmony {
// Simplified 512-bit vector class, only handles floating-point numbers
// simd512f：一次装 16 个浮点数
class simd512f {
public:
    __m512 data;  // 16 个浮点数

    // 构造函数：全部填 0
    simd512f() : data(_mm512_setzero_ps()) {}

    // 构造函数：16 个都填成同一个数 val
    explicit simd512f(float val) : data(_mm512_set1_ps(val)) {}

    // 构造函数：从 ptr 开始读 16 个数
    explicit simd512f(const float* ptr) : data(_mm512_loadu_ps(ptr)) {}

    // Load unaligned data
    // 从 ptr 读入 16 个数
    void loadu(const float* ptr) {
        data = _mm512_loadu_ps(ptr);
    }

    // Store unaligned data
    // 把 16 个数写到 ptr
    void storeu(float* ptr) const {
        _mm512_storeu_ps(ptr, data);
    }

    // Calculate the squared difference between two vectors and accumulate
    // 算（自己 - other）的平方，再加上自己原来的值。other：另外 16 个数
    simd512f& accumulate_square_diff(const simd512f& other) {
        data = _mm512_fmadd_ps(_mm512_sub_ps(data, other.data), _mm512_sub_ps(data, other.data), data);
        return *this;
    }

    // Horizontal addition, sums all elements in the vector
    // 把 16 个数加在一起，返回总和
    float horizontal_sum() const {
        __m256 low = _mm512_castps512_ps256(data);  // 前 8 个
        __m256 high = _mm512_extractf32x8_ps(data, 1);  // 后 8 个
        __m256 sum256 = _mm256_add_ps(low, high);  // 两半相加，剩 8 个
        __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(sum256), _mm256_extractf128_ps(sum256, 1));  // 再对半相加，剩 4 个
        sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));  // 再对半相加，剩 2 个
        sum128 = _mm_add_ss(sum128, _mm_shuffle_ps(sum128, sum128, 0x55));  // 最后加成 1 个
        return _mm_cvtss_f32(sum128);
    }
};




} // namespace simple