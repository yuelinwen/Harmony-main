// ============================================================================
// platform_macros.h：不同编译器写法不同的地方，统一成同一个名字（从 faiss 学来的写法）。
// 目前这些宏没有被其他文件使用。
// ============================================================================
#pragma once

// basic int types and size_t
#include <cstdint>
#include <cstdio>

// TRIBASE_DEPRECATED(msg)：标记一个函数已经过时，用到时编译器会警告
#if defined(__GNUC__) || defined(__clang__)
#define TRIBASE_DEPRECATED(msg) __attribute__((deprecated(msg)))
#else
#define TRIBASE_DEPRECATED(msg)
#endif // GCC or Clang

// 自定义的宏来控制浮点运算的精度和优化行为
    // 下面三个宏：允许编译器为了速度牺牲一点浮点精度
    //   TRIBASE_IMPRECISE_LOOP：放在循环前面
    //   TRIBASE_IMPRECISE_FUNCTION_BEGIN / END：放在函数的前后
    // ---- 微软编译器 ----
#if defined(_MSC_VER)
#define TRIBASE_IMPRECISE_LOOP
#define TRIBASE_IMPRECISE_FUNCTION_BEGIN \
    __pragma(float_control(precise, off, push))
#define TRIBASE_IMPRECISE_FUNCTION_END __pragma(float_control(pop))
    // ---- Clang 编译器 ----
#elif defined(__clang__)
#define TRIBASE_IMPRECISE_LOOP \
    _Pragma("clang loop vectorize(enable) interleave(enable)")

#if defined(__x86_64__) && (defined(__clang_major__) && (__clang_major__ > 10))
#define TRIBASE_IMPRECISE_FUNCTION_BEGIN \
    _Pragma("float_control(precise, off, push)")
#define TRIBASE_IMPRECISE_FUNCTION_END _Pragma("float_control(pop)")
#else
#define TRIBASE_IMPRECISE_FUNCTION_BEGIN
#define TRIBASE_IMPRECISE_FUNCTION_END
#endif
    // ---- GCC 编译器 ----
#elif defined(__GNUC__)
#define TRIBASE_IMPRECISE_LOOP
#define TRIBASE_IMPRECISE_FUNCTION_BEGIN \
    _Pragma("GCC push_options") \
    _Pragma("GCC optimize (\"unroll-loops,associative-math,no-signed-zeros\")")
#define TRIBASE_IMPRECISE_FUNCTION_END \
    _Pragma("GCC pop_options")
// ---- 其他编译器：什么都不做 ----
#else
#define TRIBASE_IMPRECISE_LOOP
#define TRIBASE_IMPRECISE_FUNCTION_BEGIN
#define TRIBASE_IMPRECISE_FUNCTION_END
#endif