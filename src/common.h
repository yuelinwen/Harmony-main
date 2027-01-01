// ============================================================================
// common.h：所有文件都会用到的基本类型：距离类型、优化等级、编号类型。
// ============================================================================
#pragma once

// 没有定义 NDEBUG 时就打开 DEBUG。用 Release 编译会自动定义 NDEBUG，DEBUG 就是关的。
// 注意：DEBUG 打开时，utils.h 里的距离函数不做编译优化，会慢很多，所以测速度一定要用 Release 编译。
#ifndef NDEBUG
#define DEBUG  // 调试模式的开关
// #define CORRECTNESS_CHECK
#endif

// IF_STATS { ... }：只在需要统计信息时才执行大括号里的内容
#ifndef NSTATS
#define IF_STATS if (stats)
#else
#define IF_STATS if (false)
#endif

#include <inttypes.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace harmony {
// MetricType：距离类型
enum MetricType { METRIC_IP = 0,  // 内积，越大越相似
                  METRIC_L2 };  // 欧氏距离的平方，越小越相似

// OptLevel：优化等级。这是前作 Tribase 的三种剪枝，每种占一个二进制位，可以组合。
// Harmony 默认用 OPT_NONE，它自己的剪枝（部分距离超过阈值）和这里无关。
enum OptLevel {
    OPT_NONE = 0b000,  // 不优化
    OPT_TRIANGLE = 0b001,  // 三角不等式剪枝
    OPT_SUBNN_L2 = 0b010,  // 用 L2 邻居剪枝
    OPT_SUBNN_IP = 0b100,  // 用内积邻居剪枝
    OPT_TRI_SUBNN_L2 = 0b011,  // 三角 + L2 邻居
    OPT_TRI_SUBNN_IP = 0b101,  // 三角 + 内积邻居
    OPT_SUBNN_ONLY = 0b110,  // L2 邻居 + 内积邻居
    OPT_ALL = 0b111  // 全部都用
};

// EdgeDevice：是否模拟慢速设备。注意 ENABLED 的值是 0，DISABLED 的值是 1，和直觉相反
enum EdgeDevice {
    EDGEDEVIVE_ENABLED,  // 值是 0
    EDGEDEVIVE_DISABLED  // 值是 1
};

// 检查一个数字是不是合法的优化等级。opt：要检查的数字
inline bool isLegalOptLevel(int opt) {
    switch (opt) {
        case OPT_NONE:
        case OPT_TRIANGLE:
        case OPT_SUBNN_L2:
        case OPT_SUBNN_IP:
        case OPT_TRI_SUBNN_L2:
        case OPT_TRI_SUBNN_IP:
        case OPT_SUBNN_ONLY:
        case OPT_ALL:
            return true;
        default:
            return false;
    }
}

// 把文字变成优化等级，可以写数字（"0"~"7"）或名字（"OPT_NONE"）。str：要转换的文字
inline OptLevel str2OptLevel(const std::string& str) {
    try {
        int int_opt = std::stoi(str);  // 转成的数字
        if (!isLegalOptLevel(int_opt)) {
            throw std::invalid_argument("Invalid optimization level");
        }
        return static_cast<OptLevel>(int_opt);
    } catch (const std::invalid_argument& e) {
        // 不是合法的数字：接着按名字来找
        // pass
    }
    if (str == "OPT_NONE") {
        return OptLevel::OPT_NONE;
    } else if (str == "OPT_TRIANGLE") {
        return OptLevel::OPT_TRIANGLE;
    } else if (str == "OPT_SUBNN_L2") {
        return OptLevel::OPT_SUBNN_L2;
    } else if (str == "OPT_SUBNN_IP") {
        return OptLevel::OPT_SUBNN_IP;
    } else if (str == "OPT_TRI_SUBNN_L2") {
        return OptLevel::OPT_TRI_SUBNN_L2;
    } else if (str == "OPT_TRI_SUBNN_IP") {
        return OptLevel::OPT_TRI_SUBNN_IP;
    } else if (str == "OPT_SUBNN_ONLY") {
        return OptLevel::OPT_SUBNN_ONLY;
    } else if (str == "OPT_ALL") {
        return OptLevel::OPT_ALL;
    } else {
        throw std::runtime_error("Invalid optimization level");
    }
}

using idx_t = int64_t;  // idx_t：编号类型，用来表示向量编号、簇编号（-1 表示没有）
using result_t = std::pair<float, idx_t>;  // result_t：一个结果 =（距离，向量编号），目前没用到

}  // namespace tribase