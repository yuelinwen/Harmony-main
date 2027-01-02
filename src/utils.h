// ============================================================================
// utils.h：各种小工具，分成 6 类：
//   1. 终端颜色、写 CSV
//   2. 切维度、打印向量
//   3. 读数据文件（.fvecs / .bvecs / .txt）
//   4. 计时器
//   5. 算距离（最常用：calculatedEuclideanDistance）
//   6. 读写结果、算召回率、制造不均衡任务
// ============================================================================
#pragma once

#include <mkl.h>
// #include <mkl_cblas.h>
#include <immintrin.h>  
#include <algorithm>    
#include <cassert>
#include <chrono>
#include <cmath>
#include <eigen3/Eigen/Dense>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>
// #include "avx512.h"
#include "common.h"
#include "faiss/faiss/utils/distances.h"
#include "platform_macros.h"
#include <random>
#include <cmath>

namespace harmony {
    // ---------- 1. 终端颜色、写 CSV ----------
    // 在终端里打印彩色文字用。作者的英文注释都写成 Blue，实际颜色看右边
    const std::string BLUE = "\033[1;34m"; // Blue text  // 蓝色
    const std::string YELLOW = "\033[1;33m"; // Blue text  // 黄色
    const std::string GREEN = "\033[1;32m"; // Blue text  // 绿色
    const std::string CRAN = "\033[1;36m"; // Blue text  // 青色
    const std::string MAG = "\033[1;35m"; // Blue text  // 紫色
    const std::string RED = "\033[1;31m"; // Blue text  // 红色
    const std::string RESET = "\033[0m"; // Reset color  // 恢复成默认颜色


// void copyPartialVector(const float* const src, float* dest, size_t id_start, size_t ) {

// }

// CsvWriter：写 CSV 文件。用法：writer << 值1 << 值2 << std::endl;
class CsvWriter {
private:
    std::ofstream file_;  // 打开的文件
    std::string filename_;  // 文件名
    std::vector<std::string> headers_;  // 表头（每一列的名字）
    bool hasData_ = false;  // 这一行是否已经写过数据，决定前面要不要加逗号
    bool isAppend_ = false;  // 是否接着旧文件写
    bool echo_ = false;  // 是否同时打印到屏幕

public:
    CsvWriter() = default;  // 空的构造函数
    // 构造函数（没有表头）。filename：文件名；isAppend：是否接着写；echo：是否同时打印
    CsvWriter(const std::string& filename, bool isAppend = true, bool echo = true)
        : filename_(filename), isAppend_(isAppend), echo_(echo) {
        if (isAppend && std::filesystem::exists(filename)) {
            file_.open(filename, std::ios::app);
        } else {
            file_.open(filename);
        }
        if (!file_.is_open()) {
            throw std::runtime_error("Failed to open file: " + filename);
        }
    }
    // 构造函数（有表头）。headers：表头；文件已存在而且接着写时，不会再写一次表头
    CsvWriter(const std::string& filename, const std::vector<std::string>& headers, bool isAppend = true,
              bool echo = true)
        : filename_(filename), headers_(headers), isAppend_(isAppend), echo_(echo) {
        if (isAppend && std::filesystem::exists(filename)) {
            file_.open(filename, std::ios::app);
            if (!file_.is_open()) {
                throw std::runtime_error("Failed to open file: " + filename);
            }
        } else {
            file_.open(filename);
            if (!file_.is_open()) {
                throw std::runtime_error("Failed to open file: " + filename);
            }
            for (size_t i = 0; i < headers.size(); ++i) {
                file_ << headers[i];
                if (i < headers.size() - 1) {
                    file_ << ",";
                }
            }
            file_ << std::endl;
        }
    }
    // 不允许复制
    CsvWriter(const CsvWriter&) = delete;
    CsvWriter& operator=(const CsvWriter&) = delete;
    // 析构函数：关闭文件
    ~CsvWriter() { file_.close(); }
    // 写表头。headers：每一列的名字
    void setHeader(const std::vector<std::string>& headers) {
        headers_ = headers;
        for (size_t i = 0; i < headers.size(); ++i) {
            file_ << headers[i];
            if (i < headers.size() - 1) {
                file_ << ",";
            }
        }
        file_ << std::endl;
    }
    // 取出打开的文件
    std::ofstream& getFile() { return file_; }
    // 写一个值，自动加逗号；小数会写出足够多的位数。value：要写的值
    template <typename T>
    CsvWriter& operator<<(const T& value) {
        if (file_) {
            if (hasData_) {
                file_ << ",";
                if (echo_) {
                    std::cout << ",";
                }
            } else {
                if (echo_) {
                    std::cout << filename_ << ":\t";
                }
            }
            if constexpr (std::is_floating_point<T>::value) {
                file_ << std::fixed << std::setprecision(std::numeric_limits<T>::digits10 + 1) << value;
                if (echo_) {
                    std::cout << std::fixed << std::setprecision(std::numeric_limits<T>::digits10 + 1) << value;
                }
            } else {
                file_ << value;
                if (echo_) {
                    std::cout << value;
                }
            }
            hasData_ = true;  
        }
        return *this;
    }
    // 处理 std::endl：换行，开始新的一行。manip：传进来的 std::endl
    CsvWriter& operator<<(std::ostream& (*manip)(std::ostream&)) {
        if (manip == static_cast<std::ostream& (*)(std::ostream&)>(std::endl)) {
            if (file_ && hasData_) {
                file_ << std::endl;
                hasData_ = false;  
                if (echo_) {
                    std::cout << std::endl;
                }
            }
        }
        return *this;
    }
};
// ---------- 2. 切维度、打印向量 ----------
// 从 n 个完整向量里，只取一段维度。worker 切维度用的就是它。
//   from：完整的向量；to：放结果的地方；dFrom：完整的维度；dTo：取几维；offset：从第几维开始；n：几个向量
// 例：dFrom = 960，dTo = 240，offset = 240 → 取第 241~480 维
template <typename T>
inline void copy_n_partial_vector(const T* from, T* to, size_t dFrom, size_t dTo, size_t offset, size_t n) {
    for (size_t vectorIndex = 0; vectorIndex < n; vectorIndex++) {  // 第几个向量
        std::copy_n(from + vectorIndex * dFrom + offset, dTo, to + vectorIndex * dTo);
    }
}

// 两个数组逐个相加（目前没被调用）。src1、src2：输入；dest：输出；n：几个数
template <typename T>
inline void add_n(const T* src1, const T* src2, T* dest, size_t n) {
    size_t nt = omp_get_max_threads();  // 线程数
#pragma omp parallel for num_threads(nt)
    for (size_t i = 0; i < n; i++) {
        dest[i] = src1[i] + src2[i];
    }
}
// 两个向量只要有一处不同就返回 true（目前没被调用）。v1、v2：两个向量；d：维度
template <typename T>
inline bool diffVector(const T* const v1, const T* const v2, size_t d) {
    using namespace std;
    for (size_t i = 0; i < d; i++) {
        if (v1[i] != v2[i]) {
            return true;
        }
    }
    return false;
}
// 打印一个向量，调试用。v：向量；color：颜色；str：前面加的文字
template <typename T>
inline void printVector(std::vector<T>& v, std::string color, std::string str = "") {
    using namespace std;
    std::cout << color << str << "[";
    for (size_t i = 0; i < v.size(); i++) {
        cout << v[i] << " ";
    }
    cout << "]";
    cout << endl;
    cout << RESET;
}
// 同上，只是用指针。from：向量；d：打印几个数
template <typename T>
inline void printVector(const T* const from, size_t d, std::string color, std::string str = "") {
    using namespace std;
    std::cout << color << str << "[";
    for (size_t i = 0; i < d; i++) {
        cout << from[i] << " ";
    }
    cout << "]";
    cout << endl;
    cout << RESET;
}
// ---------- 3. 读数据文件 ----------
// .fvecs 格式：每个向量 = 4 字节的维度 d + d 个 float。
// 这个函数只读大小，不读数据。filePath：文件路径；返回（向量数，维度）
inline std::pair<size_t, int> loadFvecsInfo(const std::string& filePath) {
    std::ifstream file(filePath, std::ios::binary);  // 打开的文件
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    int d;  // 维度
    file.read(reinterpret_cast<char*>(&d), sizeof(int));

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();  // 文件大小（字节）
    size_t n = fileSize / (4 + d * 4);    // 向量数 = 文件大小 ÷ 每个向量的大小

    return {n, d};
}

// 读 .fvecs 文件。filePath：文件路径；bounds：读第几个到第几个（从 1 开始，第二个填 0 表示读到最后）
// 返回（向量数据，向量数，维度）
inline std::tuple<std::unique_ptr<float[]>, size_t, int> loadFvecs(const std::string& filePath,
                                                                   std::pair<int, int> bounds = {1, 0}) {
    std::ifstream file(filePath, std::ios::binary);  // 打开的文件
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    int d;  // 维度
    file.read(reinterpret_cast<char*>(&d), sizeof(int));

    int vecSizeof = 4 + d * 4;  // int + d * float  // 每个向量占几个字节

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();  // 文件大小
    size_t bmax = fileSize / vecSizeof;  // 文件里一共几个向量

    size_t a = bounds.first;  // 从第几个开始读
    size_t b = (bounds.second == 0) ? bmax : bounds.second;  // 读到第几个

    assert(a >= 1 && b <= bmax && b >= a);

    size_t n = b - a + 1;  // 一共读几个
    std::unique_ptr<float[]> vectors = std::make_unique<float[]>(n * d);  // 读出来的向量

    file.seekg((a - 1) * vecSizeof, std::ios::beg);

    for (size_t i = 0; i < n; ++i) {
        file.seekg(4, std::ios::cur);  // 跳过每个向量前面 4 字节的维度
        file.read(reinterpret_cast<char*>(vectors.get() + i * d), d * sizeof(float));
    }

    return std::make_tuple(std::move(vectors), n, d);
}
// .txt 格式：每行一个向量，用逗号隔开，第一列是编号（跳过）。
// 只读大小。filePath：文件路径；返回（向量数，维度）
inline std::pair<size_t, int> loadTvecsInfo(const std::string& filePath) {
    std::ifstream file(filePath);  // 打开的文件
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    size_t m = 0;  // 行数，也就是向量数
    int d = 0;  // 维度

    std::string line;  // 当前这一行
    while (std::getline(file, line)) {
        std::stringstream ss(line);  // 用来拆开这一行
        std::string value;  // 拆出来的一个值

        std::getline(ss, value, ',');

        int current_d = 0;  // 这一行有几个数
        while (std::getline(ss, value, ',')) {
            current_d++;
        }

        if (m == 0) {
            d = current_d;
        }

        m++;
    }
    return {m, d};
}

// .bvecs 格式：每个向量 = 4 字节的维度 d + d 个字节（每维只占 1 字节）。
// 只读大小。filePath：文件路径；返回（向量数，维度）
inline std::pair<size_t, int> loadBvecsInfo(const std::string& filePath) {
    std::ifstream file(filePath, std::ios::binary);  // 打开的文件
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    int d;  // 维度
    file.read(reinterpret_cast<char*>(&d), sizeof(int));

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();  // 文件大小
    size_t n = fileSize / (4 + d);    // 向量数

    return {n, d};
}

// 读 .bvecs 文件，参数和 loadFvecs 一样，但数据是 uint8_t。
// 注意：这里比 loadBvecsInfo 理解的格式多跳过了 4 个字节，向量数也可能少 1 个，看起来是个 bug。
// 用 .bvecs 数据之前要先检查；.fvecs 数据（例如 GIST）不受影响。
inline std::tuple<std::unique_ptr<uint8_t[]>, size_t, int> loadBvecs(const std::string& filePath,
                                                                     std::pair<int, int> bounds = {1, 0}) {
    std::ifstream file(filePath, std::ios::binary);  // 打开的文件
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();  // 文件大小
    file.seekg(0, std::ios::beg);

    int d;  // 维度
    file.read(reinterpret_cast<char*>(&d), sizeof(int));
    int vecSizeof = 4 + d;  // int + d * uint8_t  // 每个向量占几个字节

    size_t bmax = (fileSize - 4) / vecSizeof;  // 文件里一共几个向量

    size_t a = bounds.first;  // 从第几个开始读
    size_t b = (bounds.second == 0) ? bmax : bounds.second;  // 读到第几个

    assert(a >= 1 && b <= bmax && b >= a);

    size_t n = b - a + 1;  // 一共读几个
    std::unique_ptr<uint8_t[]> vectors = std::make_unique<uint8_t[]>(n * d);  // 读出来的向量

    file.seekg(4 + (a - 1) * vecSizeof, std::ios::beg);

    for (size_t i = 0; i < n; ++i) {
        file.seekg(4, std::ios::cur);
        file.read(reinterpret_cast<char*>(vectors.get() + i * d), d * sizeof(uint8_t));
    }

    return std::make_tuple(std::move(vectors), n, d);
}

// 读 .bvecs 文件，并转成 float。参数和 loadFvecs 一样
inline std::tuple<std::unique_ptr<float[]>, size_t, int> loadBvecs2Fvecs(const std::string& filePath,
                                                                         std::pair<int, int> bounds = {1, 0}) {
    auto [vectors, n, d] = loadBvecs(filePath, bounds);  // vectors：原来的数据；n：向量数；d：维度
    std::unique_ptr<float[]> vectors2 = std::make_unique<float[]>(n * d);  // 转成 float 的数据
#pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < d; j++) {
            vectors2[i * d + j] = static_cast<float>(vectors[i * d + j]);
        }
    }
    return std::make_tuple(std::move(vectors2), n, d);
}

// 只读大小：看文件名的结尾，自动选上面对应的函数
inline std::pair<size_t, int> loadXvecsInfo(const std::string& filePath) {
    if (filePath.ends_with(".fvecs")) {
        return loadFvecsInfo(filePath);
    } else if (filePath.ends_with(".bvecs")) {
        return loadBvecsInfo(filePath);
    } else if (filePath.ends_with(".txt")) {
        return loadTvecsInfo(filePath);
    }

    throw std::runtime_error("no support file");
}
// 读 .txt 文件，参数和 loadFvecs 一样
inline std::tuple<std::unique_ptr<float[]>, size_t, int> loadTvecs(const std::string& filePath,
                                                                   std::pair<int, int> bounds = {1, 0}) {
    std::ifstream file(filePath);  // 打开的文件
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    size_t m = 0;  // 行数，也就是向量数
    int d = 0;  // 维度
    std::vector<std::vector<float>> data;  // 所有行的数据

    std::string line;  // 当前这一行
    while (std::getline(file, line)) {
        std::stringstream ss(line);  // 用来拆开这一行
        std::string value;  // 拆出来的一个值
        std::vector<float> row;  // 这一行的所有数

        std::getline(ss, value, ',');

        while (std::getline(ss, value, ',')) {
            row.push_back(std::stof(value));
        }

        if (m == 0) {
            d = row.size();
        }

        data.push_back(row);
        m++;
    }

    size_t a = bounds.first;  // 从第几个开始
    size_t b = (bounds.second == 0) ? m : bounds.second;  // 到第几个

    assert(a >= 1 && b <= m && b >= a);

    size_t n = b - a + 1;  // 一共几个

    std::unique_ptr<float[]> float_vectors = std::make_unique<float[]>(n * d);  // 整理成连续存放的向量

    for (size_t i = a - 1; i < b; ++i) {
        for (int j = 0; j < d; ++j) {
            float_vectors[(i - (a - 1)) * d + j] = data[i][j];
        }
    }

    return std::make_tuple(std::move(float_vectors), n, d);
}

// 读数据：看文件名的结尾，自动选上面对应的函数。query.cpp 用的就是它。
// 注意：.txt 会忽略 bounds，总是全部读进来
inline std::tuple<std::unique_ptr<float[]>, size_t, int> loadXvecs(const std::string& filePath,
                                                                   std::pair<int, int> bounds = {1, 0}) {
    if (filePath.ends_with(".fvecs")) {
        return loadFvecs(filePath, bounds);
    } else if (filePath.ends_with(".bvecs")) {
        return loadBvecs2Fvecs(filePath, bounds);
    } else if (filePath.ends_with(".txt")) {
        return loadTvecs(filePath);
    }

    throw std::runtime_error("no support file");
}

// ---------- 4. 计时器 ----------
// Stopwatch：最简单的计时器
// A class for measuring execution time
class Stopwatch {
public:
    // 创建时就开始计时
    // Constructor initializes the start time
    Stopwatch() : start(std::chrono::high_resolution_clock::now()) {}

    // 重新开始计时
    // Resets the start time to the current time
    inline void reset() { start = std::chrono::high_resolution_clock::now(); }

    // 过了多少毫秒。isReset：读完后是否重新计时
    // Returns the elapsed time in milliseconds since the stopwatch was started or last reset
    inline double elapsedMilliseconds(bool isReset = false) {
        auto end = std::chrono::high_resolution_clock::now();  // 现在的时间
        auto ret = std::chrono::duration<double, std::milli>(end - start).count();  // 过了多久
        if (isReset) {
            reset();
        }
        return ret;
    }

    // 过了多少秒。isReset：读完后是否重新计时
    inline double elapsedSeconds(bool isReset = false) {
        auto end = std::chrono::high_resolution_clock::now();  // 现在的时间
        auto ret = std::chrono::duration<double>(end - start).count();  // 过了多久
        if (isReset) {
            reset();
        }
        return ret;
    }

private:
    // The start time
    std::chrono::time_point<std::chrono::high_resolution_clock> start;  // 开始的时间
};
// MyStopWatch：带名字和颜色的计时器，可以打印“哪一步用了多久”
class MyStopWatch {
public:
    Stopwatch watch;  // 里面的计时器
    bool shouldPrint;  // 是否打印
    std::string name;  // 名字
    std::string color;  // 打印用的颜色
    // 构造函数：记下名字和颜色，并开始计时
    MyStopWatch(bool shouldPrint = true, std::string name = "MyStopWatch", std::string color = GREEN)
        : shouldPrint(shouldPrint), name(name), color(color) {
        watch.reset();
    }

    // 打印从上次到现在用了多久。s：这一步的名字；reset：打印后是否重新计时
    void print(std::string s, bool reset = true) {
        static bool printSwitch = false;  // 总开关，现在是 false，所以所有时间都不会打印。想看每一步的时间，把它改成 true
        if (!shouldPrint || !printSwitch) {
            return;
        }
        double time = watch.elapsedSeconds(reset);  // 用了几秒
        std::string star = "";  // 超过 1 秒就加星号提醒
        if (time > 1) {
            star = "***";
        }
        std::cout << color << format("[{}:{:>30}]:{:.4f}s  {}", name, s, time, star) << RESET << std::endl;
    }
    // 重新开始计时
    void reset() { watch.reset(); }
};



// ---------- 5. 算距离 ----------
// 欧氏距离的平方：每一维相减、平方、再加起来（没有开根号，不影响谁远谁近）。
//   vec1、vec2：两个向量；size：算几维。worker 只算自己那段维度时，size 就是 block_dim。
// 有两个版本：DEBUG 打开时用不优化的（慢），否则用优化的（快）
#ifdef DEBUG
__attribute__((optimize("O0"))) inline float calculatedEuclideanDistance(const float* vec1, const float* vec2,
                                                                         size_t size) {
    float distance = 0.0;  // 累加的距离
    for (size_t i = 0; i < size; ++i) {
        float diff = vec1[i] - vec2[i];  // 这一维的差
        distance += diff * diff;
    }
    return distance;
}
#else
inline float calculatedEuclideanDistance(const float* vec1, const float* vec2, size_t size) {
    float distance = 0.0;  // 累加的距离
    for (size_t i = 0; i < size; ++i) {
        float diff = vec1[i] - vec2[i];  // 这一维的差
        distance += diff * diff;
    }
    return distance;
}
#endif

// 同上，但永远不优化，用来模拟慢速设备
__attribute__((optimize("O0"))) inline float calculatedEuclideanDistance0(const float* vec1, const float* vec2,
                                                                          size_t size) {
    float distance = 0.0;  // 累加的距离
    for (size_t i = 0; i < size; ++i) {
        float diff = vec1[i] - vec2[i];  // 这一维的差
        distance += diff * diff;
    }
    return distance;
}



// 内积：每一维相乘，再加起来。参数同上，也分成 DEBUG 和正常两个版本
#ifdef DEBUG
__attribute__((optimize("O0"))) inline float calculatedInnerProduct(const float* vec1, const float* vec2, size_t size) {
    // return cblas_sdot(size, vec1, 1, vec2, 1);
    float sum = 0.0;  // 累加的和
    for (size_t i = 0; i < size; ++i) {
        sum += vec1[i] * vec2[i];
    }
    return sum;
}
#else
inline float calculatedInnerProduct(const float* vec1, const float* vec2, size_t size) {
    // return cblas_sdot(size, vec1, 1, vec2, 1);
    float sum = 0.0;  // 累加的和
    for (size_t i = 0; i < size; ++i) {
        sum += vec1[i] * vec2[i];
    }
    return sum;
}
#endif

// 同上，但永远不优化，用来模拟慢速设备
__attribute__((optimize("O0"))) inline float calculatedInnerProduct0(const float* vec1, const float* vec2,
                                                                     size_t size) {
    // return cblas_sdot(size, vec1, 1, vec2, 1);
    float sum = 0.0;  // 累加的和
    for (size_t i = 0; i < size; ++i) {
        sum += vec1[i] * vec2[i];
    }
    return sum;
}

// 一个向量的长度。vec：向量；size：维度
// Calculates the magnitude (length) of a vector
inline float vectorMagnitude(const float* vec, size_t size) {
    float sum = 0.0;  // 平方和
    for (size_t i = 0; i < size; ++i) {
        sum += vec[i] * vec[i];
    }
    return sqrt(sum);
}

// 两个向量的余弦相似度（目前没被调用）。vec1、vec2：两个向量；size：维度
// Calculates the cosine similarity between two vectors
inline float calculateCosineSimilarity(const float* vec1, const float* vec2, size_t size) {
    float dotProduct = 0.0;  // 内积
    for (size_t i = 0; i < size; ++i) {
        dotProduct += vec1[i] * vec2[i];
    }

    float magnitude1 = vectorMagnitude(vec1, size);  // 第一个向量的长度
    float magnitude2 = vectorMagnitude(vec2, size);  // 第二个向量的长度

    if (magnitude1 == 0 || magnitude2 == 0) {
        throw std::invalid_argument("One or both vectors are zero vectors.");
    }

    return dotProduct / (magnitude1 * magnitude2);
}

// ---------- 6. 读写结果、算召回率、制造不均衡任务 ----------
// 文件所在的目录不存在时，先建好。filePath：文件路径
inline void prepareDirectory(const std::string& filePath) {
    std::filesystem::path path(filePath);  // 文件路径
    if (!std::filesystem::exists(path.parent_path())) {
        std::filesystem::create_directories(path.parent_path());
    }
}

// 把搜索结果写进文件（.txt 写成文字，其他写成二进制）。
//   labels：编号；distances：距离；nq：query 数；k：每个 query 几个结果；filePath：文件路径
inline void writeResultsToFile(const idx_t* labels, const float* distances, size_t nq, size_t k, std::string filePath) {
    prepareDirectory(filePath);

    if (filePath.ends_with("txt")) {
        std::ofstream outFile(filePath);  // 输出文件
        if (!outFile.is_open()) {
            std::cerr << std::format("Failed to open file: {}", filePath) << std::endl;
            return;
        }
        for (size_t i = 0; i < nq; ++i) {
            for (size_t j = 0; j < k; ++j) {
                outFile << labels[i * k + j] << " " << std::fixed << std::setprecision(6) << distances[i * k + j];
                if (j < k - 1) {
                    outFile << " ";
                }
            }
            outFile << "\n";
        }
        outFile.close();
    } else {
        std::ofstream outFile(filePath, std::ios::binary);  // 输出文件
        if (!outFile.is_open()) {
            std::cerr << std::format("Failed to open file: {}", filePath) << std::endl;
            return;
        }
        outFile.write(reinterpret_cast<const char*>(labels), nq * k * sizeof(idx_t));
        outFile.write(reinterpret_cast<const char*>(distances), nq * k * sizeof(float));
        outFile.close();
    }
}

// 从文件读出搜索结果，参数和上面一样（labels 和 distances 是输出）
inline void loadResults(const std::string& filePath, idx_t* labels, float* distances, size_t nq, size_t k) {
    if (filePath.ends_with("txt")) {
        std::ifstream inFile(filePath);  // 输入文件
        if (!inFile.is_open()) {
            std::cerr << std::format("Failed to open file: {}", filePath) << std::endl;
            return;
        }
        for (size_t i = 0; i < nq; ++i) {
            for (size_t j = 0; j < k; ++j) {
                inFile >> labels[i * k + j] >> distances[i * k + j];
            }
        }
        inFile.close();
        // throw std::invalid_argument("Reading txt files is not supported.");
    } else {
        std::ifstream inFile(filePath, std::ios::binary);  // 输入文件
        if (!inFile.is_open()) {
            std::cerr << std::format("Failed to open file: {}", filePath) << std::endl;
            return;
        }
        inFile.read(reinterpret_cast<char*>(labels), nq * k * sizeof(idx_t));
        inFile.read(reinterpret_cast<char*>(distances), nq * k * sizeof(float));
        inFile.close();
    }
}

// 两个数相差的比例。x：基准；y：另一个数
inline float relative_error(float x, float y) {
    if (x == 0) {
        return std::abs(y);
    } else {
        return std::abs((x - y) / x);
    }
}

// FEPS：误差在这个范围里就当作相等
#define FEPS 1e-4
// 宽松的召回率：编号找对，或者距离够近，都算对（目前没被调用）。参数和下面的 calculate_recall 一样
inline float calculate_recall_loose(const idx_t* I, const float* D, const idx_t* GT, const float* GD, size_t nq, size_t k, MetricType metric, size_t gt_k = 0) {
    if(D[0] < 0) {
        std::cout << RED << "negative Distance " << RESET << std::endl;
        return 0;
    }
    if (gt_k == 0) {
        gt_k = k;
    }
    size_t true_correct = 0;  // 找对的数量
    size_t correct = 0;  // 没有用到
    if (k > gt_k) {
        throw std::invalid_argument("k should be less than or equal to gt_k.");
    }
#pragma omp parallel for reduction(+ : true_correct, correct)
    for (size_t i = 0; i < nq; ++i) {
        float maxDis = GD[i * k + k - 1];  // 标准答案里第 k 近的距离
        std::unordered_set<idx_t> groundtruth(GT + i * gt_k, GT + i * gt_k + k);  // 这个 query 的标准答案
        for (size_t j = 0; j < k; ++j) {
            if (I[i * k + j] == -1) {
                break;
            }
            if (groundtruth.find(I[i * k + j]) != groundtruth.end() || D[i * k + j] < maxDis || abs(D[i * k + j] - maxDis) <= FEPS) {
                true_correct++;
            }
        }
    }
    return static_cast<float>(true_correct) / (nq * k);
}

#define FEPS 1e-4
// 召回率 = 找对的数量 ÷ (nq × k)。例：k = 100 找对 95 个，召回率就是 0.95。
//   I、D：搜到的编号和距离；GT、GD：标准答案的编号和距离
//   nq：query 数；k：每个 query 几个结果；metric：距离类型；gt_k：标准答案每个 query 存了几个（0 表示也是 k）
inline float calculate_recall(const idx_t* I, const float* D, const idx_t* GT, const float* GD, size_t nq, size_t k, MetricType metric, size_t gt_k = 0) {
    if(D[0] < 0) {
        std::cout << RED << "negative Distance " << RESET << std::endl;
        return 0;
    }
    if (gt_k == 0) {
        gt_k = k;
    }
    size_t true_correct = 0;  // 找对的数量（看编号），召回率用的是它
    size_t correct = 0;  // 找对的数量（看距离），只用来核对
    if (k > gt_k) {
        throw std::invalid_argument("k should be less than or equal to gt_k.");
    }
#pragma omp parallel for reduction(+ : true_correct, correct)
    // Step 1：数一数有多少编号在标准答案里
    for (size_t i = 0; i < nq; ++i) {
        std::unordered_set<idx_t> groundtruth(GT + i * gt_k, GT + i * gt_k + k);  // 这个 query 的标准答案
        for (size_t j = 0; j < k; ++j) {
            if (I[i * k + j] == -1) {  // -1 表示后面没有结果了
                break;
            }
            if (groundtruth.find(I[i * k + j]) != groundtruth.end()) {
                true_correct++;
            }
        }
    }
    // std::cout << correct << " "<< true_correct <<std::endl;
    // Step 2：再用距离数一次，两种数法应该差不多
    if (metric == MetricType::METRIC_L2) {
        // #pragma omp parallel for reduction(+ : correct)
        for (size_t i = 0; i < nq; ++i) {
            float topK = std::numeric_limits<float>::max();  // 标准答案里第 k 近的距离
            size_t ii = k - 1;  // 标准答案里最后一个有效的位置
            while (GT[i * gt_k + ii] == -1) {
                ii--;
            }
            topK = GD[i * gt_k + ii];
            for (size_t j = 0; j < k; ++j) {
                if (I[i * k + j] == -1) {
                    break;
                }
                if (D[i * k + j] <= topK || relative_error(D[i * k + j], topK) < FEPS) {
                    correct++;
                } else {
                    // std::cerr << std::format("D[{}, {}]= {} > topK= {}", i, j, D[i * k + j], topK) << std::endl;
                    // assert(false);
                }
            }
        }
    } else {
#pragma omp parallel for reduction(+ : correct)
        for (size_t i = 0; i < nq; ++i) {
            float topK = std::numeric_limits<float>::lowest();  // 标准答案里第 k 好的内积
            size_t ii = k - 1;  // 标准答案里最后一个有效的位置
            while (GT[i * gt_k + ii] == -1) {
                ii--;
            }
            topK = GD[i * gt_k + ii];
            for (size_t j = 0; j < k; ++j) {
                if (I[i * k + j] == -1) {
                    break;
                }
                if (D[i * k + j] >= topK || relative_error(D[i * k + j], topK) < FEPS) {
                    correct++;
                } else {
                    // std::cerr << std::format("D[{}, {}]= {} < topK= {}", i, j, D[i * k + j], topK) << std::endl;
                    // assert(false);
                }
            }
        }
    }
    assert(1.0 * true_correct / correct > 0.99);
    return static_cast<float>(true_correct) / (nq * k);
}

// r2 = 搜到的距离总和 ÷ 标准答案的距离总和 - 1。0 表示和标准答案一样好，越大越差。参数同上
inline float calculate_r2(const idx_t* I, const float* D, const idx_t* GT, const float* GD, size_t nq, size_t k,
                          MetricType metric, size_t gt_k = 0) {
    if (gt_k == 0) {
        gt_k = k;
    }
    size_t true_correct = 0;  // 没有用到
    size_t correct = 0;  // 没有用到
    if (k > gt_k) {
        throw std::invalid_argument("k should be less than or equal to gt_k.");
    }
    float g_sum = 0;  // 标准答案的距离总和
    float sum = 0;  // 搜到的距离总和
    for (size_t i = 0; i < nq; i++) {
        for (size_t j = 0; j < k; j++) {
            if (I[i * k + j] == -1) {
                break;
            }
            g_sum += GD[i * gt_k + j];
            sum += D[i * k + j];
        }
    }
    return sum / g_sum - 1;
}

// 打印一个向量，调试用。code：向量；d：维度
inline void output_codes(const float* code, size_t d) {
    if (code) {
        for (size_t i = 0; i < d; ++i) {
            std::cerr << code[i] << ",";
        }
    }
    std::cerr << std::endl;
}

// 把任务分给几个 worker，可以故意分得不均匀（--HardInBalance 实验用）。
//   total_jobs：一共几个任务（这里的任务就是“要搜的簇”）；num_workers：几个 worker
//   uneven_factor：不均衡程度，0 = 平均分，1 = 全给第一个。返回每个 worker 分到几个
// 例：8 个任务、4 个 worker、程度 0.5 → 第一个先拿 4 个，剩下 4 个每人 1 个 → 5, 1, 1, 1
inline std::vector<int> distribute_jobs(int total_jobs, int num_workers, float uneven_factor) {
    std::vector<int> jobs(num_workers, 0);  // 每个 worker 分到几个

    if (uneven_factor == 0.0f) {
        // Perfectly even distribution
        int even_jobs = total_jobs / num_workers;  // 平均每个几个
        for (int i = 0; i < num_workers; ++i) {
            jobs[i] = even_jobs;
        }
        jobs[0] += total_jobs % num_workers;
    } else if (uneven_factor == 1.0f) {
        // Completely uneven distribution (one worker gets all jobs)
        jobs[0] = total_jobs;
    } else {
        // Intermediate uneven distribution
        // Use control factor to skew the distribution
        int remaining_jobs = total_jobs;  // 还剩几个没分

        // Generate a random number distribution where jobs are skewed based on control_factor
        // std::random_device rd;
        // std::mt19937 gen(rd());
        // std::uniform_real_distribution<> dis(0.0, 1.0);

        // First pass: randomly assign some jobs based on the control factor
        // for (int i = 0; i < num_workers; ++i) {
        //     // Determine the skew factor based on control_factor
        //     float skew = dis(gen) * control_factor;
        //     int job_share = static_cast<int>(total_jobs * skew);
        //     jobs[i] = job_share;
        //     remaining_jobs -= job_share;
        // }
        jobs[0] = uneven_factor * total_jobs;
        remaining_jobs -= jobs[0];

        // Second pass: distribute remaining jobs evenly
        for (int i = 0; i < num_workers; ++i) {
            jobs[i] += remaining_jobs / num_workers;
        }
        jobs[0] += remaining_jobs % num_workers;
    }

    return jobs;
}

}  // namespace harmony