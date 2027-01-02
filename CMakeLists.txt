# 整个项目的编译设置。推荐用 Release 编译：cmake -B release -DCMAKE_BUILD_TYPE=Release .
cmake_minimum_required(VERSION 3.21)
project(Harmony)

# 使用 C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CMAKE_BUILD_TYPE：编译类型。不填就是 Standard；只接受 Debug、Release、Standard
# 注意：Standard 没有定义 NDEBUG，距离函数不会优化，很慢（见 src/common.h），测速度要用 Release
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Standard)
elseif (NOT CMAKE_BUILD_TYPE MATCHES "Debug|Release|Standard")
    message(FATAL_ERROR "Invalid build type: ${CMAKE_BUILD_TYPE}")
endif()

# 编译结果放在哪里：程序放 bin，库放 lib
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib) 
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# 需要先装好的库：OpenMP（多线程）、GTest（测试）、MPI（多进程通信）
find_package(OpenMP REQUIRED)
find_package(GTest REQUIRED)
find_package(MPI REQUIRED)

# MKL_ROOT：MKL 数学库的安装位置，和自己电脑不一样时要改这里
set(MKL_ROOT "/opt/intel/oneapi/mkl/2024.1")
include_directories(${MKL_ROOT}/include)
link_directories(${MKL_ROOT}/lib/intel64)

# ENABLE_PROFILING：是否打开性能分析，默认关
option(ENABLE_PROFILING "Enable profiling" OFF)

# 新: CPU 不支持 AVX-512 时打开。默认关，和作者原来的编译一样
option(NO_AVX512 "Do not pass -mavx512f" OFF)
set(AVX512_FLAG "-mavx512f")
if (NO_AVX512)
    set(AVX512_FLAG "")
endif()

if (ENABLE_PROFILING)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pg")
endif()

# set(W_CXX_FLAGS " -Wall -Wextra")

# CMAKE_CXX_FLAGS：编译选项。-mavx512f 要求 CPU 支持 AVX-512
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${W_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
elseif (CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "Standard")
    # set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${W_CXX_FLAGS} ${OpenMP_CXX_FLAGS} -Ofast -mavx512f -march=native -mtune=native -DNDEBUG")
    # 新: 原来直接写 -mavx512f，改成上面的 AVX512_FLAG
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${W_CXX_FLAGS} ${OpenMP_CXX_FLAGS} -Ofast ${AVX512_FLAG} -march=native -mtune=native")
elseif (CMAKE_BUILD_TYPE STREQUAL "MPI")
    # 新: 原来直接写 -mavx512f，改成上面的 AVX512_FLAG
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${W_CXX_FLAGS} ${OpenMP_CXX_FLAGS} -Ofast ${AVX512_FLAG} -march=native -mtune=native")
    set(CMAKE_CXX_COMPILER ${MPI_CXX_COMPILER})
endif()

# Release 时关掉统计信息（见 src/common.h 的 IF_STATS）
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_definitions(NSTATS)
endif()

# 引入第三方库，并编译 faiss 和 src
include_directories(${CMAKE_SOURCE_DIR}/third_party)
include_directories(${CMAKE_SOURCE_DIR}/third_party/faiss)
add_subdirectory(third_party/faiss)
add_subdirectory(src)