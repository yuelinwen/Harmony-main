# src 目录的编译设置：先把核心代码编成一个库，再编出 main 和 query 两个程序
include_directories(${CMAKE_CURRENT_SOURCE_DIR})  # 让代码能直接引入 src 下的头文件

# SRC_FILES：核心代码的文件列表
set(SRC_FILES
    Clustering.cpp
    Index.cpp
    IVF.cpp
    node.cpp
    load_aware.cpp  # 新: --load-aware
    cost_plan.cpp  # 新: --cost-model
    # utils.cpp
)

# 编成静态库 Harmony
add_library(Harmony STATIC ${SRC_FILES})

# 它需要的库：OpenMP（多线程）、MKL（数学库）、MPI（多进程通信）
target_link_libraries(Harmony PUBLIC OpenMP::OpenMP_CXX
                                    mkl_intel_lp64
                                    mkl_sequential
                                    mkl_core
                                    MPI::MPI_CXX)

# main：前作留下的单机小程序
add_executable(main main.cpp)
target_link_libraries(main Harmony faiss)

# query：Harmony 的主程序，平时运行的是它
add_executable(query query.cpp)
target_link_libraries(query Harmony faiss)

# 下面没有启用：divide 程序和 tests 目录
# add_executable(divide divide.cpp)
# target_link_libraries(divide Tribase faiss)
# add_subdirectory(tests)