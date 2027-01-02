# tests 目录的编译设置。目前没有启用（src/CMakeLists.txt 里的 add_subdirectory(tests) 已注释掉）。
# 这些测试还在用前作的名字 tribase，要先改成 harmony 才能编译。
# 每两行编一个测试程序：第一行是程序和它的源文件，第二行是它需要的库
add_executable(test test.cpp)
target_link_libraries(test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread)

add_executable(heap_test heap_test.cpp)
target_link_libraries(heap_test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread)

add_executable(scan_test scan_test.cpp)
target_link_libraries(scan_test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread)

add_executable(cluster_test cluster_test.cpp ../Clustering.cpp)
target_link_libraries(cluster_test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread)

add_executable(faiss_test faiss_test.cpp)
target_link_libraries(faiss_test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread faiss)

add_executable(index_test index_test.cpp)
target_link_libraries(index_test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread Tribase faiss)

add_executable(time_test time_test.cpp)
target_link_libraries(time_test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread Tribase faiss)

add_executable(hnswlib_test hnswlib_test.cpp)
target_link_libraries(hnswlib_test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread Tribase faiss)

add_executable(dim_test dim_test.cpp)
target_link_libraries(dim_test ${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES} pthread Tribase faiss)

add_executable(csv_test csv_test.cpp)
target_link_libraries(csv_test)