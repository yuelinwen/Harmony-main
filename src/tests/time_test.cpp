// 测试计时器 Stopwatch 准不准：睡 2 秒，看结果是不是 2 秒。目前没有编译
#include "gtest/gtest.h"
#include "tribase.h"

// 睡 2 秒，检查计时结果
TEST(TIME, TEST) {
    using namespace tribase;
    Stopwatch sw;  // 计时器
    sleep(2);
    double s = sw.elapsedSeconds();  // 过了几秒
    std::cout << "Time elapsed: " << s << " s" << std::endl;
    EXPECT_FLOAT_EQ(s, 2.0);
}