// 测试 CsvWriter：写两行数据到 test.csv。目前没有编译
#include "utils.h"

// 程序入口
int main() {
    std::string filename = "test.csv";  // 文件名
    tribase::CsvWriter csv(filename, {"name", "age"});  // 写 CSV 的工具，表头是 name 和 age
    csv << "Tom" << 20 << std::endl;
    csv << "Jerry" << 22 << std::endl;
}