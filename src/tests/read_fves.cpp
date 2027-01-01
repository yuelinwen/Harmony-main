// 小工具：打印一个 .fvecs 文件里有几个向量。没有写在 CMakeLists.txt 里，要自己编译
#include <iostream>
#include <fstream>

// 程序入口
int main() {
    std::string filePath = "/home/xuqian/Triangle/Tribase/src/tests/iris.fvecs"; // 替换为你的.fvecs文件路径

    std::ifstream file(filePath, std::ios::binary | std::ios::ate);  // 打开的文件，并直接跳到结尾
    if (!file.is_open()) {
        std::cerr << "无法打开文件" << std::endl;
        return -1;
    }

    std::streamsize fileSize = file.tellg();  // 文件大小（字节）
    file.seekg(0, std::ios::beg);

    int dimension;  // 维度
    if (!file.read(reinterpret_cast<char*>(&dimension), 4)) {
        std::cerr << "读取维度失败" << std::endl;
        return -1;
    }

    // 每个向量的总字节数 = 4字节的维度 + 维度*d的浮点数
    int bytesPerVector = 4 + dimension * 4;
    int numVectors = fileSize / bytesPerVector;  // 向量数 = 文件大小 ÷ 每个向量的大小

    std::cout << "文件中的向量数量: " << numVectors << std::endl;

    return 0;
}