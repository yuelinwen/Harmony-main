// tribase.h：把常用的头文件放在一起，query.cpp 和 main.cpp 只要引入这一个。
// Tribase 是作者的前作，Harmony 是在它上面改的，所以名字还留着。
// 下面三个宏目前没有被用到
#define USE_SSE
#define USE_AVX
#define USE_AVX512

#include "Index.h"  // 索引
#include "common.h"  // 公共类型
#include "utils.h"  // 工具函数