// 测试 k-means（Clustering）：把 iris 数据分成 3 个簇，打印簇中心，和最下面的参考答案比较。
// 目前没有编译（命名空间还是旧的 tribase）
#include "Clustering.h"
#include "utils.h"

using namespace tribase;

// 程序入口
int main() {
    auto [data, n, d] = loadFvecs("../benchmarks/iris/origin/iris_base.fvecs");  // data：向量数据；n：向量数；d：维度
    ClusteringParameters cp;  // k-means 的参数
    cp.niter = 25;
    cp.seed = 6666;
    cp.max_points_per_centroid = 256;
    cp.metric = MetricType::METRIC_L2;

    // for (size_t i = 0; i < n; ++i) {
    //     for (int j = 0; j < d; ++j) {
    //         printf("%f ", data[i * d + j]);
    //     }
    //     printf("\n");
    // }
    Clustering clustering(d, 3, true, cp);  // 分成 3 个簇
    clustering.train(n, data.get());
    std::unique_ptr<float[]> centroids = std::make_unique<float[]>(3 * d);  // 取出的簇中心
    clustering.get_centroids(centroids.get());
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < d; ++j) {
            printf("%f ", centroids[i * d + j]);
        }
        printf("\n");
    }
}

// 参考答案：三个簇中心应该接近下面的数
/*
[[5.006      3.428      1.462      0.246     ]
 [5.88360656 2.74098361 4.38852459 1.43442623]
 [6.85384615 3.07692308 5.71538462 2.05384615]]
*/