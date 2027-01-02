// ============================================================================
// IVF.h：一个簇。簇里存着属于它的所有向量，以及每个向量的编号。
// 整个索引（Index）有 nlist 个这样的簇。
//
// 名字里的 candidate 就是“簇里的向量”；codes 就是向量的数据。
// sub_ 开头的都是前作 Tribase 剪枝用的，Harmony 默认用不到（是空的）。
// ============================================================================
#ifndef IVF_H
#define IVF_H

#include <fstream>
#include <memory>
#include "common.h"

namespace harmony {
// IVF：一个簇
class IVF {
   public:
    
    size_t list_size;   // 簇里有几个向量
    size_t d;  // 维度（worker 上可能只有一段维度）
    size_t sub_k;  // 每个向量记录几个邻居（Tribase 用）
    OptLevel opt_level;  // 优化等级，决定下面哪些数组要分配空间

    std::unique_ptr<size_t[]> candidate_id;  // 每个向量的编号（在整个数据集里是第几个）
    std::unique_ptr<float[]> candidate_codes;  // 所有向量的数据，一个接一个放，共 list_size × d 个数

    std::unique_ptr<float[]> candidate_norms;  // 每个向量长度的平方
    std::unique_ptr<float[]> candidate2centroid;  // 每个向量到簇中心的距离（Tribase 用）
    std::unique_ptr<float[]> sqrt_candidate2centroid;  // 上面那个的平方根（Tribase 用）
    std::unique_ptr<idx_t[]> sub_nearest_L2_id;  // 每个向量最近的 sub_k 个邻居的编号（L2）
    std::unique_ptr<float[]> sub_nearest_L2_dis;  // 对应的距离（L2）
    std::unique_ptr<idx_t[]> sub_nearest_IP_id;  // 每个向量方向最接近的 sub_k 个邻居的编号
    std::unique_ptr<float[]> sub_nearest_IP_dis;  // 对应的内积
    std::unique_ptr<idx_t[]> sub_farest_IP_id;  // 每个向量方向最相反的 sub_k 个邻居的编号
    std::unique_ptr<float[]> sub_farest_IP_dis;  // 对应的内积

   public:
    // 构造函数：按给定的大小分配空间
    // Constructor
    IVF(size_t listSize = 0, size_t d = 0, size_t subK = 0, OptLevel optLevel = OptLevel::OPT_ALL);

    // 析构函数：不用做什么，空间会自动释放
    // Destructor
    ~IVF();

    // 不允许复制（数据太大）
    // Copy constructor and assignment operator are disabled
    IVF(const IVF&) = delete;
    IVF& operator=(const IVF&) = delete;

    // 只允许移动：把别的簇的数据直接搬过来
    // Move constructor and assignment operator
    IVF(IVF&&) noexcept;
    IVF& operator=(IVF&&) noexcept;

    // 重新设置大小，并分配空间。listSize：几个向量；d：维度；subK：几个邻居；optLevel：优化等级
    void reset(size_t listSize, size_t d, size_t subK, OptLevel optLevel = OptLevel::OPT_ALL);

    // 把这个簇写进文件。os：输出的文件
    void save_IVF(std::ostream& os) const;
    // 从文件读出这个簇。is：输入的文件
    void load_IVF(std::istream& is);

    // ---- 下面都是取数据用的小函数。i：第几个向量；k：第几个邻居 ----
    // Additional methods to manipulate the data can be added here
    size_t get_list_size() const { return list_size; }  // 有几个向量
    size_t get_d() const { return d; }  // 维度
    size_t get_sub_k() const { return sub_k; }  // 几个邻居
    const float* get_candidate_codes() const { return candidate_codes.get(); }  // 第一个向量的位置
    const float* get_candidate_codes(size_t i) const { return candidate_codes.get() + i * d; }  // 第 i 个向量的位置
    const size_t* get_candidate_id() const { return candidate_id.get(); }  // 所有编号
    const size_t get_candidate_id(size_t i) const { return candidate_id[i]; }  // 第 i 个向量的编号
    const float* get_candidate_norms() const { return candidate_norms.get(); }  // 所有向量长度的平方
    const float* get_candidate2centroid() const { return candidate2centroid.get(); }  // 所有向量到簇中心的距离
    const float get_candidate2centroid(size_t i) const { return candidate2centroid[i]; }  // 第 i 个向量到簇中心的距离
    const float* get_sqrt_candidate2centroid() const { return sqrt_candidate2centroid.get(); }  // 同上，平方根
    const float get_sqrt_candidate2centroid(size_t i) const { return sqrt_candidate2centroid[i]; }  // 第 i 个向量，平方根
    const idx_t* get_sub_nearest_L2_id() const { return sub_nearest_L2_id.get(); }  // L2 邻居的编号
    const idx_t get_sub_nearest_L2_id(size_t i, size_t k) const { return sub_nearest_L2_id[i * sub_k + k]; }  // 第 i 个向量的第 k 个 L2 邻居的编号
    const float* get_sub_nearest_L2_dis() const { return sub_nearest_L2_dis.get(); }  // L2 邻居的距离
    const float get_sub_nearest_L2_dis(size_t i, size_t k) const { return sub_nearest_L2_dis[i * sub_k + k]; }  // 第 i 个向量的第 k 个 L2 邻居的距离
    const idx_t* get_sub_nearest_IP_id() const { return sub_nearest_IP_id.get(); }  // 方向最接近的邻居的编号
    const idx_t get_sub_nearest_IP_id(size_t i, size_t k) const { return sub_nearest_IP_id[i * sub_k + k]; }  // 第 i 个向量的第 k 个
    const float* get_sub_nearest_IP_dis() const { return sub_nearest_IP_dis.get(); }  // 方向最接近的邻居的内积
    const float get_sub_nearest_IP_dis(size_t i, size_t k) const { return sub_nearest_IP_dis[i * sub_k + k]; }  // 第 i 个向量的第 k 个
    const idx_t* get_sub_farest_IP_id() const { return sub_farest_IP_id.get(); }  // 方向最相反的邻居的编号
    const idx_t get_sub_farest_IP_id(size_t i, size_t k) const { return sub_farest_IP_id[i * sub_k + k]; }  // 第 i 个向量的第 k 个
    const float* get_sub_farest_IP_dis() const { return sub_farest_IP_dis.get(); }  // 方向最相反的邻居的内积
    const float get_sub_farest_IP_dis(size_t i, size_t k) const { return sub_farest_IP_dis[i * sub_k + k]; }  // 第 i 个向量的第 k 个
};
}  // namespace tribase

#endif  // IVF_H
