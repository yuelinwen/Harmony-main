# 测试 scikit-learn 的 ball-tree 搜索要多久，当作对比
from sklearn.neighbors import NearestNeighbors
import numpy as np
from timeit import default_timer as timer


# 读 .fvecs 文件，返回所有向量。filename：文件名；c_contiguous：是否整理成连续的内存
def fvecs_read(filename, c_contiguous=True):
    fv = np.fromfile(filename, dtype=np.float32)  # 文件里的所有数
    if fv.size == 0:
        return np.zeros((0, 0))
    dim = fv.view(np.int32)[0]  # 维度
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)  # 一行一个向量，第一列是维度
    if not all(fv.view(np.int32)[:, 0] == dim):
        raise IOError("Non-uniform vector sizes in " + filename)
    fv = fv[:, 1:]  # 去掉第一列
    if c_contiguous:
        fv = fv.copy()
    return fv


# 用 ball-tree 找每个 query 的 100 个最近邻，并计时
# ball-tree
base = fvecs_read("./benchmarks/msong/origin/msong_base.fvecs")  # 底库向量
query = fvecs_read("./benchmarks/msong/origin/msong_query.fvecs")  # query
nbrs = NearestNeighbors(n_neighbors=100, algorithm="ball_tree", n_jobs=-1).fit(base)  # 建好的 ball-tree

tic = timer()  # 开始时间
distances, indices = nbrs.kneighbors(query)  # 每个 query 的最近邻的距离和编号
toc = timer()  # 结束时间
print("ball-tree: ", toc - tic)
