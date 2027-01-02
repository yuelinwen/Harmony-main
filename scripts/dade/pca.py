# 新: 整个文件都是新加的。--dade-stripe 的准备工作，第 1 步：对底库向量做 PCA。每个数据集只要跑一次，再跑 getEpsilon.py。
# 用法：python3 pca.py 数据总目录 数据集 [数据集 ...]
#   读 <总目录>/<数据集>/origin/<数据集>_base.fvecs
#   写 <总目录>/<数据集>/dade/P.fvecs（旋转矩阵）和 LMD.fvecs（特征值 = 每一维的重要程度，大致从大到小）
# 拷贝自 DADE-main/data/pca.py（Deng 等人，VLDB 2025）。改过的行标了 "# Harmony:"，其他都是原样。
import os
import sys  # Harmony: root and datasets from argv
import numpy as np
import struct
import copy

source = sys.argv[1] if len(sys.argv) > 1 else './'  # Harmony: was './'
datasets = sys.argv[2:] if len(sys.argv) > 2 else ['deep1M', 'gist', 'glove2.2m', 'msong', 'tiny5m', 'word2vec']  # Harmony: argv
WRITE_TRANSFORMED = False  # Harmony: Harmony rotates the base itself; the rotated copy (up to 7.7 GB) is not needed

def read_fvecs(filename, c_contiguous=True):
    fv = np.fromfile(filename, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0))
    dim = fv.view(np.int32)[0]
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)
    if not all(fv.view(np.int32)[:, 0] == dim):
        raise IOError("Non-uniform vector sizes in " + filename)
    fv = fv[:, 1:]
    if c_contiguous:
        fv = fv.copy()
    return fv

def to_fvecs(filename, data):
    print(f"Writing File - {filename}")
    with open(filename, 'wb') as fp:
        for y in data:
            d = struct.pack('I', len(y))
            fp.write(d)
            for x in y:
                a = struct.pack('f', x)
                fp.write(a)

def PCA(x):
    x = copy.deepcopy(np.asmatrix(x))  # Harmony: np.mat was removed in NumPy 2
    x -= x.mean(axis=1)
    lmd, w = np.linalg.eig(x * x.T)
    return np.array(w.astype('float32')), np.array(lmd.astype('float32'))[np.newaxis, :]

if __name__ == "__main__":
    
    for dataset in datasets:
        np.random.seed(0)
        
        # path
        path = os.path.join(source, dataset, 'dade')  # Harmony: outputs in <dataset>/dade/
        data_path = os.path.join(source, dataset, 'origin', f'{dataset}_base.fvecs')  # Harmony: our layout
        os.makedirs(path, exist_ok=True)  # Harmony

        # check if dataset exists
        if not os.path.exists(data_path):
            print(f'{dataset} does not exist.')
            continue

        # read data vectors
        print(f"Reading {dataset} from {data_path}.")
        X = read_fvecs(data_path)
        D = X.shape[1]

        # generate pca orthogonal matrix & eigenvalues, store it and apply it
        print(f"Randomizing {dataset} of dimensionality {D}.")
        P, LMD = PCA(X.T)
        if WRITE_TRANSFORMED:  # Harmony
            XP = np.dot(X, P)

        projection_path = os.path.join(path, 'P.fvecs')
        lambda_path = os.path.join(path, 'LMD.fvecs')
        transformed_path = os.path.join(path, f'P{dataset}_base.fvecs')

        to_fvecs(projection_path, P)
        to_fvecs(lambda_path, LMD)
        if WRITE_TRANSFORMED:  # Harmony
            to_fvecs(transformed_path, XP)
