# Copied from DADE-main/data/pca.py (Deng et al., VLDB 2025). Lines changed for Harmony
# are marked "# Harmony:"; everything else is the original.
# Usage: python3 pca.py <root> <dataset> [<dataset> ...]
#   reads <root>/<dataset>/origin/<dataset>_base.fvecs, writes into <root>/<dataset>/dade/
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
