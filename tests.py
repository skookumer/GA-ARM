from modules import scale_coo
from scipy.sparse import coo_matrix
import numpy as np


n = 10
row_idx, col_idx = np.meshgrid(np.arange(n, dtype=np.uint16), np.arange(n, dtype=np.uint16), indexing="ij")
mask = (row_idx + col_idx) % 2 - 1 == 0

row_coords = row_idx.flatten()
col_coords = col_idx.flatten()

# data = 2 * (1 + np.ones(len(row_coords), dtype=np.uint16)).astype(np.float64)

data = np.ones(len(row_coords))

A = coo_matrix((data, (row_coords, col_coords)), shape=(n, n), dtype=np.float64)
A.setdiag(0)

k = np.where((np.arange(n, dtype=np.uint16)) % 2 == 0)[0]
w = np.full(len(k), 0.5)

k = np.array([1,2,3])
w = np.array([0.2,0.2,0.6])

print(w)
print(k)
print()

print(A.toarray())
scale_coo(A.row, A.col, A.data, k, w, sym=True)

print(A.toarray())




