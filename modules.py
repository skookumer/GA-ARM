import numpy as np
from numba import jit
from scipy.special import comb

def power_iterate(matrix):
    weights = np.ones(matrix.shape[0])
    weights /= np.linalg.norm(weights)
    
    i = 0
    delta = 1

    while delta > 1e-6 and i < 10000:
        weights_old = weights.copy()
        weights = matrix @ weights
        weights /= np.linalg.norm(weights)

        delta = np.linalg.norm(weights - weights_old)

    weights /= weights.max()
    return weights

def compute_cohesion(db_sparse, individual, tids, combi=False):
    scaled_columns = db_sparse[:, individual].tocsr()
    scaled_counts = scaled_columns[tids, :]
    row_counts = np.diff(scaled_counts.indptr)
    scaled_row_sums = np.asarray(scaled_counts.sum(axis=1)).ravel()
    hist = np.bincount(row_counts, weights=scaled_row_sums)
    noise = hist[1]
    arr = hist[2:]
    if combi:
        n_values = np.arange(2, len(hist))
        scaled = arr * comb(n_values, 2, exact=True)
        cohesion = np.sum(scaled)
        return cohesion / (noise + cohesion)
    else:
        cohesion = np.sum(arr)
        return cohesion / (noise + cohesion)

def raw_cohesion(counts, combi=False):
    hist = np.bincount(counts)
    noise = hist[1]
    arr = hist[:2]
    if combi:
        n_values = np.arange(2, len(hist))
        scaled = arr * comb(n_values, 2, exact=True)
        cohesion = np.sum(scaled)
        return cohesion / (noise + cohesion)
    else:
        cohesion = np.sum(arr)
        return cohesion / (noise + cohesion)



@jit(nopython=True)
def fast_kl_numba(ref_keys, ref_probs, tar_keys, tar_probs):
    i, j = 0, 0
    p_sum, q_sum = 0.0, 0.0
    
    # First pass: find intersection and sum
    p_temp = []
    q_temp = []
    
    while i < len(ref_keys) and j < len(tar_keys):
        if ref_keys[i] == tar_keys[j]:
            p_temp.append(ref_probs[i])
            q_temp.append(tar_probs[j])
            p_sum += ref_probs[i]
            q_sum += tar_probs[j]
            i += 1
            j += 1
        elif ref_keys[i] < tar_keys[j]:
            i += 1
        else:
            j += 1
    
    if len(p_temp) == 0:
        return np.inf

    # Compute KL with normalization
    kl = 0.0
    for k in range(len(p_temp)):
        p_norm = p_temp[k] / p_sum
        q_norm = q_temp[k] / q_sum
        kl += p_norm * np.log2(p_norm / q_norm)
    
    return kl


@jit(nopython=True)
def fast_overlap(ref_tids, tar_tids):
    """Fast merge-based intersection on sorted arrays"""
    i, j = 0, 0
    count = 0
    
    while i < len(ref_tids) and j < len(tar_tids):
        if ref_tids[i] == tar_tids[j]:
            count += 1
            i += 1
            j += 1
        elif ref_tids[i] < tar_tids[j]:
            i += 1
        else:
            j += 1
    
    if count == 0:
        return np.inf
    return count / len(ref_tids)

@jit(nopython=True)
def scale_coo(coo_row, coo_col, coo_data, indices, weights, adj="min", sym=False):

    max_idx = max(max(coo_col), max(coo_row), max(indices))
    weight_map = np.zeros(max_idx + 1)
    
    for k in range(len(indices)):
        weight_map[indices[k]] = weights[k]

    mod_idx = set(indices)
    for i in range(len(coo_row)):
        row = coo_row[i]
        if row in mod_idx:
            col = coo_col[i]
            if col in mod_idx:
                if sym:
                    if adj=="min":
                        w = min(weight_map[row], weight_map[col])
                    if adj=="avg":
                        w = (weight_map[row] + weight_map[col]) / 2
                    if adj=="hmean":
                        w = (2 * weight_map[row] * weight_map[col]) / (weight_map[row] + weight_map[col])
                else:
                    w = weight_map[col]
                coo_data[i] *= w

