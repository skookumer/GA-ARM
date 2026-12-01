
from genetic_optimizer import Gen_Optimizer
from modules import power_iterate, fast_kl_numba, fast_overlap, compute_cohesion, raw_cohesion, scale_coo_asym, scale_coo_sym
import pandas as pd
import numpy as np

from itertools import combinations, chain
from functools import reduce
from joblib import Parallel, delayed
from concurrent.futures import ThreadPoolExecutor
import random

from scipy.sparse import spmatrix, csr_matrix, save_npz, load_npz, diags
from scipy.stats import hmean
import matplotlib.pyplot as plt
import time
from numba import jit
import fim
import seaborn as sns
import json
from pathlib import Path
import os


class NSGA_miner(Gen_Optimizer):

    def __init__(self, mode=None, k_range=(2, 10), batch_size=8, conv_limit=100, EP={}, subdir=None, cmode="random", init_method="uniform", **kwargs):
        if subdir is not None:
            self.subdir = subdir
        
        super().__init__(**kwargs)

        self.init_method=init_method
        self.cmode = cmode
        self.EP = EP
        self.k_range = k_range
        self.batch_size=batch_size
        self.status = False
        self.weights_name = "ep_weights.jsonl"

        dense_name = f"{self.filename}_tidset_dense.parquet"
        self.memo_path = self.memo_path / "miner"
        dense_path = self.path / dense_name
        if not dense_path.exists():
            print("initializing matrices")

            matrix = self.loader.load(self.filename)#[:10000]
            matrix_T = matrix.transpose()
            matrix_T = matrix_T.tocsr()

            indices = matrix_T.indices
            indptr = matrix_T.indptr
            n_rows = matrix_T.shape[0]

            tidset_dense = []
            for i in range(n_rows):
                start_idx = indptr[i]
                end_idx = indptr[i+1]

                tids = indices[start_idx:end_idx]
                tidset_dense.append({"product_id": i, "tids": tids, "len": len(tids)})
            
            dense_df = pd.DataFrame(tidset_dense)
            dense_df.to_parquet(self.path / dense_name)

        tidset_dense = pd.read_parquet(self.path / dense_name)
        tidset_dense['tids'] = tidset_dense['tids'].apply(np.array)

        self.tidset_dense = tidset_dense.set_index("product_id")
        db_sparse = self.loader.load(self.filename)#[:10000]
        db_sparse /= db_sparse.sum(axis=0)
        self.N = db_sparse.sum()

        sups = np.array((db_sparse > 0).sum(axis=0)).flatten()
        minsup_cols = np.where(sups >= self.minsup)[0]

        self.db_sparse = db_sparse.tocsc()
        self.pid_map = pd.read_parquet(self.path / "hot_map_products.parquet")
        pdist = np.array(db_sparse.sum(axis=0)).flatten() / self.N
        pdist += self.smoothing_alpha
        # self.pdist = pdist / pdist.sum() #matching the size of pdist based on minsup
        self.pdist = pdist[minsup_cols] / pdist[minsup_cols].sum()
        self.item_id_range = minsup_cols #db_sparse.shape[1]


        coocms = ["p", "r"]
        self.coocms = {}
        for mat in coocms:
            coocm_path = self.path / f"coocm_{mat}.npz"

            if not coocm_path.exists():
                print(f"generating {mat}")
                s = time.time()
                db_sparse_raw = self.loader.load(self.filename)
                coocm = db_sparse_raw.T @ db_sparse_raw
                if mat == "p":
                    coocm = coocm.multiply(1 / coocm.diagonal()[:, None]) #normalize by the diagonal (item popularity)
                coocm.setdiag(0)
                e = time.time()
                print("coocm generated", e-s, "s")
                save_npz(coocm_path, coocm)

            
            matrix = load_npz(coocm_path).tocsr()
            self.coocms[mat] = matrix    


        if mode == "test":
            self.items = self.high_item_ids
            self.pdist = np.full(len(self.high_item_ids), 1) / len(self.high_item_ids)
            self.uniform = True
            self.testmode = True
        else:
            self.items = self.item_id_range
            self.testmode = False

    def load_coocm(self):
        path = Path(__file__).parent / "experiments" / f"experiment_{self.subdir}"
        path.mkdir(parents=True, exist_ok=True)
        self.memo_path = path

        runs = sorted([file for file in os.listdir(self.memo_path) if file.startswith("popn")],
                           key=lambda x: int(x.split("_")[1].split(".")[0]))
        
        if len(runs) > 0:
            with open(self.memo_path / runs[-1], "r", encoding="utf-8") as f:
                line = f.readlines()[-1]
                data = json.loads(line)
            is_finished = data["finished"]

            if is_finished:
                self.run = len(runs) + 1
                print("starting new run:", self.run)
            else:
                self.run = len(runs)
                print("resuming run:", self.run)
        else:
            self.run = 1
            print("initializing first run")
        
        if self.run != 1:
            self.coocm = load_npz(self.memo_path / "coocm.npz").tocsr()
            


    
    def init_coocm(self):
        
        def column_scale_normalize(weights, matrix):
            indices = list(weights.keys())
            scalars = list(weights.values())
            submatrix = matrix[np.ix_(indices, indices)]
            submatrix = submatrix @ np.diag(scalars)
            matrix[np.ix_(indices, indices)] = submatrix
            return matrix


        '''set up the pathing for experiments and load the co-occurrence matrix'''
        if self.subdir != None:
            path = Path(__file__).parent / "experiments" / f"experiment_{self.subdir}"
            path.mkdir(parents=True, exist_ok=True)
            self.memo_path = path

            runs = sorted([file for file in os.listdir(self.memo_path) if file.startswith("popn")],
                           key=lambda x: int(x.split("_")[1].split(".")[0]))
            if len(runs) > 0:
                with open(self.memo_path / runs[-1], "r", encoding="utf-8") as f:
                    line = f.readlines()[-1]
                    data = json.loads(line)
                is_finished = data["finished"]

                if is_finished:
                    self.run = len(runs) + 1
                    print("starting new run:", self.run)
                else:
                    self.run = len(runs)
                    print("resuming run:", self.run)
            else:
                self.run = 1
                print("initializing first run")

            if self.run != 1: #and len(self.EP) == 0:
                with open(self.memo_path / self.weights_name, "r", encoding="utf-8") as f:
                    ep_weights = json.load(f)
                self.EP = {key: np.array(ep_weights[key]) for key in ep_weights}

                epw = {key: np.array(ep_weights[key]) for key in ep_weights}
                epw = {key: max(np.prod(1 - epw[key]), 1e-10) for key in epw if epw[key].sum() > 0}

                print("scaling matrices")

                c = self.coocms["p"].tocoo()
                scale_coo_asym(c.row, c.col, c.data, np.array(list(epw.keys()), dtype=np.uint16), np.array(list(epw.values()), dtype=np.float64))
                self.coocms["p"] = c.tocsr()

                print("scaled P", self.coocms["p"].shape)

                c = self.coocms["r"].tocoo()
                scale_coo_sym(c.row, c.col, c.data, np.array(list(epw.keys()), dtype=np.uint16), np.array(list(epw.values()), dtype=np.float64))
                self.coocms["r"] = c.tocsr()
                print(self.coocms["r"])
                input()

                print("scaled R", self.coocms["r"].shape)

                # indices = np.array(list(ep_weights.keys()), dtype=int)
                # weight_array = np.array(list(ep_weights.values()))
                # weights = np.prod(1 - weight_array, axis=1)
                # submatrix = coocm[np.ix_(indices, indices)]
                # submatrix = submatrix @ diags(weights)
                # coocm = coocm.tolil()
                # coocm[np.ix_(indices, indices)] = submatrix

                # self.coocm = coocm.tocsr()
                print("reloaded weights from previous runs")

                # indices = np.array(list(ep_weights.keys()), dtype=int)
                # weight_array = np.array(list(ep_weights.values()))
                # weights = np.prod(1 - weight_array, axis=1)
                # sub_old = coocm[indices, :][:, indices]
                # D = diags(weights)
                # sub_new = D @ sub_old @ D
                # delta = sub_new - sub_old

                # row_loc, col_loc, values = find(delta)
                # patch = coo_matrix((values, (indices[row_loc], indices[col_loc])), shape=coocm.shape).tocsr()

                # self.coocm = coocm + patch

            # elif len(self.EP) != 0:
            #     coocm = self.coocm.tocsc()
            #     weights = np.ones(coocm.shape[1])
            #     for key, weight in self.EP.items():
            #         weights[int(key)] = 1 - weight
            #     self.coocm = column_scale_normalize(weights, coocm)
            #     print("normalized columns from iteration")


    def get_itemset_support_basic(self, ivec, names=False):
        '''
        this retrieves the smallest product from the dense dataframe to get specfific indices
        to check in the CSR matrix columns. This avoids having to iterate through the whole sparse
        matrix
        '''
        if names:
            pid_series = self.pid_map.set_index("col_id").loc[product_ids, "product_id"]
            names = self.loader.product_names_df.loc[pid_series, 'product_name']

        if isinstance(ivec, spmatrix):
            product_ids = ivec.indices
        else:
            product_ids = ivec
        
        iset_df = self.tidset_dense.loc[product_ids, ["tids", "len"]]

        if len(product_ids) > 1:
            min_prod = iset_df["len"].idxmin()
            tids = iset_df.loc[min_prod, "tids"]

            #try:
            sparse_rows = self.db_sparse[:, product_ids].tocsr()
            sparse_filtered = sparse_rows[tids, :]
            # except:
            #     print("SIMPLE SPARSE ERROR\n", product_ids, tids, iset_df)
            #     input()
            binary_intersection = sparse_filtered.sign()
            cap = np.where(binary_intersection.getnnz(axis=1) == binary_intersection.shape[1])[0]
            if len(cap) > 0:
                # counts = sparse_filtered[cap, :].sum(axis=1).A1
                counts = sparse_filtered[cap, :].min(axis=1).A.flatten()
                filtered_tids = tids[cap]
                return product_ids, np.array(filtered_tids), np.array(counts)
            else:
                return product_ids, [], []
        else:
            tids = iset_df["tids"].iloc[0]
            sparse_rows = self.db_sparse[:, product_ids]
            sparse_filtered = sparse_rows[tids, :]
            return product_ids, tids, sparse_filtered.A.flatten()


    def update_memo_2(self, key, tids=[], counts=[]):
        tids = np.array(tids)
        counts = np.array(counts)
        sort_idx = np.argsort(tids)
        self.m2[key] = {
                        "tids": np.array(tids)[sort_idx], 
                        "counts": np.array(counts)[sort_idx], 
                        "sum": int(counts.sum()), 
                        "cycle": self.cycle
                    }


    def get_itemset_support(self, pfx_key, ivec, names=False):
        '''
        this retrieves the smallest product from the dense dataframe to get specfific indices
        to check in the CSR matrix columns. This avoids having to iterate through the whole sparse
        matrix
        '''
        if names:
            pid_series = self.pid_map.set_index("col_id").loc[product_ids, "product_id"]
            names = self.loader.product_names_df.loc[pid_series, 'product_name']
            print(names)

        if isinstance(ivec, spmatrix):
            product_ids = ivec.indices
        else:
            product_ids = ivec


        if len(pfx_key) > 0 and len(product_ids) > 0:
            iset_df = self.tidset_dense.loc[product_ids, ["tids", "len"]]
            pfx = self.m2[pfx_key]
            key_all = tuple(sorted(product_ids + pfx_key))

            min_prod = iset_df["len"].idxmin()
            tids = np.intersect1d(iset_df.loc[min_prod, "tids"], pfx["tids"])
            pfx_counts = pfx["counts"][np.searchsorted(pfx["tids"], tids)]

            sparse_rows = self.db_sparse[:, product_ids].tocsr()
            sparse_filtered = sparse_rows[tids, :]
            binary_intersection = sparse_filtered.sign()
            cap = np.where(binary_intersection.getnnz(axis=1) == binary_intersection.shape[1])[0]
            if len(cap) > 0:
                # iset_counts = sparse_filtered[cap, :].sum(axis=1).A1
                counts = np.minimum(sparse_filtered[cap, :].min(axis=1).A.flatten(), pfx_counts[cap])
                filtered_tids = tids[cap]
                self.update_memo_2(key_all, filtered_tids, counts)
            else:
                self.update_memo_2(key_all)
        elif len(pfx_key) > 0 and len(product_ids) == 0:
            pfx = self.m2[pfx_key]
            self.update_memo_2(pfx, np.array(pfx["tids"]), np.array(pfx["counts"]).min(axis=1))
        elif len(pfx_key) == 0 and len(product_ids) > 1:
            product_ids, tids, counts = self.get_itemset_support_basic(product_ids)
            self.update_memo_2(product_ids, tids, counts)
        else:
            try:
                iset_df = self.tidset_dense.loc[product_ids, ["tids", "len"]]
                tids = iset_df["tids"].iloc[0]
                sparse_rows = self.db_sparse[:, product_ids]
                sparse_filtered = sparse_rows[tids, :]
                self.update_memo_2(product_ids, tids, sparse_filtered.A.flatten())
            except:
                print("FAILED")
                print(product_ids)
                print(iset_df)
                input()


    def get_metrics(self, ivec, i):

        '''
        use combos specified in i and find the highest-confidence rule in the itemset.
        This rule is assumed to be definitive of the itemset
        '''

        if isinstance(ivec, spmatrix):
            product_ids = ivec.indices
        else:
            product_ids = ivec
        
        ants = {}
        for r in range(min(i, len(product_ids) - 1), 0, -1):
            combos = combinations(product_ids, r)
            for ant_key in combos:
                if ant_key not in self.m2:
                    self.get_itemset_support(tuple(), ant_key)
                ants[ant_key] = self.m2[ant_key]["sum"]
        sup_all = self.m2[product_ids]["sum"]
        ant_key, sup_ant = min(ants.items(), key=lambda x: x[1]) #select the lowest_support antecedent to get highest-confidence rule
        coq_key = tuple(x for x in product_ids if x not in set(ant_key))
        if coq_key not in self.m2:
            self.get_itemset_support(tuple(), coq_key)
        sup_coq = self.m2[coq_key]["sum"]

        if sup_all != 0 and sup_ant != 0 and sup_coq != 0:

            # ind_sups = []
            # for i in range(len(product_ids)):
            #     ind_sups.append(self.m2[product_ids[i]])
            
            # x = sum(ind_sups)
            # sup_ent = -np.sum([(sup / x) * np.log2(sup / x)  for sup in ind_sups]) / np.log2(len(ind_sups))


            self.m1[product_ids] = {"tag": (ant_key, coq_key),
                                    "sup": sup_all,
                                    # "sup_ent": sup_ent,
                                    "jacc": sup_all / (sup_ant + sup_coq - sup_all),
                                    "conf": (sup_all / sup_ant),
                                    "kulc": (sup_all * (sup_ant + sup_coq)) / (2 * sup_ant * sup_coq),
                                    "lift": (sup_all * self.N) / (sup_coq * sup_ant), 
                                    "length": -len(product_ids),
                                    "cycle": self.cycle
                                    }
    
    def compute_itemset_fitness(self, ivec, i):

        '''
        prefix-enabled miner that attempts to use solved combinations as much as possible
        '''

        def intersect_memoized(k1, k2):
            cap_name = tuple(sorted(k1 + k2))
            t1 = self.m2[k1]
            t2 = self.m2[k2]
            tids1 = t1["tids"]
            tids2 = t2["tids"]
            self.m2[k1]["cycle"] = self.cycle
            self.m2[k1]["cycle"] = self.cycle

            cap_tids = np.intersect1d(tids1, tids2)

            if len(cap_tids) > 0:
                try:
                    cap_counts = np.minimum(t1["counts"][np.searchsorted(tids1, cap_tids)],
                                            t2["counts"][np.searchsorted(tids2, cap_tids)])
                except:
                    print("PREFIX COMBI FAILURE", k1, k2, "\n")
                    print(f"tids1 (len={len(tids1)}): {tids1}")
                    print(f"tids2 (len={len(tids2)}): {tids2}")
                    print(f"counts1 (len={len(t1['counts'])}): {t1['counts']}")
                    print(f"counts2 (len={len(t2['counts'])}): {t2['counts']}")
                    print(f"cap_tids (len={len(cap_tids)}): {cap_tids}")
                    print(f"tids1 sorted? {np.all(tids1[:-1] <= tids1[1:])}")
                    print(f"tids2 sorted? {np.all(tids2[:-1] <= tids2[1:])}")

                    print("\nTable 1:")
                    print(pd.DataFrame({"tids": tids1, "counts": t1["counts"]}))
                    print("\nTable 2:")
                    print(pd.DataFrame({"tids": tids2, "counts": t2["counts"]}))
                    input()
            else:
                cap_counts = np.array([])
            self.update_memo_2(cap_name, cap_tids, cap_counts)
            return cap_name

        if isinstance(ivec, spmatrix):
            key = ivec.indices
        else:
            key = ivec
        
        #check if fitness has been calculated
        if key in self.m1:
            return self.m1[key]
        
        #check if any subsets have been computed
        original_key = key
        subset_tids = []
        key = list(key)
        if len(key) > 1 and len(key) <= 10:
            k = i #reduced this to i=3 because worried about combinatorial explosion
            while  k > 0 and len(key) > 1:
                found = False
                subsets = combinations(key, k)
                for subset in subsets:
                    if subset in self.m2:
                        if len(self.m2[subset]["tids"]) > 0:
                            subset_tids.append(subset)
                            for item in subset:
                                key.remove(item)
                            found = True
                            break
                if found == False:
                    k -= 1
        key = tuple(key)
        
        if len(subset_tids) > 0:
            prefix = reduce(intersect_memoized, subset_tids)
        else:
            prefix = tuple()

        if self.toprint:
            print("P", prefix, "K", key, "ORIG", original_key)

        if len(key) > 0:
            self.get_itemset_support(prefix, key)
        if len(original_key) > 1:
            self.get_metrics(original_key, i)
    

    def get_batch(self, subjects, n):
        i = 0
        batches = []
        batch = []
        while i < len(subjects):
            batch.append(subjects[i])
            if i % n == 0:
                batches.append(batch.copy())
                batch = []
            i += 1
        return batches

    def batch_fitness(self):
            
            n = len(self.popn) // self.batch_size
            batches = self.get_batch(self.popn, n)
            
            results = Parallel(n_jobs=-1)(
                delayed(self.compute_irange_fitness)(self.metrics, self.coocms["r"], self.cycle, self.tidset_dense, self.db_sparse, batch, self.toprint) 
                for batch in batches
            )
            
            [self.m1.update(batch) for batch in results]


    @staticmethod
    def compute_irange_fitness(metrics, coocm, cycle, tidset_dense, db_sparse, individuals, toprint):

        result = {}
        for individual in individuals:

            if len(individual) != len(np.unique(individual)):
                print("DUPLICATE")
            n = len(individual)

            tidlist = [tidset_dense.loc[item, "tids"] for item in individual if item]
            tids, counts = np.unique(np.concatenate(tidlist), return_counts=True)

            result[individual] = {"tid_arr": np.column_stack([tids, counts]),
                                    "length": n,
                                    "neg_length": -(n ** 2),
                                    "tidcount": len(tids),
                                    "neg_tid_prop": -len(tids) / db_sparse.shape[0],
                                    "neg_item_prop": -n / db_sparse.shape[1],
                                    "smoothing": 0,
                                    "cycle": cycle}

            if "cohesion" in metrics:
                result[individual]["cohesion"] = compute_cohesion(db_sparse, individual, tids)
            if "combi_cohesion" in metrics:
                result[individual]["combi_cohesion"] = compute_cohesion(db_sparse, individual, tids, combi=True)
            if "raw_cohesion" in metrics:
                result[individual]["raw_cohesion"] = raw_cohesion(counts)
            if "raw_combi_cohesion" in metrics:
                result[individual]["raw_combi_cohesion"] = raw_cohesion(counts, combi=True)


            
            laplacian_metrics = {"fiedler", "norm_fiedler", "spec_gap", "alg_con", "bathtub", "sink"}
            normalized_metrics= {"norm_fiedler", "alg_con", "bathtub", "sink"}
            if set(metrics) & laplacian_metrics:
                subgraph = coocm[np.ix_(individual, individual)].toarray()
                D = np.diag(subgraph.sum(axis=1))
                L = D - subgraph
                egvs = np.linalg.eigvalsh(L)
                if "fiedler" in metrics:
                    fiedler = -egvs[1] / n
                    result[individual]["fiedler"] = fiedler
                if "spec_gap" in metrics:
                    gap = egvs[1] - egvs[0]
                    result[individual]["gap"] = gap
                if set(metrics) & normalized_metrics:
                    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(np.diag(D), 1e-10)))
                    L_norm = D_inv_sqrt @ L @ D_inv_sqrt
                    egvs = np.linalg.eigvalsh(L_norm)
                    if "norm_fiedler" in metrics:
                        f = 2 - 2 ** ((1 - egvs[1]) ** 2)
                        result[individual]["norm_fiedler"] = f
                    if "alg_con" in metrics:
                        alg_con = egvs[1] / egvs[-1]
                        result[individual]["alg_con"] = alg_con
                    if "bathtub" in metrics:
                        f = 2 - 2 ** ((1 - egvs[1]) ** 2)
                        a = egvs[1] / egvs[-1]
                        score = 2 / (1/f + 1/a)
                        result[individual]["bathtub"] = score
                    if "sink" in metrics:
                        f = 2 - 2 ** ((1 - egvs[1]) ** 2)
                        a = egvs[1] / egvs[-1]
                        c = compute_cohesion(db_sparse, individual, tids)
                        score = 3 / (1/f + 1/a + 1/c)
                        result[individual]["sink"] = score
                    
            if toprint:
                print("tids", len(tids))
                print("items", len(individual))
        return result


    @staticmethod
    def niche_penalize(individuals, EP, metrics):

        ep_keys = {key for key in EP if sum(EP[key]) > 0}

        result = {}
        for individual in individuals:
            ikeys = set(individual)
            overlap = ep_keys & ikeys
            if "overlap_strength" in metrics:
                overlap_strength = hmean([1 - np.prod(1 - EP[key]) for key in overlap])
                result[individual]["overlap_strength"] = overlap_strength

        return result


            


    def compute_alphas(self):

        def compute_divergences(i, spm, fast_kl_numba):
            """
            Computes KL divergence between reference row i and all other rows.
            spm: Normalized CSR matrix (where each row's data sums to 1.0)
            """
            # 1. Extract reference components (keys/indices and probs/data)
            ref_start = spm.indptr[i]
            ref_end = spm.indptr[i+1]
            ref_keys = spm.indices[ref_start:ref_end]
            ref_probs = spm.data[ref_start:ref_end]
            
            divergences = np.zeros(spm.shape[0])
            
            # 2. Iterate through the population (the "mask" is j != i)
            for j in range(spm.shape[0]):
                if i == j:
                    divergences[j] = 0.0
                    continue
                    
                # 3. Extract target components
                tar_start = spm.indptr[j]
                tar_end = spm.indptr[j+1]
                tar_keys = spm.indices[tar_start:tar_end]
                tar_probs = spm.data[tar_start:tar_end]
                
                # 4. Call your Numba two-pointer function
                divergences[j] = fast_kl_numba(ref_keys, ref_probs, tar_keys, tar_probs)
            
            idx = np.argmin(divergences)
            
            return np.argmin(divergences)
        

        all_elements = np.concatenate(self.popn) 
        min_idx = all_elements.min()
        max_idx = all_elements.max()
        num_cols = int(max_idx - min_idx + 1)

        data = []
        indices = []
        indptr = [0]

        for survivor in self.popn:
            indices.extend(np.array(survivor) - min_idx)
            data.extend([1] * len(survivor))
            indptr.append(len(indices))

        spm = csr_matrix((data, indices, indptr), shape=(len(self.popn), num_cols))

        in_circulation = len(np.unique(spm.indices))
        coverage = in_circulation / self.db_sparse.shape[1]
        print("item coverage", coverage)

        average_items = np.mean([self.m1[entry]["length"] for entry in self.m1])
        print("avg overlap", average_items / in_circulation)

        intersection = (spm @ spm.T).toarray()
        row_sums = spm.getnnz(axis=1)
        union = row_sums[:, None] + row_sums[None, :] - intersection
        j_matrix = intersection / union
        tri_indices = np.triu_indices(j_matrix.shape[0], k=1)
        mean_similarity = np.mean(j_matrix[tri_indices])
        print("mean j_similarity", mean_similarity)

        adj_j = j_matrix - np.eye(j_matrix.shape[0])
        nearest_neighbor_sims = np.max(adj_j, axis=1)
        mean_nn_similarity = np.mean(nearest_neighbor_sims)
        print("mean neighbor similarity", mean_nn_similarity)

        # row_sums = spm.getnnz(axis=1).reshape(-1, 1)
        # popn_dist = spm.multiply(1.0 / (row_sums + 1e-10))

        # results = Parallel(n_jobs=-1)(delayed())

        
        # m1_dict = {s: self.m1[s] for s in survivors}

        # results = Parallel(n_jobs=-1)(
        #     delayed(compute_divergences)(i, survivors, m1_dict, fast_kl_numba)
        #     for i in range(len(survivors))
        # )

        # # Build matrix
        # divergences = np.full((len(survivors), len(survivors)), np.inf)
        # for i, divs in results:
        #     divergences[i] = divs

        # pair_indices = {i: np.argmin(divergences[i]) for i in range(len(survivors))}

        name = "mdata.jsonl"
        with open(self.memo_path / name, "a", encoding="utf-8") as f:
            f.write(json.dumps({"run": self.run,
                                "cycle": self.cycle,
                                "item_coverage": coverage,
                                "avg_len": average_items / in_circulation,
                                "mean_j_similarity": mean_similarity,
                                "mean_neighbor_similarity": mean_nn_similarity}) + "\n")




    def cross_mutate(self, survivors):

        if self.toprint:
            print("crossing parents")

        def choose_nonredundant_random(n, child, coocm=self.coocms["p"], smoothing_alpha=self.smoothing_alpha, uniform=self.uniform):
            rows = coocm[child, :]
            row_mask = np.asarray(rows.sum(axis=0)).ravel()
            row_mask[child] = 0
            child += self.select_individuals(row_mask, n, coocm, smoothing_alpha, uniform, avoid=child.copy())
            return child
                
        def make_child(p, q, r, u):

            sd = abs(len(p) - len(q)) / 4 + 1.0
            mean = (len(p) + len(q)) / 2
            l = int(np.random.normal(mean, sd))
            l = max(2, l)

            # l = np.random.choice([len(p), len(q), len(p) - 1, len(p) + 1, len(q) - 1, len(q) + 1])
            # l = len(r) + min(len(p - r), len(q - r))
            if l > len(r):
                child = [np.uint16(k) for k in r]
                remainder = l - len(child)

                if remainder < len(u) and remainder > 0:
                    child.extend(np.random.choice(u, remainder, replace=False))
                else:
                    child.extend(u)
                    child = choose_nonredundant_random(remainder, child)
            elif l <= len(r):
                child = list(np.random.choice(r, l, replace=False))
            return child


        def crossover(p, q, lam):
            children = []
            p = set(p)
            q = set(q)
            r = (p & q)
            u = list((p | q) - r)
            n_children = np.random.poisson(lam=lam)
            for i in range(n_children):
                child = make_child(p, q, list(r), u)
                children.append(child)
            return children

        def randomize_parents(survivors, lam=2):
            random.shuffle(survivors)

            offspring = []
            for i in range(0, len(survivors) - 1, 2):
                p = survivors[i]
                q = survivors[i + 1]
                children = crossover(p, q, lam=lam)
                offspring.extend(children)
            return offspring
        

        def closest_parents(survivors):
            

            def compute_overlap(i, survivors, m1_dict, fast_overlap):
                ref_tids = m1_dict[survivors[i]]["tid_arr"][:, 0]
                divergences = []

                for j in range(len(survivors)):
                    if i != j:
                        tar_tids = m1_dict[survivors[j]]["tid_arr"][:, 0]
                        score = fast_overlap(ref_tids, tar_tids)
                    else:
                        score = np.inf
                    divergences.append(score)
                
                return i, np.array(divergences)


            m1_dict = {s: self.m1[s] for s in survivors}

            results = Parallel(n_jobs=-1)(
                delayed(compute_overlap)(i, survivors, m1_dict, fast_overlap)
                for i in range(len(survivors))
            )

            # Build matrix
            divergences = np.full((len(survivors), len(survivors)), np.inf)
            for i, divs in results:
                divergences[i] = divs

            pair_indices = {i: np.argmin(divergences[i]) for i in range(len(survivors))}

            offspring = []            
            for p in pair_indices:
                children = crossover(survivors[p], survivors[pair_indices[p]])
                offspring.extend(children)
            return offspring
        
        def batch_mutate(batch, coocm=self.coocms["p"], smoothing_alpha=self.smoothing_alpha * 2, uniform=self.uniform):
            
            offspring = []
            for child in batch:
                offspring.append(choose_nonredundant_random(batch[child], list(child), coocm, smoothing_alpha, uniform))
            return offspring
        


            
        '''ACTUAL FUNCTION------------------------------------------------------------------'''
        if self.cmode == "random":
            offspring = randomize_parents(survivors)
        elif self.cmode == "closest":
            offspring = closest_parents(survivors)
        elif self.cmode == "elite":
            k = self.pop_cap // 2
            k += k % 2
            offspring = randomize_parents(survivors[:k], lam=4)

        if self.toprint:
            print("mutating the children")
        to_mutate = np.arange(len(offspring))

        k_values = {}
        for i in to_mutate:
            k = 0
            muts = round(self.mut_rate * len(offspring[i]))
            b = random.random()
            for j in range(muts):
                if random.random() < b and len(offspring[i]) > 2:
                    offspring[i].remove(np.random.choice(offspring[i]))
                else:
                    k += 1
            if k > 0:
                k_values[tuple(offspring[i])] = k

        n = len(k_values) // (self.batch_size * 2)
        if n == 0:
            n = 1
        batches = self.get_batch(list(k_values.keys()), n)
        keyed_batches = []
        for batch in batches:
            batch_dict = {}
            for key in batch:
                batch_dict[key] = k_values[key]
            keyed_batches.append(batch_dict.copy())

        offspring = Parallel(n_jobs=-1)(delayed(batch_mutate)(batch) for batch in keyed_batches)

        sorted_children = [tuple(sorted(child)) for batch in offspring for child in batch]
        self.popn = survivors + sorted_children


    @staticmethod
    def select_individuals(mask, k, coocm, smoothing_alpha, uniform, avoid=None):
        if avoid is None:
            avoid = []
        # if uniform:
        #     if mask.dtype != bool:
        #         mask = mask.astype(bool)
        #     idx = np.uint16(np.random.choice(np.where(mask)[0]))
        #     row_mask = np.zeros(len(mask), dtype=bool)
        #     row_mask[coocm[idx].indices] = True
        #     new_mask = mask | row_mask
        # else:
        idx = np.uint16(np.random.choice(len(mask), p=mask/mask.sum()))
        row_mask = np.asarray(coocm[idx].toarray()).ravel()
        if smoothing_alpha != 0:
            row_mask[row_mask != 0] += smoothing_alpha
        new_mask = mask * row_mask
        x = new_mask.sum()
        if not np.isnan(new_mask.sum()) and x > 0 and k > 1:
            new_mask /= x
            avoid += [idx]
            new_mask[avoid] = 0
            next_ind = NSGA_miner.select_individuals(new_mask, k - 1, coocm, smoothing_alpha, uniform, avoid)
        else:
            return [idx]
        return [idx] + next_ind
    


    def init_popn(self):

        def batch_gen(kvec, weights, coocm=self.coocms["p"], salph=self.smoothing_alpha, unif=self.uniform):
            individuals = []
            for k in kvec:
                ivec = self.select_individuals(mask=weights, k=k, coocm=coocm, smoothing_alpha=salph, uniform=unif)
                individuals.append(tuple(sorted(ivec)))
            return individuals



        if self.init_method == "uniform":
            weights = np.ones(self.coocms["p"].shape[0])
            weights /= weights.sum()
        elif self.init_method in ["p", "r"]:
            matrix = self.coocms[self.init_method]
            weights = power_iterate(matrix)

        pvec = [np.random.randint(self.k_range[0], self.k_range[1] + 1) for _ in range(self.pop_cap)]

        n = len(pvec) // self.batch_size
        batches = self.get_batch(pvec, n)

        population = Parallel(n_jobs=-1)(delayed(batch_gen)(batch, weights) for batch in batches)
        return [individual for batch in population for individual in batch]
    

    '''--------------------------auxiliary functions--------------------------'''

    def write_rules_csv(self):

        self.load_memos(u=1)
        data = self.m1

        prod_map = pd.read_parquet(self.path / "hot_map_products.parquet")
        prod_names = pd.read_csv(self.path.parent / "instacart_data" / "products.csv")

        pts = []
        for key in data:
            ant_ids = [prod_map[prod_map["col_id"] == id]["product_id"].iloc[0] for id in data[key]["tag"][0]]
            coq_ids = [prod_map[prod_map["col_id"] == id]["product_id"].iloc[0] for id in data[key]["tag"][1]]
            ant_names = [prod_names[prod_names["product_id"] == pid]["product_name"].iloc[0] for pid in ant_ids]
            coq_names = [prod_names[prod_names["product_id"] == pid]["product_name"].iloc[0] for pid in coq_ids]

            pts.append({"antecedent": data[key]["tag"][0],
                        "consequent": data[key]["tag"][1],
                        "ant_name": ant_names,
                        "coq_name": coq_names,
                        "support": data[key]["sup"], 
                        "confidence": data[key]["conf"], 
                        "lift": data[key]["lift"],
                        "iteration": data[key]["cycle"]
                        })
        
        df = pd.DataFrame(pts)
        df.to_csv(self.memo_path / "NSGA_rules.csv", index=False)
    
    def dot_plot_popn(self, order_sup=True):

        if order_sup:
            mapping = self.get_support_mapping()
                
        popn, cyc = self.load_popn(return_obj=False)

        #flatten popn
        cycles = []
        for i in range(len(popn)):
            if order_sup:
                array = np.array(list(chain.from_iterable(popn[i])))
                remap = np.array([mapping[val] for val in array if val in mapping])
                cycles.append(remap)
            else:
                cycles.append(np.array(list(chain.from_iterable(popn[i]))))


        fig, ax = plt.subplots(figsize=(12, 8))

        for i in range(len(popn)):
            ax.scatter(cycles[i], np.full(len(cycles[i]), i), alpha=.5, s=20)

        ax.set_xlabel('Value')
        ax.set_ylabel('Cycle')
        ax.set_title('Gene Map')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


    def kde_plot_popn(self, order_sup=True):

        from sklearn.neighbors import KernelDensity

        if order_sup:
            mapping = self.get_support_mapping()
                    
        popn, cyc = self.load_popn(return_obj=False)

        #flatten popn
        cycles = []
        for i in range(len(popn)):
            if order_sup:
                array = np.array(list(chain.from_iterable(popn[i])))
                remap = np.array([mapping[val] for val in array if val in mapping])
                cycles.extend(remap)
            else:
                cycles.extend(np.array(list(chain.from_iterable(popn[i]))))

        cycles = np.array(cycles[:-1])

        # Create uniform kernel KDE (tophat = uniform)
        kde = KernelDensity(kernel='linear', bandwidth=1.0)
        kde.fit(cycles.reshape(-1, 1))

        # Evaluate on grid
        x_range = np.linspace(cycles.min(), cycles.max(), 1000)
        log_density = kde.score_samples(x_range.reshape(-1, 1))
        density = np.exp(log_density)

        # Plot
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(x_range, density, linewidth=2)
        ax.fill_between(x_range, density, alpha=0.3)
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        ax.set_title('Gene Distribution KDE')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    
    def iiid_plot_popn(self):
        import plotly.graph_objects as go

        self.load_memos(u=1)
        data = self.m1

        pts = []
        for key in data:
            pts.append(((np.log(data[key]["sup"])), data[key]["conf"], np.log(data[key]["lift"])))

        support, confidence, lift = zip(*pts)

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        img = ax.scatter(support, confidence, lift, color="blue", cmap='PuBu', marker='o', alpha=0.9)

        ax.set_xlabel('Log(Support)')
        ax.set_ylabel('Confidence')
        ax.set_zlabel('Log(Lift)')
        ax.set_title('Association Rules: Support vs Confidence vs Lift')
        # fig.colorbar(img, ax=ax, label='Lift')

        plt.show()
    
    def test_miner(self, i, k, j, toprint=False):
        self.toprint = toprint

        np.set_printoptions(formatter={'all': lambda x: str(x)}, legacy='1.13')
        while True:

            n = np.random.randint(1, j)
            ids = tuple(sorted(np.random.choice(self.high_item_ids[:k], n, replace=False)))

            self.compute_itemset_fitness(ids, i)
            if toprint:
                m2_list = [{"key": kp, "tids": self.m2[kp]["tids"], "counts": self.m2[kp]["counts"].sum()} for kp in self.m2]
                m2_df = pd.DataFrame(m2_list)
                print(m2_df)
                print(self.m1)
                input("ENTER to Continue")
    
    def get_support_mapping(self):
        if self.testmode:
            items = self.high_item_ids
            length = len(self.high_item_ids)
            map_type = "highitem"
        else:
            items = self.items
            length = len(items)
            map_type = "dense"
        support_path = self.path / f"support_map_{map_type}.parquet"
        if not support_path.exists():
            supports = {}
            for i in range(length):
                print(i)
                product_ids, tids, counts = self.get_itemset_support_basic([items[i]])
                supports[product_ids[0]] = sum(counts) / self.N
            sort_by_sup = sorted(supports.items(), key = lambda x: x[1], reverse=True)
            to_df = []
            for i in range(len(sort_by_sup)):
                entry = sort_by_sup[i]
                to_df.append({"new_idx": i, "old_idx": entry[0]})
            df = pd.DataFrame(to_df)
            df.to_parquet(self.path / f"support_map_{map_type}.parquet")
        prod_map = pd.read_parquet(self.path / f"support_map_{map_type}.parquet")
        mapping = dict(zip(prod_map["old_idx"], prod_map["new_idx"]))
        return mapping
    
    def extract_hierarchical_clusters(self, threshold=0.5, method='average', visualize=True):
        from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
        from scipy.spatial.distance import squareform
        import matplotlib.pyplot as plt
        
        # Load population
        popn, cyc = self.load_popn(return_obj=False)

        self.popn = popn[-1]
        self.cycle = cyc
        self.batch_fitness()
        survivors = self.select_survivors()
        print(len(survivors))
        
        individuals = survivors
        
        print(f"Clustering {len(individuals)} individuals...")
        
        # Compute pairwise Jaccard distances
        n = len(individuals)
        distances = []
        
        for i in range(n):
            for j in range(i + 1, n):
                set_i = set(individuals[i])
                set_j = set(individuals[j])
                
                intersection = len(set_i & set_j)
                union = len(set_i | set_j)
                
                # Jaccard distance = 1 - Jaccard similarity
                jaccard_dist = 1 - (intersection / union) if union > 0 else 1.0
                distances.append(jaccard_dist)
        
        print(f"Computed {len(distances)} pairwise distances")
        
        # Hierarchical clustering
        Z = linkage(distances, method=method)
        
        # Cut dendrogram at threshold
        labels = fcluster(Z, threshold, criterion='distance')
        
        n_clusters = len(set(labels))
        print(f"Found {n_clusters} clusters at distance threshold {threshold}")
        
        # Visualize dendrogram
        if visualize:
            plt.figure(figsize=(15, 8))
            dendrogram(Z, color_threshold=threshold, above_threshold_color='gray')
            plt.axhline(y=threshold, c='red', linestyle='--', 
                    label=f'Cut threshold = {threshold}')
            plt.title(f'Hierarchical Clustering Dendrogram ({n_clusters} clusters)')
            plt.xlabel('Individual Index')
            plt.ylabel('Jaccard Distance')
            plt.legend()
            plt.tight_layout()
            plt.savefig('dendrogram.png', dpi=150)
            plt.show()
            print("Dendrogram saved as 'dendrogram.png'")
        
        # Extract clusters
        clusters = {}
        
        for cluster_id in set(labels):
            # Get all individuals in this cluster
            members = [individuals[i] for i in range(len(individuals)) 
                    if labels[i] == cluster_id]
            
            # Build consensus from members
            item_counts = {}
            for member in members:
                for item in member:
                    item_counts[item] = item_counts.get(item, 0) + 1
            
            # Consensus: most frequent items (top 1000)
            sorted_items = sorted(item_counts.items(), 
                                key=lambda x: x[1], 
                                reverse=True)
            consensus = [item for item, _ in sorted_items[:1000]]
            
            # Calculate average pairwise similarity within cluster
            if len(members) > 1:
                within_cluster_sims = []
                for i in range(len(members)):
                    for j in range(i + 1, len(members)):
                        sim = len(set(members[i]) & set(members[j])) / len(set(members[i]) | set(members[j]))
                        within_cluster_sims.append(sim)
                avg_similarity = np.mean(within_cluster_sims)
            else:
                avg_similarity = 1.0
            
            clusters[cluster_id] = {
                'consensus': consensus,
                'members': members,
                'size': len(members),
                'avg_internal_similarity': avg_similarity,
                'n_unique_items': len(item_counts)
            }
    
        # Print summary
        print("\n" + "="*70)
        print("CLUSTER SUMMARY")
        print("="*70)
        for cluster_id in sorted(clusters.keys()):
            c = clusters[cluster_id]
            metrics = self.m1[tuple(sorted(individuals[cluster_id]))]
            print(f"\nCluster {cluster_id}:")
            print(f"  Size: {c['size']} individuals")
            print(f"  Avg internal similarity: {c['avg_internal_similarity']:.3f}")
            print(f"  Cohesion: {metrics['cohesion']}")
            print(f"  Unique items: {c['n_unique_items']}")
            print(f"  Consensus size: {len(c['consensus'])}")
        
        return clusters, labels, Z

    def genetically_modify(self, n_workers=1, cycles=40):
        self.load_memos()
        self.load_popn()

        if self.cycle == 1 or len(self.m1) == 0:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                list(executor.map(lambda p: self.compute_itemset_fitness(p, self.combi_limit), self.popn))
        
        for i in range(cycles):

            survivors = self.select_survivors()
            self.cross_mutate(survivors)
            print("SURVIVORS", len(survivors))

            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                list(executor.map(lambda p: self.compute_itemset_fitness(p, self.combi_limit), self.popn))

            self.prune_memos()
            self.cycle += 1
            self.save_popn()
        self.save_memos()
            
        self.dot_plot_popn()
        self.kde_plot_popn()

    def get_fim_rules(self, individual):

        tidlist = [self.tidset_dense.loc[item, "tids"] for item in individual]
        tids, counts = np.unique(np.concatenate(tidlist), return_counts=True)
        sorted_counts, values = np.unique(np.sort(counts), return_counts=True)

        # x = np.arange(len(values))

        # # EXPONENTIAL FIT
        # log_v = np.log(values)
        # coefs_exp = np.polyfit(x, log_v, 1)
        # b_exp = coefs_exp[0]
        # a_exp = np.exp(coefs_exp[1])
        # fitted_exp = a_exp * np.exp(b_exp * x)
        # residuals_exp = values - fitted_exp

        # # POWER LAW FIT
        # log_x = np.log(x + 1)
        # coefs_pow = np.polyfit(log_x, log_v, 1)
        # b_pow = coefs_pow[0]
        # a_pow = np.exp(coefs_pow[1])
        # fitted_pow = a_pow * (x + 1) ** b_pow
        # residuals_pow = values - fitted_pow

        # # Compare fit quality
        # rmse_exp = np.sqrt(np.mean(residuals_exp**2)) / len(values)
        # rmse_pow = np.sqrt(np.mean(residuals_pow**2)) / len(values)
        # mae_exp = np.mean(np.abs(residuals_exp)) / len(values)
        # mae_pow = np.mean(np.abs(residuals_pow)) / len(values)

        # print(f"Exponential RMSE: {rmse_exp:.2f}, MAE: {mae_exp:.2f}")
        # print(f"Power Law RMSE:   {rmse_pow:.2f}, MAE: {mae_pow:.2f}")
        # print(f"\nBetter baseline: {'Power Law' if rmse_pow < rmse_exp else 'Exponential'}")

        # # Use the better model for anomaly detection
        # if rmse_pow < rmse_exp:
        #     residuals = residuals_pow
        #     model_name = "Power Law"
        # else:
        #     residuals = residuals_exp
        #     model_name = "Exponential"

        # # Detect anomalies (e.g., points > 3 standard deviations)
        # threshold = 3 * np.std(residuals)
        # anomalies = np.abs(residuals) > threshold

        # print(f"\nUsing {model_name} model")
        # print(f"Anomalies detected at indices: {np.where(anomalies)[0]}")
        # print(f"Anomaly values: {values[anomalies]}")

        # residuals = values - fitted_exp
        # ss_res = np.sum(residuals**2)  # Sum of squared residuals
        # ss_tot = np.sum((values - np.mean(values))**2)  # Total sum of squares
        # r_squared = 1 - (ss_res / ss_tot)

        # # R² close to 1 = good fit
        # # R² close to 0 or negative = poor fit
        # if r_squared < 0.7:  # threshold
        #     print(r_squared)
        #     print("Poor fit -> likely has spikes -> expect high n_rules")
        print(values)

        matrix = self.db_sparse[:, list(individual)].tocsr()
        n = matrix.shape[0]
        row_nnz = np.diff(matrix.indptr)

        transactions = [
            matrix.indices[matrix.indptr[i]:matrix.indptr[i+1]].tolist()
            for i in row_nnz
        ]

        item_keys = sorted(individual)

        rules = fim.fpgrowth(transactions, supp=20, zmin=2, zmax=10, conf=50)

        decoded_rules = []
        for rule in rules:
            ids = rule[0]
            sup = rule[1]
            decode = []
            for id in ids:
                decode.append(item_keys[id])
            decoded_rules.append((tuple(decode), sup))

        print(decoded_rules)
                



        print(values)
        # print(len(individual))

        print("n_rules", len(rules))

    def compute_ep_weights(self, survivors, graph=False):

        unique = np.unique([item for survivor in survivors for item in survivor])
        coocm = np.full((len(unique), len(unique)), 0)

        for survivor in survivors:
            bvec = np.where([1 if item in set(survivor) else 0 for item in unique])[0]
            coocm[np.ix_(bvec, bvec)] += 1
        
        np.fill_diagonal(coocm, 0)
        if graph:
            plt.figure(figsize=(12, 10))
            sns.heatmap(coocm, cmap='viridis', cbar=True, square=True)
            plt.title('Item Co-occurrence Matrix')
            plt.xlabel('Items')
            plt.ylabel('Items')
            plt.tight_layout()
            plt.show()

        
        weights = power_iterate(coocm)
        ep_weights = {int(unique[i]): weights[i] for i in range(len(unique))}

        output = {}
        for id in range(self.db_sparse.shape[1]):
            if id in ep_weights:
                output[int(id)] = [ep_weights[id]]
            else:
                output[int(id)] = [0]

        weights_filepath = self.memo_path / self.weights_name
        if weights_filepath.exists():
            with open(weights_filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                data = {int(k): v for k, v in data.items()}
            for key in data:
                data[key].extend(output[key])
            with open(weights_filepath, "w", encoding="utf-8") as f:
                json.dump(data, f)
        else:
            with open(self.memo_path / self.weights_name, "w", encoding="utf-8") as f:
                json.dump(output, f)
        return ep_weights

    def adjust_coocm(self, ep_weights):
        pass


        
        
        



    def test_irange_miner(self, cycles=0):
        self.load_popn()
        for i in range(cycles):
            self.batch_fitness()
            print("cycle", self.cycle)
            self.compute_alphas()
            survivors = self.select_survivors()
            self.cross_mutate(survivors)
            self.prune_memos()
            self.cycle += 1
            self.save_popn()
            gc.collect()
        # survivors = self.select_survivors()
        popn = sorted(self.popn, key = lambda x: len(x), reverse=True)

        for ind in popn:
            self.get_fim_rules(ind)

    def run_irange_miner(self, cycles=30):
        import gc
        self.load_popn()
        for i in range(cycles):
            self.batch_fitness()
            print("cycle", self.cycle)
            self.compute_alphas()
            survivors = self.select_survivors()
            self.cross_mutate(survivors)
            self.prune_memos()
            self.cycle += 1
            self.save_popn()
            gc.collect()
        self.batch_fitness()
        survivors = self.select_survivors()
        weights = self.compute_ep_weights(survivors)
        return weights


        



# geno = NSGA_miner(smoothing_alpha=0, uniform=True, 
#                      pop_cap=1000, mut_rate=0.1, k_range=(2, 3), 
#                      toprint=True, metrics=["sup", "conf"])
# geno.genetically_modify(cycles=1)
# geno.dot_plot_popn()
# geno.iiid_plot_popn()
# geno.iiid_plot_multi(["minsup 20, mut 0.1, 30 trials, sup conf, VL/memo_1.jsonl", "memo_1.jsonl"])
# geno.write_rules_csv()

# import cProfile
# import pstats
# import gc

# sys.setrecursionlimit(10000)
# geno = NSGA_miner(smoothing_alpha=0.1, uniform=False, pop_cap=100, mut_rate=0.05, k_range=(50, 2000),
#                   toprint=False, cycle_limit=1, metrics=["cohesion", "norm_fiedler"], cmode="random", init_method="p")
# ep = geno.run_irange_miner()
# print(ep)
# geno.extract_hierarchical_clusters()


# geno.kde_plot_popn()