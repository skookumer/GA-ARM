import pandas as pd
import numpy as np
from pathlib import Path
import platform
import os
import random

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

import json
from collections import deque, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ast

home = Path(__file__).parent

from instacart_loader import CSR_Loader

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
    
def convert_to_numpy(obj):
    """Recursively convert lists to numpy arrays and ints to np.int64"""
    if isinstance(obj, dict):
        return {k: convert_to_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        # Check if it's a list of lists (nested structure to preserve)
        if obj and isinstance(obj[0], list):
            # Convert each inner list to a numpy array
            return [np.array(item) for item in obj]
        # Empty or numeric list - convert to array
        if not obj or isinstance(obj[0], (int, float)):
            return np.array(obj)
        return [convert_to_numpy(item) for item in obj]
    elif isinstance(obj, int):
        return np.uint16(obj)
    elif isinstance(obj, float):
        return np.float64(obj)
    return obj

class Gen_Optimizer:

    def __init__(self, sys_username="Eric Arnold", smoothing_alpha=1, 
                 cycle_limit=2, combi_limit=3, pop_cap=1000, 
                 toprint=False, uniform=False, k_range=(2, 10), mut_rate=0.1, n_components=8, minsup=20, metrics=["sup", "conf"]):
        self.cycle_limit = cycle_limit
        self.combi_limit = combi_limit
        self.username = sys_username
        self.pop_cap = pop_cap
        self.toprint = toprint
        self.uniform = uniform
        self.k_range=k_range
        self.mut_rate = mut_rate
        self.minsup = minsup
        self.metrics = metrics
        self.smoothing_alpha = smoothing_alpha
        self.n_components = n_components

        self.high_item_ids = [24849, 13173, 21134, 21900, 47205, 47762, 47622, 16794, 26206, 27842, 27963, 22932, 24961, 45004, 39272, 49679, 28201, 5874, 40703, 8274, 4918, 30388, 45063, 42262, 44629, 49231, 19054, 4603, 21613, 37643, 17791, 27101, 30486, 31714, 27083, 46975, 8515, 44356, 28982, 41947, 26601, 5075, 34123, 22032, 39874, 43349, 35948, 10746, 19657, 9073, 24181, 21935, 43958, 34966, 48675, 46663, 12338, 25887, 31503, 5448, 39925, 24835, 22822, 5783, 35218, 28839, 33728, 8421, 27518, 33195, 8171, 44139, 20111, 27341, 11517, 29484, 18462, 28196, 15287, 46902, 9836, 27153, 3955, 43119, 23906, 34355, 4797, 9384, 16756, 195, 42733, 4208, 38686, 41784, 47140, 41217, 7778, 32997, 20992, 21706]

        self.m1 = {}
        self.m2 = {}
        self.memo_filenames = ["memo_1.jsonl", "memo_2.jsonl"]

        if sys_username != None:
            if platform.system() == "Windows":
                self.memo_path = Path("C:/") / "Users" / self.username / "Documents" / "NSGA_data"
            elif platform.system() == "Darwin":
                self.memo_path = Path.home() / "Documents" / "NSGA_data"
            if not self.memo_path.exists():
                self.memo_path.mkdir(parents=True, exist_ok=True)
        else:
            self.memo_path = Path(__file__).parent

        self.loader = CSR_Loader()
        self.filename = "hot_baskets_products"
        self.path = home / "parquet_files"


    '''FILE HANDLING----------------------------------------------------'''
    def load_memos(self, u=2):

        memos = [self.m1, self.m2]
        for i in range(u):
            if os.path.exists(self.memo_path / self.memo_filenames[i]):
                print("loading", self.memo_filenames[i])
                with open(self.memo_path / self.memo_filenames[i]) as f:
                    for line in f:
                        entry = json.loads(line)
                        for str_key, value in entry.items():
                            key = tuple(np.int64(x) for x in ast.literal_eval(str_key))
                            converted_value = convert_to_numpy(value)
                            memos[i][key] = converted_value
                print("loaded", self.memo_filenames[i])

    def save_memos(self):
        
        memos = [self.m1, self.m2]
        for i in range(2):
            with open(self.memo_path / self.memo_filenames[i], "w") as f:
                for key, value in memos[i].items():
                    if type(self).__name__ == "NSGA_miner":
                        entry = {str(tuple(int(x) for x in key)): value}
                    else:
                        entry = {str(tuple(item for sublist in key for item in sublist)): value}
                    f.write(json.dumps(entry, cls=NumpyEncoder) + "\n")
    
    def prune_memos(self):

        memos = [self.m1, self.m2]
        for i in range(2):
            to_pop = []
            for key in memos[i]:
                if memos[i][key]["cycle"] <= self.cycle - self.cycle_limit:
                    to_pop.append(key)

            for key in to_pop:
                memos[i].pop(key)

    def load_popn(self, return_obj=True):
        
        filepath = self.memo_path / (f"popn_{self.run}.jsonl" if hasattr(self, "subdir") else "popn.jsonl")

        if os.path.exists(filepath):
            print("load popn from saved")
            if return_obj:
                with open(filepath) as f:
                    line = deque(f, maxlen=1)[0]
                    line = json.loads(line)
                    self.popn = [tuple(individual) for individual in line["population_array"]]
                    self.cycle = line["cycle"]
                    print("loaded cycle", self.cycle)
            else:
                population = []
                cycles = []
                with open(filepath) as f:
                    for line in f:
                        line = json.loads(line)
                        popn = [tuple(individual) for individual in line["population_array"]]
                        cycle = line["cycle"]
                        population.append(popn)
                        cycles.append(cycle)
                return population, cycles
        else:
            print("generating popn")
            self.cycle = 1
            if type(self).__name__ == "NSGA_miner":
                self.popn = self.init_popn()
            else:
                self.popn = self.init_clusters()
            self.save_popn()
    
    def save_popn(self):
        print("\nsaving popn")

        name = f"popn_{self.run}.jsonl" if hasattr(self, "subdir") else "popn.jsonl"
        
        filepath = self.memo_path / name
        mode = ["w", "a"]

        if os.path.exists(filepath):
            mode = mode[1]
        else:
            mode = mode[0]

        with open(self.memo_path / name, mode) as f:
            f.write(json.dumps({"population_array": self.popn, "cycle": self.cycle, "finished": self.status}, cls=NumpyEncoder) + "\n")


    def _crowding_distance_vectorized(self, front, n):
        '''Vectorized crowding distance computation'''
        
        if len(front) <= 2:
            return front[:n]
        
        n_individuals = len(front)
        distances = np.zeros(n_individuals)
        
        # Get metrics for this front
        front_metrics = np.array([[self.m1[k][metric] for metric in self.metrics] 
                                for k in front])
        
        for m_idx in range(len(self.metrics)):
            # Sort indices by this metric
            sorted_idx = np.argsort(front_metrics[:, m_idx])
            
            # Boundary points get infinite distance
            distances[sorted_idx[0]] = np.inf
            distances[sorted_idx[-1]] = np.inf
            
            # Compute range
            metric_range = front_metrics[sorted_idx[-1], m_idx] - front_metrics[sorted_idx[0], m_idx]
            
            if metric_range > 0:
                # Vectorized distance computation for middle points
                distances[sorted_idx[1:-1]] += (
                    (front_metrics[sorted_idx[2:], m_idx] - front_metrics[sorted_idx[:-2], m_idx]) 
                    / metric_range
                )
        
        # Select top n individuals by crowding distance
        top_n_idx = np.argsort(distances)[-n:][::-1]
        return [front[i] for i in top_n_idx]
    

    def select_survivors(self, return_fittest=False):

        '''vectorized version of select survivors'''


        if len(self.metrics) == 1:
            return sorted(self.m1, key = lambda x: self.m1[x][self.metrics[0]], reverse=True)[:self.pop_cap]


        m1_keys = list(self.m1.keys())
        n_pop = len(m1_keys)
        metrics_array = np.array([[self.m1[k][metric] for metric in self.metrics] 
                                for k in m1_keys])
        
        if self.toprint:
            print("computing dominance")
        greater = metrics_array[:, None, :] > metrics_array[None, :, :]
        dominates = np.all(greater, axis=2)  # shape: (n_pop, n_pop)
        np.fill_diagonal(dominates, False)  # individual doesn't dominate itself
        dom_counts = np.sum(dominates, axis=0).astype(int)

        fronts = []
        remaining = np.ones(n_pop, dtype=bool)
        
        if self.toprint:
            print("sorting non-dominated")
        while remaining.any():
            # Find individuals not dominated by any remaining individual
            current_front_mask = (dom_counts == 0) & remaining
            if not current_front_mask.any():
                break
                
            current_front = np.where(current_front_mask)[0]
            fronts.append([m1_keys[i] for i in current_front])
            
            # Remove current front and update domination counts
            remaining[current_front] = False
            dom_counts -= dominates[current_front, :].sum(axis=0).astype(int)
            dom_counts[current_front] = -1   # Mark as processed
        
        if self.toprint:
            print("selecting survivors")
        # === SELECT SURVIVORS ===
        sorted_individuals = []
        if return_fittest:
            return fronts[0]
        for front in fronts:
            if len(sorted_individuals) + len(front) <= self.pop_cap:
                sorted_individuals.extend(front)
            else:
                # Need crowding distance for last front
                k = self.pop_cap - len(sorted_individuals)
                rem = self._crowding_distance_vectorized(front, k)
                sorted_individuals.extend(rem)
                break
        if self.toprint:
            print("survivors selected")
    
        return sorted_individuals

    
    def select_survivors_v1(self):

        '''find fronts, comput crowding distance for last front up to length self.pop_cap'''

        if self.toprint:
            print("selecting survovors")

        m = len(self.metrics)

        def is_dom(p, q):
            if sum([int(self.m1[p][self.metrics[x]] > self.m1[q][self.metrics[x]]) for x in range(m)]) == m:
                dom_keys[p].add(q)
                dom_counts[q] += 1
            elif sum([int(self.m1[q][self.metrics[x]] > self.m1[p][self.metrics[x]]) for x in range(m)]) == m:
                dom_keys[q].add(p)
                dom_counts[p] += 1
        
        def crowding_distance(n, front):
            
            if len(front) <= 2:
                return {k: np.inf for k in front}
            
            dists = {k:0 for k in front}
            for metric in self.metrics:
                sf = sorted(front, key = lambda x: self.m1[x][metric])
                dists[sf[0]] = np.inf
                dists[sf[-1]] = np.inf

                mrange = self.m1[sf[-1]][metric] - self.m1[sf[0]][metric]

                if mrange != 0:
                    for i in range(1, len(sf) - 1):
                        if dists[sf[i]] != np.inf:
                            p = self.m1[sf[i + 1]][metric]
                            q = self.m1[sf[i - 1]][metric]
                            dists[sf[i]] += (p - q) / mrange
            
            sorted_dists = sorted(dists.items(), key = lambda x: x[1], reverse=True)
            return [k for k, dist in sorted_dists[:n]]
        

        m1_keys = list(self.m1.keys())

        fronts =[[]]
        dom_keys = defaultdict(set)
        dom_counts = {k:0 for k in self.m1}
        for i in range(len(self.m1)):
            p = m1_keys[i]
            for j in range(i, len(self.m1)):
                if i != j:
                    q = m1_keys[j]
                    is_dom(p, q)
            if dom_counts[p] == 0:
                fronts[0].append(p)
        
        i = 0
        while len(fronts[i]) > 0:
            front = []
            for p in fronts[i]:
                for q in dom_keys[p]:
                    dom_counts[q] -= 1
                    if dom_counts[q] == 0:
                        front.append(q)
            i += 1
            fronts.append(front.copy())
        
        sorted_individuals = []
        for i in range(len(fronts)):
            if len(sorted_individuals) + len(fronts[i]) < self.pop_cap:
                sorted_individuals.extend(fronts[i])
            else:
                k = self.pop_cap - len(sorted_individuals)
                rem = crowding_distance(k, fronts[i])
                sorted_individuals.extend(rem)
                break
        return sorted_individuals



'''notes: init_popn is set to self.pdist by default since complete random sampling takes forever with possible combinations
added checks to miner mutations and crossover functions to prevent
Need to regenerate tidset_dense if changing minsup count'''