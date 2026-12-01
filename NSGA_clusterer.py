
from genetic_optimizer import Gen_Optimizer
import pandas as pd
import numpy as np

from concurrent.futures import ThreadPoolExecutor
import random

from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD as TSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import (                       
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    euclidean_distances
)

import matplotlib.pyplot as plt

class NSGA_clusterer(Gen_Optimizer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


        self.memo_path = self.memo_path / "clusterer"
        
        print("initializing matrices")

        # matrix = self.loader.load(self.filename)
        matrix, indices = self.loader.load_reduced_random("hot_customers_products", seed=42, n=10000)
        self.cid_matrix_indices = indices
        svd = TSVD(n_components=self.n_components)
        matrix = normalize(matrix, norm="l1", axis=1)
        self.cid_matrix = svd.fit_transform(matrix)
        self.cid_bounds = [(self.cid_matrix[:, i].min(), self.cid_matrix[:, i].max()) for i in range(self.cid_matrix.shape[1])]
        self.aid_matrix = self.loader.load("hot_customers_aisles")[indices, :]
        self.did_matrix = self.loader.load("hot_customers_depts")[indices, :]

        self.cid_range = self.cid_matrix.shape[0]


        self.items = self.cid_range
        self.testmode = False

    def init_clusters(self):
        '''distinction between itemsets and clusters: all customerids must be accounted for without replacement'''

        def make_cluster(pool):
            if self.toprint:
                print("making cluster", len(pool))
            if len(pool) == 0:
                return None
            if self.uniform:
                n = np.random.choice(range(1, len(pool) + 1))
            else:
                n = np.min([np.random.choice(range(1, len(pool) + 1)), np.random.poisson(lam=(self.cid_range // self.k_range))])
            cluster = [np.random.choice(list(pool), n, replace=False)]
            next_cluster = make_cluster(pool - set(cluster[0]))
            if next_cluster != None:
                cluster.extend(next_cluster)
            return cluster

        pool = set(range(0, self.cid_range))

        samples = []
        for _ in range(self.pop_cap):
            samples.append(make_cluster(pool))

        self.popn = samples

    def compute_cluster_fitness(self, clusters):            

        if "arr" not in clusters[0]:
            output_clusters = []
            for cluster in clusters:
                entry = self.make_cluster_entry(cluster)
                output_clusters.append(entry)
            clusters = output_clusters

        if self.toprint:
            print("scoring")
        

        '''CH-Index'''
        
        labels = np.full(self.items, -1)
        for cluster_idx, cluster in enumerate(clusters):
            for point_id in cluster["arr"]:
                if point_id != -1:
                    labels[point_id] = cluster_idx
        if len(labels) > 1:
            ch_score = calinski_harabasz_score(
                self.cid_matrix[:self.items], 
                labels)
        else:
            ch_score = 0

        '''aisle separation'''
        if "al_sep" in self.metrics:
            pca = PCA(n_components=min(len(clusters), 4))
            means, cluster_aisles = self.loader.get_aisles(labels, self.cid_matrix_indices)

            normalized_aisles = []
            for i in range(len(cluster_aisles)):
                normalized_aisles.append(cluster_aisles[i] / cluster_aisles[i].sum())

            cluster_matrix = np.vstack(normalized_aisles)
            cluster_profiles = normalize(cluster_matrix, norm='l1', axis=1)
            normalized_aisles = pca.fit_transform(cluster_profiles)
            dist_matrix = euclidean_distances(cluster_profiles, cluster_profiles)
            mask = np.triu(np.ones_like(dist_matrix, dtype=bool), k=1)

            avg_separation = np.mean(dist_matrix[mask])
        else:
            avg_separation = 0
    
        '''silhouette'''
        if "sil" in self.metrics:
            sil = silhouette_score(self.cid_matrix, labels)
        else:
            sil = 0


        if self.toprint:
            print("entropy")
        
        def compute_entropy(matrix, clusters):
            entropies = []
            for i in range(len(clusters)):
                cids = clusters[i]["arr"]
                ids = matrix[cids, :]
                dist = np.asarray(np.sum(ids, axis=0)).flatten()
                dist += 0.01
                dist = dist / dist.sum()
                entropies.append(-np.sum(dist * np.log2(dist)) / np.log2(len(dist)))
            return entropies
        
        al_ent = compute_entropy(self.aid_matrix, clusters)
        dp_ent = compute_entropy(self.did_matrix, clusters)

        #between centroid separation
        bcs = []
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = np.linalg.norm(clusters[i]["mean"] - clusters[j]["mean"])
                bcs.append(dist)

        
        entry = {"clusters": clusters.copy(),
                "WCSS": -np.sum([cluster["ssd"] for cluster in clusters]),
                "CH-I": ch_score,
                "al_ent": np.var(al_ent),
                "al_sep": avg_separation,
                "dp_ent": np.var(dp_ent),
                "bcs": np.sum(bcs),
                "sil": sil,
                "b_size": 0,
                "cycle": self.cycle}
        if self.toprint:
            df = pd.DataFrame([entry])
            df = df.drop("clusters", axis=1)
            print(df.head())

        self.m1[tuple(tuple(cluster["arr"]) for cluster in clusters)] = entry


    def compute_cluster_fitness_old(self, clusters):            

        if "arr" not in clusters[0]:
            output_clusters = []
            for cluster in clusters:
                entry = self.make_cluster_entry(cluster)
                output_clusters.append(entry)
            clusters = output_clusters

        if self.toprint:
            print("silhouette")
        #compute silhouette (find closest clusters first to reduce computations)
        top_clusters = min(len(clusters), 3)
        child_dists = {k: {} for k in range(len(clusters))}
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = np.linalg.norm(clusters[i]["mean"] - clusters[j]["mean"])
                child_dists[i][j] = d
                child_dists[j][i] = d
        for i in range(len(clusters)):
            child_dists[i] = [item[0] for item in sorted(child_dists[i].items(), key=lambda x: x[1])[:top_clusters]]
        
        if self.toprint:
            print("scoring")
        #the score
        sils = []
        for i in range(len(clusters)):
            if self.toprint:
                print("    ", i)
            clust = clusters[i]["arr"]
            if len(clust) > 1:
                l = len(clust)
                pts = self.cid_matrix[clust, :]
                for j in range(l):
                    pt = pts[j, :]
                    ds = np.linalg.norm(pts - pt, axis=1)
                    a = np.sum(ds) / (l - 1)
                    mean_dists = []
                    for k in child_dists[i]:
                        pts_k = self.cid_matrix[clusters[k]["arr"], :]
                        pt_dists = np.linalg.norm(pts_k - pt, axis=1)
                        mean_dists.append(np.mean(pt_dists))
                    b = np.min(mean_dists) if len(mean_dists) > 0 else 0
                    sils.append((b - a) / max(a, b))


        if self.toprint:
            print("entropy")
        #computing per-cluster aisle entropy
        entropies = []
        for i in range(len(clusters)):
            cids = clusters[i]["arr"]
            alids = self.aid_matrix[cids, :]
            al_dist = np.asarray(np.sum(alids, axis=0)).flatten()
            al_dist += 0.01
            al_dist = al_dist / al_dist.sum()
            entropies.append(-np.sum(al_dist * np.log2(al_dist)) / np.log2(len(al_dist)))
        
        entry = {"clusters": clusters.copy(),
                "WCSS": -np.sum([cluster["ssd"] for cluster in clusters]),
                "sil": np.mean(sils),
                "al_ent": -np.mean(entropies),
                "cycle": self.cycle}
        if self.toprint:
            df = pd.DataFrame([entry])
            df = df.drop("clusters", axis=1)
            print(df.head())

        self.m1[tuple(tuple(cluster["arr"]) for cluster in clusters)] = entry




    def make_cluster_entry(self, child):

        child = np.array(child, dtype=np.int64)
        indices = child[child != -1]
        if len(indices) > 0:
            mean = np.mean(self.cid_matrix[indices, :], axis=0)
            ssd = np.sum((self.cid_matrix[indices, :] - mean) ** 2)

            entry = {"arr": child, "mean": mean, "ssd": ssd}
            return entry
        else:
            return {"arr": child, "mean": 0.0, "ssd": 0.0}
    

    def cross_clusters(self, survivors, n_workers=1):

        def recomp(cluster, idx, key):
            pt = self.cid_matrix[key, :]
            c = np.sum(cluster["arr"] != -1)
            new_mean = (cluster["mean"] * c + pt) / (c + 1)
            new_ssd = cluster["ssd"] + np.sum((cluster["mean"] - pt) ** 2) * (c / (c + 1))
            cluster.update({"mean": new_mean, "ssd": new_ssd})
            cluster["arr"][idx] = key
        
        def swap_pts(cluster_i, cluster_j, pt_i_idx, pt_j_idx):

            def swap(cluster, pt_a, pt_b):
                c = len(cluster["arr"])
                if c > 1:
                    x = cluster["ssd"] - np.sum((pt_a - cluster["mean"]) ** 2) * (c / (c - 1))
                    y = (cluster["mean"] * c - pt_a) / (c - 1)
                    x = x + np.sum((pt_b - y) ** 2) * ((c - 1) / c)
                    y = (y * (c - 1) + pt_b) / c
                    cluster["ssd"] = x
                    cluster["mean"] = y
                else:
                    cluster["ssd"] = 0
                    cluster["mean"] = pt_b

            pt_i = self.cid_matrix[cluster_i["arr"][pt_i_idx], :]
            pt_j = self.cid_matrix[cluster_j["arr"][pt_j_idx], :]

            swap(cluster_i, pt_i, pt_j)
            swap(cluster_j, pt_j, pt_i)


        def cross_parents(p1, p2):

            if self.toprint:
                print("Cross-mutating", p1, p1)

            p1 = self.m1[survivors[p1]]
            p2 = self.m1[survivors[p2]]
            clust_list = [p1, p2]

            if len(p1["clusters"]) != len(p2["clusters"]):
                ref = clust_list[np.argmin([len(p1["clusters"]), len(p2["clusters"])])]
                tar = clust_list[np.argmax([len(p1["clusters"]), len(p2["clusters"])])]
            else:
                ref = p1
                tar = p2
            
            dists = {k: {} for k in range(len(ref["clusters"]))}
            for i in range(len(ref["clusters"])):
                for j in range(len(tar["clusters"])):
                    dists[i][j] = np.linalg.norm(ref["clusters"][i]["mean"] - tar["clusters"][j]["mean"])

            # for i in range(len(dists)):
            #     print(i, ref["clusters"][i]["mean"], tar["clusters"][sorted(dists[i].items(), key = lambda x: x[1])[0][0]]["mean"])
            

            n_children = np.random.poisson(lam=2)
            for child in range(n_children):
                dists_k = {key: dists[key].copy() for key in dists} #solved linked dicts issue
                free_keys = set()
                used_keys = set()
                dist_keys = list(dists_k.keys())
                clusters = []
                for i in range(len(dist_keys)):
                    if self.toprint:
                        print("crossing", i)
                    top = sorted(dists_k[dist_keys[i]].items(), key = lambda x: x[1])
                    closest = top[0]

                    # for j in range(len(dists_k)):
                    #     dists_k[dist_keys[j]].pop(closest[0]) #eliminating same-parent crosses hurt scores by a lot

                    #extremely similar logic to rule mining, except no duplicates and every cid must be accounted for
                    p = set(ref["clusters"][i]["arr"]) - used_keys
                    q = set(tar["clusters"][closest[0]]["arr"]) - used_keys

                    unique = p | q
                    r = p & q
                    u = list((p | q) - r)
                    # l = np.random.choice([len(p), len(q), len(p) - 1, len(p) + 1, len(q) - 1, len(q) + 1])
                    l = len(r) + min(len(p - r), len(q - r))
                    # l = len(p)

                    if l > len(r):
                        child = [np.int64(k) for k in r]
                        remainder = l - len(child)

                        if remainder < len(u) and remainder > 0:
                            child.extend(np.random.choice(u, remainder, replace=False))
                        else:
                            child.extend(u)
                            mutant = [-1 for _ in range(l - len(child))]
                            child.extend(mutant)
                    # elif l <= len(u):
                    #     child = list(np.random.choice(u, l, replace=False))
                    else: #tricky logic here, need to revisit this
                        child = list(u)
                        mutant = [-1 for _ in range(l - len(u))]
                        child.extend(mutant)
                    
                    child_set = set(item for item in child if item != -1)
                    used_keys.update(child_set)
                    free_keys.update(set(unique))

                    entry = self.make_cluster_entry(child)
                    clusters.append(entry.copy())

                if self.toprint:
                    print("cleanup")

                free_keys -= used_keys
                
                overflow_tuples = []
                for i in range(len(clusters)):
                    for j in range(len(clusters[i]["arr"])):
                        if clusters[i]["arr"][j] == -1:
                            overflow_tuples.append((i, j))

                free_keys = list(free_keys)
                if len(free_keys) > 0:
                    i = len(free_keys)
                    while len(overflow_tuples) > 0 and i > 0:
                        crd = overflow_tuples.pop(-1)
                        recomp(clusters[crd[0]], crd[1], free_keys[-1])
                        free_keys.pop(-1)
                        i -= 1

                if len(overflow_tuples) > 0:
                    for i in range(len(overflow_tuples) - 1, -1, -1):
                        crd = overflow_tuples[i]
                        clusters[crd[0]]["arr"] = np.delete(clusters[crd[0]]["arr"], crd[1])

                
                def cleanup_keys(free_keys, clusters):
                    '''assign remaining keys to the closest centroids by batch updating'''
                    cluster_dict = {i: {"arr": list(clusters[i]["arr"]),
                                        "mean": clusters[i]["mean"],
                                        "ssd": clusters[i]["ssd"]} for i in range(len(clusters))}
                    for key in free_keys:
                        min_dist = np.inf
                        min_cluster = -1
                        min_pt = 0
                        min_key = 0
                        pt = self.cid_matrix[key, :]
                        for j in range(len(cluster_dict)):
                            pt_dist = np.linalg.norm(pt - cluster_dict[j]["mean"])
                            if pt_dist < min_dist:
                                min_dist = pt_dist
                                min_cluster = j
                                min_pt = pt
                                min_key = key
                        c = len(cluster_dict[min_cluster]["arr"])
                        cluster_dict[min_cluster]["arr"].append(min_key)
                        cluster_dict[min_cluster]["ssd"] = cluster_dict[min_cluster]["ssd"] + np.sum((cluster_dict[min_cluster]["mean"] - min_pt) ** 2) * (c / (c + 1))
                        cluster_dict[min_cluster]["mean"] = (cluster_dict[min_cluster]["mean"] * c + min_pt) / (c + 1)

                    #update the actual clusters
                    for i in range(len(cluster_dict)):
                        clusters[i] = cluster_dict[i]
                
                def gen_centroids(n_clusts, clusters):
                    for i in range(n_clusts):
                        new_centroid = np.array([np.random.uniform(m, n) for m, n in self.cid_bounds])
                        clusters.append({"arr": np.array([]), "mean": new_centroid, "ssd": 0})
                

                k_diff = len(tar["clusters"]) - len(ref["clusters"])
                n_clusts = np.random.poisson(lam=k_diff)
                # gen_centroids(n_clusts, clusters)

                cleanup_keys(free_keys, clusters)

                total_length = sum([len(cluster["arr"]) for cluster in clusters])
                if total_length != self.cid_range:
                    dups = set()
                    for cluster in clusters:
                        dups.update(set(cluster["arr"]))
                    print("ERROR, LENGTH MISMATCH")
                    print(self.cid_range, total_length)
                    print(free_keys, overflow_tuples)
                    print(dups)
                    input()


                #handle random mutation here because it's easier
                index_lengths = {}
                cumulative = 0
                for i in range(len(clusters)):
                    start = cumulative
                    end = cumulative + len(clusters[i]["arr"])
                    index_lengths[i] = (start, end)
                    cumulative = end

                for i in range(round(self.cid_range * self.mut_rate)):
                    pt_i_idx = np.random.randint(0, self.cid_range)
                    pt_j_idx = np.random.randint(0, self.cid_range)
                    if self.toprint:
                        print("swapping", pt_i_idx, pt_j_idx)
                    while pt_i_idx == pt_j_idx:
                        pt_j_idx = np.random.randint(0, self.cid_range)
                    for k, (start, end) in index_lengths.items():
                        if start <= pt_i_idx < end:
                            cluster_i = clusters[k]
                            pt_i_idx -= start
                        if start <= pt_j_idx < end:
                            cluster_j = clusters[k]
                            pt_j_idx -= start

                    swap_pts(cluster_i, cluster_j, pt_i_idx, pt_j_idx)
                
                to_pop = []
                for i in range(len(clusters)):
                    if len(clusters[i]["arr"]) == 0:
                        to_pop.append(i)
                for i in range(len(to_pop) - 1, -1, -1):
                    clusters.pop(to_pop[i])

                
                self.compute_cluster_fitness(clusters)
                
        indices = [i for i in range(len(survivors))]
        pairs = []
        for i in range(len(survivors) // 2):
            pair = []
            for j in range(2):
                p = random.sample(indices, 1)[0]
                indices.remove(p)
                pair.append(p)
            pairs.append(tuple(pair))

        # for pair in pairs:
        #     cross_parents(pair[0], pair[1])
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            list(executor.map(lambda pair: cross_parents(pair[0], pair[1]), pairs))

    
    def soft_cluster(self, survivors):
        from sklearn.decomposition import NMF

        coocm = np.full((self.cid_range, self.cid_range), 0)
        lengths = []
        for i in range(len(survivors)):
            clusters = survivors[i]
            lengths.append(len(clusters))
            for cluster in clusters:
                coocm[np.ix_(cluster, cluster)] += 1
        
        k = round(np.mean(lengths))
        coocm_norm = coocm / coocm.max()
        nmf = NMF(n_components=k, init='nndsvda', random_state=42, max_iter=500)
        W = nmf.fit_transform(coocm_norm)
        H = nmf.components_
        fuzzy_memberships = W / W.sum(axis=1, keepdims=True)
        return fuzzy_memberships


    '''auxiliary code -------------------------------------------------------------'''
    
    def write_clusters_parquet(self, to_max="WCSS"):
        import re

        fuzzy_matrix = pd.read_pickle(self.memo_path / "fuzzy_memberships.pkl")
        fuzzy_matrix = fuzzy_matrix.values + 1e-10
        fuzzy_matrix = fuzzy_matrix / fuzzy_matrix.sum(axis=1, keepdims=True)
        fuzzy_cluster_assignments = np.argmax(fuzzy_matrix, axis=1)

        data = {}
        with open(self.memo_path / "memo_1.jsonl") as f:
            for line in f:
                entry = json.loads(line)
                for str_key, value in entry.items():
                    key = tuple(int(x) for x in re.findall(r'\d+', str_key))
                    converted_value = convert_to_numpy(value)
                    data[key] = converted_value

        data_sorted = sorted(data.items(), key = lambda x: x[1][to_max], reverse=True)
        best = data_sorted[:10]

        results = []

        for entry in best:
            value = entry[1]  # entry[0] is the key, entry[1] is the value
            labels = np.zeros(len(fuzzy_cluster_assignments), dtype=int)
            for i in range(len(value["clusters"])):
                for j in range(len(value["clusters"][i]["arr"])):
                    labels[value["clusters"][i]["arr"][j]] = int(i)

            results.append({"type": "best", "labels": labels, "tsvd": 8, "k": len(value["clusters"]), "WCSS": -value["WCSS"]})

        fuz_wcss = 0
        for i in range(len(np.unique(fuzzy_cluster_assignments))):
            pts = self.cid_matrix[fuzzy_cluster_assignments == i]
            if len(pts) > 0:
                centroid = pts.mean(axis=0)
                fuz_wcss += np.sum((pts - centroid) ** 2)

        results.append({"type": "fuzzy", "labels": fuzzy_cluster_assignments, "tsvd": 8, "k": fuzzy_matrix.shape[1], "WCSS": fuz_wcss})

        df = pd.DataFrame(results)
        df.to_parquet(self.path / "NSGA_clusters.parquet")





    def iiid_plot_multi(self, filenames=["minsup 20, mut 0.1, 30 trials, sup jacc, VL/memo_1.jsonl", "minsup 20, mut 0.1, 30 trials, sup conf, VL/memo_1.jsonl"]):

        colors = ["blue", "purple", "green", "red", "orange"] # Added a few more just in case
        names = ["Support, Jaccard","Support, Confidence"]
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')


        for i, file in enumerate(filenames):
            if True:
                # 1. Generate a Label: Clean up the filename to make it readable in the legend
                # This splits by '/' and takes the first part (the folder name usually)
                label_name = names[i]
                
                data = {}
                # Ensure self.memo_path is a Path object. If it's a string, change to: Path(self.memo_path) / file
                full_path = self.memo_path / file 
                
                with open(full_path, 'r') as f:
                    for line in f:
                        entry = json.loads(line)
                        for str_key, value in entry.items():
                            # Parsing logic maintained from your snippet
                            key = tuple(np.int64(x) for x in ast.literal_eval(str_key))
                            # Assuming convert_to_numpy is defined elsewhere in your class/global scope
                            converted_value = convert_to_numpy(value) # Added 'self.' if it's a method
                            data[key] = converted_value

                pts = []
                for key in data:
                    # Safety check for log(0)
                    sup = data[key]["sup"]
                    lift_val = data[key]["lift"]
                    
                    # Avoid errors if support or lift are 0
                    log_sup = np.log(sup) if sup > 0 else 0
                    log_lift = np.log(lift_val) if lift_val > 0 else 0
                    
                    pts.append((log_sup, data[key]["conf"], log_lift))

                if pts:
                    support, confidence, lift = zip(*pts)
                    if i == 0:
                        op = 1
                    else:
                        op = 0.5
                    # 2. Add the 'label' argument here
                    ax.scatter(support, confidence, lift, 
                            color=colors[i % len(colors)], 
                            marker='o', 
                            alpha=op, 
                            label=label_name)

        ax.set_xlabel('Log(Support)')
        ax.set_ylabel('Confidence')
        ax.set_zlabel('Log(Lift)')
        ax.set_title('Association Rules: Support vs Confidence vs Lift')
        
        # 3. Use Legend instead of Colorbar
        ax.legend(loc='best')
        ax.legend(title="Objectives", loc='best')

        plt.show()



    
    def plot_fuzzy_umap(self):
        matrix = pd.read_pickle(self.memo_path / "fuzzy_memberships.pkl")
        matrix = matrix.values + 1e-10
        matrix = matrix / matrix.sum(axis=1, keepdims=True)

        from umap import UMAP

        c_list = [
            (1.0, 0.0, 0.0),      # 0: Red
            (0.0, 1.0, 0.0),      # 1: Green
            (0.0, 0.0, 1.0),      # 2: Blue
            (1.0, 1.0, 0.0),      # 3: Yellow
            (1.0, 0.0, 1.0),      # 4: Magenta
            (0.0, 1.0, 1.0),      # 5: Cyan
            (1.0, 0.5, 0.0),      # 6: Orange
            (0.5, 0.0, 0.5),      # 7: Purple
            (0.0, 0.5, 0.0),      # 8: Dark Green
            (0.5, 0.5, 0.0),      # 9: Olive
            (0.0, 0.5, 0.5),      # 10: Teal
            (0.5, 0.0, 0.0),      # 11: Maroon
            (1.0, 0.75, 0.8),     # 12: Pink
            (0.6, 0.4, 0.2),      # 13: Brown
            (0.5, 0.5, 0.5),      # 14: Gray
            (1.0, 0.84, 0.0),     # 15: Gold
            (0.5, 1.0, 0.0),      # 16: Lime
            (1.0, 0.0, 0.5),      # 17: Hot Pink
            (0.0, 1.0, 0.5),      # 18: Spring Green
            (0.5, 0.0, 1.0),      # 19: Blue-Violet
        ][:matrix.shape[1]]

        umapper = UMAP()
        pts = self.cid_matrix[:self.cid_range, :]
        pts_2d = umapper.fit_transform(pts)

        mixed_colors = []
        for i in range(matrix.shape[0]):
            responsibility = matrix[i, :]
            mixed_color = np.sum([responsibility[j] * np.array(c_list[j]) 
                        for j in range(len(c_list))], axis=0)
            mixed_colors.append(mixed_color)

        plt.figure(figsize=(10, 8))
        plt.scatter(pts_2d[:, 0], pts_2d[:, 1], c=mixed_colors, s=50, alpha=0.6)
        plt.title("Fuzzy Cluster Visualization (UMAP)")
        plt.xlabel("UMAP 1")
        plt.ylabel("UMAP 2")
        
        # Add legend showing pure cluster colors
        for i, color in enumerate(c_list):
            plt.scatter([], [], c=[color], label=f'Cluster {i}', s=100)
        plt.legend()
        plt.show()
    
    def genetically_cluster(self, n_workers = 1, cycles=10):
        self.load_memos()
        self.init_clusters()
        # self.load_popn()
        self.cycle = 1


        if self.cycle == 1 or len(self.m1) == 0:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                list(executor.map(lambda p: self.compute_cluster_fitness(p), self.popn))
        
        for i in range(cycles):

            survivors = self.select_survivors()
            print("SURVIVORS", len(survivors))
            self.cross_clusters(survivors, n_workers=n_workers)

            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                list(executor.map(lambda p: self.compute_cluster_fitness(p), self.popn))

            self.prune_memos()
            self.cycle += 1
            if i % 10 == 0:
                self.save_popn()
        self.save_memos()
    
        survivors = self.select_survivors(return_fittest=True)
        fuzzy_clusters = self.soft_cluster(survivors)
        fuzzy_df = pd.DataFrame(fuzzy_clusters)
        fuzzy_df.to_pickle(self.memo_path / 'fuzzy_memberships.pkl')
        self.plot_fuzzy_umap()


        keys = list(self.m1.keys())
        for_df = []
        for key in keys:
            entry = {metric: self.m1[key][metric] for metric in self.metrics}
            if "WCSS" not in entry:
                entry["WCSS"] = self.m1[key]["WCSS"]
            if "CH-I" not in entry:
                entry["CH-I"] = self.m1[key]["CH-I"]
            entry["k"] = len(self.m1[key]["clusters"])
            for_df.append(entry)
        for_df = sorted(for_df, key = lambda x: -x["WCSS"])
        df = pd.DataFrame(for_df)
        df.to_csv(self.memo_path / "df.csv")

        # from sklearn.cluster import KMeans
        # clu = KMeans(n_clusters=3,algorithm="elkan")
        # clu.fit_predict(self.cid_matrix[:self.cid_range])
        # chi = calinski_harabasz_score(self.cid_matrix[:self.cid_range], clu.labels_)
        # print("KMeans wcss", clu.inertia_)
        # print("CH-Index", chi)

genc = NSGA_clusterer(uniform=True, pop_cap=100, toprint=True, mut_rate=0.005, metrics=["al_sep", "sil"])
genc.genetically_cluster(n_workers=12, cycles=50)
genc.write_clusters_parquet(to_max = "CH-I")