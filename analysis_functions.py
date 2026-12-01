from umap import UMAP
from sklearn.manifold import TSNE
from scipy.sparse import lil_matrix
import numpy as np
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist, squareform

from pathlib import Path
import json
from collections import deque
import os


home = Path(__file__).parent

def pmap(subdir):
    path = home / "experiments" / subdir
    n_clusters = len([file for file in os.listdir(path) if file.startswith("popn")])
    with open(path / "ep_weights.jsonl", "r", encoding="utf-8") as f:
        epw = json.load(f)

    nz = {k: np.array(epw[k]) for k in epw if sum(epw[k]) > 0}
    print(len(nz))
    print(len(epw))
    bmatrix = lil_matrix((len(nz), n_clusters))
    for idx, key in enumerate(nz):
        bmatrix[idx, :] = nz[key] / nz[key].sum()

    bmatrix = bmatrix.tocsr()
    
    embedding = UMAP(
        n_components=2,
        metric='cosine',
        n_neighbors=5,
        min_dist=0.5,
        low_memory=False
    ).fit_transform(bmatrix)

    # embedding = TSNE(
    # n_components=2,
    # perplexity=30,        # Similar to n_neighbors (5-50 typical)
    # learning_rate=200,    # 'auto' or 10-1000
    # n_iter=1000,          # More iterations = better (but slower)
    # metric='cosine',
    # init='random',        # or 'pca'
    # random_state=42
    # ).fit_transform(bmatrix.toarray())

    from scipy.stats import entropy
    weights = bmatrix.toarray()
    uniformity = np.array([entropy(row) for row in weights])
    
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(
        embedding[:, 0], 
        embedding[:, 1], 
        c=uniformity,
        cmap='viridis',  # or 'plasma', 'inferno', 'cividis'
        s=1, 
        alpha=0.5
    )
    plt.colorbar(scatter, label='Membership Uniformity (Entropy)')
    plt.title(f'Niche Belonging Space: {subdir}')
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.tight_layout()
    plt.show()


# pmap("experiment_test2")



def plexmap(subdir):
    path = home / "experiments" / subdir
    n_clusters = len([file for file in os.listdir(path) if file.startswith("popn")])
    with open(path / "ep_weights.jsonl", "r", encoding="utf-8") as f:
        epw = json.load(f)

    nz = {k: np.array(epw[k]) for k in epw if sum(epw[k]) > 0}
    print(len(nz))
    print(len(epw))
    bmatrix = lil_matrix((len(nz), n_clusters))
    for idx, key in enumerate(nz):
        bmatrix[idx, :] = nz[key] / nz[key].sum()

    bmatrix = bmatrix.tocsr()
    
    embedding = UMAP(
        n_components=2,
        metric='cosine',
        n_neighbors=15,
        min_dist=0.5,
        low_memory=False
    ).fit_transform(bmatrix)
    
    # Visualize
    plt.figure(figsize=(12, 10))
    plt.scatter(embedding[:, 0], embedding[:, 1], s=1, alpha=0.5)
    plt.title(f'Niche Belonging Space: {subdir}')
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.tight_layout()
    plt.show()


def hac(subdir):
    path = home / "experiments" / subdir
    clusters = [file for file in os.listdir(path) if file.startswith("popn")]

    for cluster in clusters[:-1]:
        with open(path / cluster, "r", encoding="utf-8") as f:
            data = deque(f, maxlen=1)[0]
            data = json.loads(data)
        individuals = [tuple(individual) for individual in data["population_array"]]


        sets = [set(individual) for individual in individuals]
        
        # Compute pairwise Jaccard distances
        def jaccard_distance(set1, set2):
            intersection = len(set1 & set2)
            union = len(set1 | set2)
            return 1 - (intersection / union) if union > 0 else 0
        
        # Create distance matrix
        n = len(sets)
        distances = []
        for i in range(n):
            for j in range(i + 1, n):
                distances.append(jaccard_distance(sets[i], sets[j]))
        
        # Perform hierarchical clustering
        linkage_matrix = linkage(distances, method='average')
        
        # Visualize dendrogram
        plt.figure(figsize=(12, 6))
        dendrogram(
            linkage_matrix,
            labels=[f"Ind {i}" for i in range(n)],  # or use actual labels if you have them
            leaf_rotation=90,
            leaf_font_size=8
        )
        plt.title(f'Hierarchical Clustering Dendrogram - {cluster}')
        plt.xlabel('Individual')
        plt.ylabel('Jaccard Distance')
        plt.tight_layout()
        plt.show()

# hac("experiment_test2")
pmap("experiment_test5")