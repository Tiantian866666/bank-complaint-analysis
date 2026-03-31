"""方法3: Leiden 社区检测 — 基于 k-NN 图的社区发现"""
import logging
import numpy as np
from sklearn.neighbors import NearestNeighbors
import igraph as ig
import leidenalg

logger = logging.getLogger(__name__)

METHOD_NAME = "leiden"


def _build_knn_graph(embeddings: np.ndarray, k: int) -> ig.Graph:
    """构建 k-近邻图，边权重为余弦相似度"""
    nn = NearestNeighbors(n_neighbors=k, metric='cosine', algorithm='brute')
    nn.fit(embeddings)
    distances, indices = nn.kneighbors(embeddings)

    edges = []
    weights = []
    seen = set()
    for i in range(len(embeddings)):
        for j_idx in range(k):
            j = indices[i][j_idx]
            if i == j:
                continue
            edge = (min(i, j), max(i, j))
            if edge not in seen:
                seen.add(edge)
                similarity = max(0, 1.0 - distances[i][j_idx])
                edges.append(edge)
                weights.append(similarity)

    g = ig.Graph(n=len(embeddings), edges=edges, directed=False)
    g.es['weight'] = weights
    return g


def run(embeddings_cluster: np.ndarray, config: dict) -> dict:
    cfg = config['leiden']
    k = cfg['k_neighbors']
    resolutions = cfg['multi_resolution']
    n_iterations = cfg['n_iterations']

    logger.info(f"构建 k-NN 图: k={k}")
    graph = _build_knn_graph(embeddings_cluster, k)
    logger.info(f"图: {graph.vcount()} 节点, {graph.ecount()} 边")

    # 在多个 resolution 下运行
    all_partitions = {}
    primary_labels = None

    for res in resolutions:
        logger.info(f"Leiden 社区检测: resolution={res}")
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights='weight',
            resolution_parameter=res,
            n_iterations=n_iterations,
            seed=42,
        )
        labels = np.array(partition.membership)
        n_communities = len(set(labels))
        logger.info(f"  resolution={res}: {n_communities} 个社区")
        all_partitions[res] = labels

        # 使用中间 resolution 作为主标签
        if res == resolutions[1] if len(resolutions) > 1 else resolutions[0]:
            primary_labels = labels

    if primary_labels is None:
        primary_labels = all_partitions[resolutions[0]]

    # 多标签: 合并不同 resolution 下的归属
    multi_labels = []
    for i in range(len(embeddings_cluster)):
        label_set = set()
        for res, labels in all_partitions.items():
            label_set.add(f"r{res}_{labels[i]}")
        multi_labels.append(list(label_set))

    n_clusters = len(set(primary_labels))
    logger.info(f"主聚类数 (resolution={resolutions[1] if len(resolutions) > 1 else resolutions[0]}): {n_clusters}")

    return {
        'method_name': METHOD_NAME,
        'labels': primary_labels,
        'probabilities': np.ones(len(primary_labels), dtype=np.float32),
        'multi_labels': multi_labels,
        'all_partitions': all_partitions,
        'n_clusters': n_clusters,
    }
