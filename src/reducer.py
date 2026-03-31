"""UMAP 降维模块：聚类用 50 维 + 可视化用 2 维"""
import logging
import numpy as np
from umap import UMAP

logger = logging.getLogger(__name__)


def reduce(embeddings: np.ndarray, config: dict):
    """两路独立 UMAP 降维，返回 (embeddings_cluster, embeddings_viz)"""
    umap_cfg = config['umap']

    # 聚类用降维
    logger.info(f"UMAP 降维: {embeddings.shape[1]}d → {umap_cfg['n_components']}d (聚类用)")
    reducer_cluster = UMAP(
        n_neighbors=umap_cfg['n_neighbors'],
        n_components=umap_cfg['n_components'],
        min_dist=umap_cfg['min_dist'],
        metric=umap_cfg['metric'],
        random_state=umap_cfg['random_state'],
    )
    embeddings_cluster = reducer_cluster.fit_transform(embeddings)

    # 可视化用降维
    logger.info(f"UMAP 降维: {embeddings.shape[1]}d → {umap_cfg['viz_n_components']}d (可视化用)")
    reducer_viz = UMAP(
        n_neighbors=umap_cfg['n_neighbors'],
        n_components=umap_cfg['viz_n_components'],
        min_dist=umap_cfg['viz_min_dist'],
        metric=umap_cfg['metric'],
        random_state=umap_cfg['random_state'],
    )
    embeddings_viz = reducer_viz.fit_transform(embeddings)

    return embeddings_cluster, embeddings_viz
