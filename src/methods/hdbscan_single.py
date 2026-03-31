"""方法1: HDBSCAN 单层极细粒度聚类"""
import logging
import numpy as np
import hdbscan

logger = logging.getLogger(__name__)

METHOD_NAME = "hdbscan_single"


def run(embeddings_cluster: np.ndarray, config: dict) -> dict:
    cfg = config['hdbscan_single']

    logger.info(f"HDBSCAN 单层聚类: min_cluster_size={cfg['min_cluster_size']}, "
                f"min_samples={cfg['min_samples']}, method={cfg['cluster_selection_method']}")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=cfg['min_cluster_size'],
        min_samples=cfg['min_samples'],
        metric=cfg['metric'],
        cluster_selection_method=cfg['cluster_selection_method'],
        prediction_data=True,
    )
    clusterer.fit(embeddings_cluster)

    labels = clusterer.labels_
    probabilities = clusterer.probabilities_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    logger.info(f"聚类数: {n_clusters}, 噪声点: {n_noise} ({n_noise/len(labels)*100:.1f}%)")

    # 多标签: soft clustering
    threshold = cfg.get('multi_label_threshold', 0.05)
    try:
        soft_clusters = hdbscan.all_points_membership_vectors(clusterer)
        multi_labels = []
        for row in soft_clusters:
            assigned = np.where(row >= threshold)[0].tolist()
            multi_labels.append(assigned if assigned else [labels[len(multi_labels)]])
    except Exception as e:
        logger.warning(f"Soft clustering 失败，使用硬标签: {e}")
        multi_labels = [[l] for l in labels]

    return {
        'method_name': METHOD_NAME,
        'labels': labels,
        'probabilities': probabilities,
        'multi_labels': multi_labels,
        'n_clusters': n_clusters,
    }
