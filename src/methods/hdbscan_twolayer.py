"""方法2: HDBSCAN 两层聚类 — 第一层粗分大类，第二层细分子问题"""
import logging
import numpy as np
import hdbscan

logger = logging.getLogger(__name__)

METHOD_NAME = "hdbscan_twolayer"


def run(embeddings_cluster: np.ndarray, config: dict) -> dict:
    cfg = config['hdbscan_twolayer']
    l1 = cfg['layer1']
    l2 = cfg['layer2']

    # 第一层: 粗聚类
    logger.info(f"第一层聚类: min_cluster_size={l1['min_cluster_size']}, method={l1['cluster_selection_method']}")
    clusterer1 = hdbscan.HDBSCAN(
        min_cluster_size=l1['min_cluster_size'],
        min_samples=l1['min_samples'],
        metric='euclidean',
        cluster_selection_method=l1['cluster_selection_method'],
    )
    labels_l1 = clusterer1.fit_predict(embeddings_cluster)

    n_l1 = len(set(labels_l1)) - (1 if -1 in labels_l1 else 0)
    logger.info(f"第一层聚类数: {n_l1}")

    # 第二层: 对每个大簇内部细分
    labels_combined = np.full(len(labels_l1), '-1', dtype=object)
    probabilities = np.zeros(len(labels_l1), dtype=np.float32)
    multi_labels_all = [[] for _ in range(len(labels_l1))]
    sub_id_counter = 0

    for c1 in sorted(set(labels_l1)):
        mask = labels_l1 == c1
        indices = np.where(mask)[0]
        sub_embeddings = embeddings_cluster[mask]

        if c1 == -1:
            # 噪声点保持为噪声
            for idx in indices:
                labels_combined[idx] = '-1'
            continue

        if len(sub_embeddings) < l2['min_cluster_size'] * 2:
            # 太小不再细分
            label_str = f"{c1}-0"
            for idx in indices:
                labels_combined[idx] = label_str
                probabilities[idx] = 1.0
                multi_labels_all[idx] = [label_str]
            continue

        logger.info(f"  第二层: 大类 {c1} ({len(sub_embeddings)} 条)")
        clusterer2 = hdbscan.HDBSCAN(
            min_cluster_size=l2['min_cluster_size'],
            min_samples=l2['min_samples'],
            metric='euclidean',
            cluster_selection_method=l2['cluster_selection_method'],
            prediction_data=True,
        )
        clusterer2.fit(sub_embeddings)

        # soft clustering for multi-label
        threshold = cfg.get('multi_label_threshold', 0.05)
        try:
            soft = hdbscan.all_points_membership_vectors(clusterer2)
        except Exception:
            soft = None

        for i, idx in enumerate(indices):
            sub_label = clusterer2.labels_[i]
            label_str = f"{c1}-{sub_label}" if sub_label != -1 else '-1'
            labels_combined[idx] = label_str
            probabilities[idx] = clusterer2.probabilities_[i]

            if soft is not None:
                row = np.atleast_1d(soft[i])
                assigned = np.where(row >= threshold)[0]
                multi_labels_all[idx] = [f"{c1}-{s}" for s in assigned] if len(assigned) > 0 else [label_str]
            else:
                multi_labels_all[idx] = [label_str]

    unique_labels = set(labels_combined) - {'-1'}
    n_clusters = len(unique_labels)
    n_noise = sum(1 for l in labels_combined if l == '-1')
    logger.info(f"两层聚类总数: {n_clusters}, 噪声: {n_noise} ({n_noise/len(labels_combined)*100:.1f}%)")

    return {
        'method_name': METHOD_NAME,
        'labels': labels_combined,
        'labels_layer1': labels_l1,
        'probabilities': probabilities,
        'multi_labels': multi_labels_all,
        'n_clusters': n_clusters,
    }
