"""方法4: BERTopic — 神经主题模型，内置多标签和层级主题"""
import logging
import numpy as np
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic

logger = logging.getLogger(__name__)

METHOD_NAME = "bertopic"


def run(embeddings: np.ndarray, texts: list, config: dict) -> dict:
    """BERTopic 接收原始高维向量，内部自行管理 UMAP+HDBSCAN"""
    cfg = config['bertopic']

    umap_model = UMAP(
        n_neighbors=cfg['umap_n_neighbors'],
        n_components=cfg['umap_n_components'],
        min_dist=cfg['umap_min_dist'],
        metric='cosine',
        random_state=42,
    )

    hdbscan_model = HDBSCAN(
        min_cluster_size=cfg['hdbscan_min_cluster_size'],
        min_samples=cfg['hdbscan_min_samples'],
        metric='euclidean',
        cluster_selection_method=cfg['hdbscan_cluster_selection_method'],
        prediction_data=True,
    )

    logger.info(f"BERTopic: min_topic_size={cfg['min_topic_size']}")
    topic_model = BERTopic(
        embedding_model=None,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        min_topic_size=cfg['min_topic_size'],
        calculate_probabilities=True,
        verbose=True,
    )

    topics, probs = topic_model.fit_transform(texts, embeddings)
    labels = np.array(topics)
    probabilities = np.array(probs) if probs is not None else np.zeros(len(topics))

    n_topics = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    logger.info(f"BERTopic 主题数: {n_topics}, 噪声: {n_noise} ({n_noise/len(labels)*100:.1f}%)")

    # 多标签: 概率矩阵
    threshold = cfg.get('multi_label_threshold', 0.05)
    multi_labels = []
    if probs is not None and len(probs.shape) == 2:
        for row in probs:
            assigned = np.where(row >= threshold)[0].tolist()
            # BERTopic topic IDs 从 -1 开始，概率矩阵列索引对应 topic 0, 1, 2...
            multi_labels.append(assigned if assigned else [max(0, topics[len(multi_labels)])])
    else:
        multi_labels = [[t] for t in topics]

    # 层级主题
    hierarchy = None
    if cfg.get('generate_hierarchy', False):
        try:
            hierarchy = topic_model.hierarchical_topics(texts)
            logger.info(f"层级主题生成完成: {len(hierarchy)} 层")
        except Exception as e:
            logger.warning(f"层级主题生成失败: {e}")

    # 主题关键词
    topic_info = topic_model.get_topic_info()

    return {
        'method_name': METHOD_NAME,
        'labels': labels,
        'probabilities': probabilities if isinstance(probabilities, np.ndarray) and probabilities.ndim == 1
                         else np.max(probabilities, axis=1) if probabilities.ndim == 2
                         else np.zeros(len(labels)),
        'multi_labels': multi_labels,
        'n_clusters': n_topics,
        'topic_model': topic_model,
        'hierarchy': hierarchy,
        'topic_info': topic_info,
    }
