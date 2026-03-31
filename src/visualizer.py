"""可视化模块：散点图、柱状图、词云、热力图、趋势图"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import seaborn as sns
from wordcloud import WordCloud

logger = logging.getLogger(__name__)


def _setup_font(config: dict):
    font_path = config['visualization']['font_path']
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    return font_path


def generate_all(embeddings_viz: np.ndarray, result: dict, clusters: dict,
                 notable: list, segmented_texts: list, df: pd.DataFrame,
                 config: dict, output_dir: str):
    """生成所有可视化图表"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    font_path = _setup_font(config)
    vis_cfg = config['visualization']
    dpi = vis_cfg['dpi']
    figsize = tuple(vis_cfg['figsize'])
    labels = result['labels']

    # 1. UMAP 散点图
    _plot_scatter(embeddings_viz, labels, out / 'umap_scatter.png', figsize, dpi)

    # 2. 聚类大小分布
    _plot_size_distribution(clusters, out / 'cluster_size_distribution.png', figsize, dpi)

    # 3. 优先级排名
    _plot_priority_ranking(notable, out / 'cluster_priority_ranking.png', figsize, dpi)

    # 4. 词云
    _plot_wordclouds(clusters, segmented_texts, labels, font_path, vis_cfg, out)

    # 5. 热力图
    _plot_heatmap(clusters, df, labels, out / 'cluster_business_heatmap.png', figsize, dpi)

    # 6. 月度趋势
    _plot_timeline(notable, clusters, out / 'cluster_timeline.png', figsize, dpi)

    logger.info(f"可视化完成: {out}")


def _plot_scatter(embeddings_viz, labels, path, figsize, dpi):
    fig, ax = plt.subplots(figsize=figsize)
    if labels.dtype == object:
        unique = sorted(set(labels))
        noise_val = '-1'
    else:
        unique = sorted(set(labels))
        noise_val = -1

    # 噪声点
    noise_mask = labels == noise_val
    if noise_mask.any():
        ax.scatter(embeddings_viz[noise_mask, 0], embeddings_viz[noise_mask, 1],
                   c='lightgray', s=3, alpha=0.3, label='噪声')

    # 聚类点 — 颜色循环
    non_noise = [l for l in unique if l != noise_val]
    cmap = plt.cm.get_cmap('tab20', max(len(non_noise), 1))
    for i, cid in enumerate(non_noise):
        mask = labels == cid
        ax.scatter(embeddings_viz[mask, 0], embeddings_viz[mask, 1],
                   c=[cmap(i % 20)], s=8, alpha=0.6)

    ax.set_title(f'UMAP 投诉聚类散点图 ({len(non_noise)} 个聚类)', fontsize=14)
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  散点图: {path}")


def _plot_size_distribution(clusters, path, figsize, dpi):
    sizes = sorted([c['size'] for c in clusters.values()], reverse=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(len(sizes)), sizes, color='steelblue')
    ax.set_xlabel('聚类序号 (按大小排序)')
    ax.set_ylabel('工单数量')
    ax.set_title(f'聚类大小分布 (共 {len(sizes)} 个聚类)')
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  大小分布: {path}")


def _plot_priority_ranking(notable, path, figsize, dpi):
    top = notable[:30]
    if not top:
        return
    fig, ax = plt.subplots(figsize=(12, max(6, len(top) * 0.4)))
    labels_list = [f"{n['auto_label']} ({n['size']}条)" for n in reversed(top)]
    scores = [n['priority_score'] for n in reversed(top)]
    colors = ['#d32f2f' if s >= 60 else '#f57c00' if s >= 40 else '#1976d2' for s in scores]
    ax.barh(range(len(labels_list)), scores, color=colors)
    ax.set_yticks(range(len(labels_list)))
    ax.set_yticklabels(labels_list, fontsize=9)
    ax.set_xlabel('优先级分数')
    ax.set_title('聚类审计优先级排名 (Top 30)')
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  优先级排名: {path}")


def _plot_wordclouds(clusters, segmented_texts, labels, font_path, vis_cfg, out_dir):
    top_n = vis_cfg['top_n_clusters_for_wordcloud']
    max_words = vis_cfg['max_words_per_cloud']
    sorted_clusters = sorted(clusters.items(), key=lambda x: x[1]['size'], reverse=True)[:top_n]

    # 确保 segmented_texts 是 list
    if not isinstance(segmented_texts, list):
        segmented_texts = list(segmented_texts)

    for cid, cinfo in sorted_clusters:
        # 用 numpy 数组比较获取 mask
        labels_arr = np.array(labels)
        mask_indices = np.where(labels_arr == cid)[0]
        texts = [segmented_texts[int(i)] for i in mask_indices if int(i) < len(segmented_texts)]
        text = ' '.join(texts)
        if not text.strip():
            continue
        try:
            wc = WordCloud(font_path=font_path, width=800, height=400,
                           max_words=max_words, background_color='white')
            wc.generate(text)
            path = out_dir / f'wordcloud_cluster_{cid}.png'
            wc.to_file(str(path))
        except Exception as e:
            logger.warning(f"  词云生成失败 (cluster {cid}): {e}")
    logger.info(f"  词云: top {len(sorted_clusters)} 个聚类")


def _plot_heatmap(clusters, df, labels, path, figsize, dpi):
    if '业务子类' not in df.columns:
        return
    # 取 top 20 聚类和 top 15 业务子类
    sorted_c = sorted(clusters.items(), key=lambda x: x[1]['size'], reverse=True)[:20]
    top_biz = df['业务子类'].value_counts().head(15).index.tolist()

    data = {}
    for cid, cinfo in sorted_c:
        biz = cinfo['business_dist']
        total = cinfo['size']
        row = {}
        for b in top_biz:
            row[b] = biz.get(b, 0) / total * 100 if total > 0 else 0
        data[f"{cinfo['auto_label'][:12]}({cinfo['size']})"] = row

    if not data:
        return
    heatmap_df = pd.DataFrame(data).T
    fig, ax = plt.subplots(figsize=(14, max(6, len(data) * 0.5)))
    sns.heatmap(heatmap_df, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax)
    ax.set_title('聚类 vs 业务子类 分布 (%)')
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  热力图: {path}")


def _plot_timeline(notable, clusters, path, figsize, dpi):
    top = [n for n in notable[:10] if clusters.get(n['cluster_id'], {}).get('monthly_dist')]
    if not top:
        return
    fig, ax = plt.subplots(figsize=figsize)
    for n in top[:5]:
        cid = n['cluster_id']
        monthly = clusters[cid]['monthly_dist']
        if monthly:
            months = list(monthly.keys())
            counts = list(monthly.values())
            ax.plot(months, counts, marker='o', label=f"{n['auto_label'][:15]}({n['size']})")
    ax.set_xlabel('月份')
    ax.set_ylabel('投诉数量')
    ax.set_title('高优先级聚类月度趋势')
    ax.legend(fontsize=8)
    plt.xticks(rotation=45)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  月度趋势: {path}")
