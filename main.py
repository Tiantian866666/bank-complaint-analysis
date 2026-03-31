"""银行投诉工单审计发现系统 — 主入口"""
import argparse
import logging
import time
from pathlib import Path

import yaml
import numpy as np

from src import data_loader, noise_filter, vectorizer, reducer, analyzer, visualizer, report
from src.methods import hdbscan_single, hdbscan_twolayer, leiden_community, bertopic_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger('main')

METHODS = {
    'hdbscan_single': hdbscan_single,
    'hdbscan_twolayer': hdbscan_twolayer,
    'leiden': leiden_community,
    'bertopic': bertopic_model,
}


def load_config(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def prepare_texts(df, config):
    """拼接文本列用于向量化，返回 (encoding_texts, segmented_texts)"""
    data_cfg = config['data']
    text_cols = data_cfg['text_columns']
    sep = data_cfg.get('text_combine_separator', ' ')

    encoding_texts = []
    for _, row in df.iterrows():
        parts = [str(row.get(col, '')) for col in text_cols]
        encoding_texts.append(sep.join(parts))

    segmented_texts = df[data_cfg['segmented_column']].fillna('').astype(str).tolist()
    return encoding_texts, segmented_texts


def run_method(method_name, module, embeddings, embeddings_cluster, embeddings_viz,
               encoding_texts, segmented_texts, df, config):
    """运行单个聚类方法并输出结果"""
    t0 = time.time()
    output_dir = f"output/{method_name}"
    plots_dir = f"{output_dir}/plots"

    logger.info(f"{'='*60}")
    logger.info(f"运行方法: {method_name}")
    logger.info(f"{'='*60}")

    # 聚类
    if method_name == 'bertopic':
        result = module.run(embeddings, encoding_texts, config)
    else:
        result = module.run(embeddings_cluster, config)

    # 分析
    clusters = analyzer.analyze_clusters(result, segmented_texts, df, config)
    notable = analyzer.detect_notable_clusters(clusters, config)

    # 可视化
    visualizer.generate_all(embeddings_viz, result, clusters, notable,
                            segmented_texts, df, config, plots_dir)

    # 导出
    report.export(df, result, clusters, notable, config, output_dir)

    elapsed = time.time() - t0
    logger.info(f"{method_name} 完成: {result['n_clusters']} 个聚类, 耗时 {elapsed:.1f}s")
    return result


def main():
    parser = argparse.ArgumentParser(description='银行投诉工单审计发现系统')
    parser.add_argument('--config', default='config.yaml', help='配置文件路径')
    parser.add_argument('--method', default='all',
                        choices=['all'] + list(METHODS.keys()),
                        help='聚类方法 (默认 all)')
    parser.add_argument('--quick', action='store_true', help='快速测试模式 (仅处理200行)')
    args = parser.parse_args()

    config = load_config(args.config)
    total_start = time.time()

    # === 共享步骤 (只执行一次) ===

    # 1. 加载数据
    logger.info("=" * 60)
    logger.info("阶段 1: 加载数据")
    nrows = 200 if args.quick else None
    df = data_loader.load(config, nrows=nrows)

    # 2. 噪声标记
    logger.info("阶段 2: 噪声标记")
    df = noise_filter.mark_noise(df, config)

    # 3. 向量化
    logger.info("阶段 3: 文本向量化")
    encoding_texts, segmented_texts = prepare_texts(df, config)
    embeddings = vectorizer.encode(encoding_texts, config)

    # 4. UMAP 降维 (方法1/2/3共享; 方法4内部自行降维)
    logger.info("阶段 4: UMAP 降维")
    embeddings_cluster, embeddings_viz = reducer.reduce(embeddings, config)

    # === 运行聚类方法 ===
    logger.info("阶段 5: 聚类分析")
    methods_to_run = list(METHODS.keys()) if args.method == 'all' else [args.method]

    for method_name in methods_to_run:
        module = METHODS[method_name]
        try:
            run_method(method_name, module, embeddings, embeddings_cluster,
                       embeddings_viz, encoding_texts, segmented_texts, df, config)
        except Exception as e:
            logger.error(f"{method_name} 失败: {e}", exc_info=True)

    total_elapsed = time.time() - total_start
    logger.info(f"{'='*60}")
    logger.info(f"全部完成, 总耗时 {total_elapsed:.1f}s")
    logger.info(f"结果目录: output/")


if __name__ == '__main__':
    main()
