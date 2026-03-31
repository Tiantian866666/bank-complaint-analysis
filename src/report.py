"""报告导出模块：工单编号清单 CSV 和完整结果 CSV"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def export(df: pd.DataFrame, result: dict, clusters: dict, notable: list,
           config: dict, output_dir: str):
    """导出聚类结果到 CSV 文件"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    order_col = config['data']['order_id_column']
    labels = result['labels']
    probabilities = result.get('probabilities', np.zeros(len(labels)))
    multi_labels = result.get('multi_labels', [[l] for l in labels])

    # 构建 cluster_id → auto_label 和 priority_score 映射
    label_map = {}
    score_map = {}
    for cid, cinfo in clusters.items():
        label_map[cid] = cinfo['auto_label']
    for n in notable:
        score_map[n['cluster_id']] = n['priority_score']

    # 1. cluster_workorders.csv — 核心输出
    rows = []
    for i in range(len(df)):
        cid = labels[i]
        row = {
            'cluster_id': cid,
            'auto_label': label_map.get(cid, '噪声'),
            'priority_score': score_map.get(cid, 0),
            order_col: df.iloc[i][order_col],
            '问题描述_cleaned': str(df.iloc[i].get('问题描述_cleaned', ''))[:300],
            '业务子类': df.iloc[i].get('业务子类', ''),
            'noise_flag': df.iloc[i].get('noise_flag', 0),
            'multi_labels': ','.join(str(ml) for ml in multi_labels[i]),
        }
        rows.append(row)

    wo_df = pd.DataFrame(rows)
    wo_path = out / 'cluster_workorders.csv'
    wo_df.to_csv(wo_path, index=False, encoding='utf-8-sig')
    logger.info(f"工单清单: {wo_path} ({len(wo_df)} 行)")

    # 2. cluster_results.csv — 完整结果
    result_df = df.copy()
    result_df['cluster_label'] = labels
    result_df['cluster_probability'] = probabilities
    result_df['multi_labels'] = [','.join(str(ml) for ml in mls) for mls in multi_labels]

    full_path = out / 'cluster_results.csv'
    result_df.to_csv(full_path, index=False, encoding='utf-8-sig')
    logger.info(f"完整结果: {full_path} ({len(result_df)} 行)")

    # 3. BERTopic 特有: 层级主题
    if result.get('hierarchy') is not None:
        hier_path = out / 'topic_hierarchy.txt'
        result['hierarchy'].to_csv(str(hier_path), index=False, encoding='utf-8-sig')
        logger.info(f"层级主题: {hier_path}")
