"""通用聚类分析模块：TF-IDF 关键词、统计分析、优先级排序"""
import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


def _extract_keywords(texts: list, top_n: int = 15) -> list:
    """用 TF-IDF 提取关键词"""
    if not texts or len(texts) < 2:
        return []
    try:
        tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w\w+\b", max_features=500)
        matrix = tfidf.fit_transform(texts)
        feature_names = tfidf.get_feature_names_out()
        mean_scores = matrix.mean(axis=0).A1
        top_indices = mean_scores.argsort()[::-1][:top_n]
        return [feature_names[i] for i in top_indices]
    except Exception:
        return []


def _generate_label(keywords: list) -> str:
    """用前 3 个关键词拼接为自动标签"""
    return '_'.join(keywords[:3]) if keywords else '未命名'


def analyze_clusters(result: dict, segmented_texts: list, df: pd.DataFrame, config: dict) -> dict:
    """对每个聚类进行深度分析"""
    labels = result['labels']
    probabilities = result.get('probabilities', np.zeros(len(labels)))
    analysis_cfg = config['analysis']
    top_n_kw = analysis_cfg['top_keywords_per_cluster']
    sample_n = analysis_cfg['sample_texts_per_cluster']
    order_col = config['data']['order_id_column']
    date_col = config['data']['date_column']

    # 获取唯一标签（排除噪声）
    if labels.dtype == object:
        unique_labels = sorted(set(labels) - {'-1'})
        noise_val = '-1'
    else:
        unique_labels = sorted(set(labels) - {-1})
        noise_val = -1

    clusters = {}
    for cid in unique_labels:
        if labels.dtype == object:
            mask = labels == cid
        else:
            mask = labels == cid
        indices = np.where(mask)[0]
        cluster_df = df.iloc[indices]
        cluster_seg = [segmented_texts[i] for i in indices]

        # 关键词
        keywords = _extract_keywords(cluster_seg, top_n_kw)

        # 代表性工单（概率最高的 N 条）
        cluster_probs = probabilities[indices] if isinstance(probabilities, np.ndarray) else np.zeros(len(indices))
        top_indices = cluster_probs.argsort()[::-1][:sample_n]
        representatives = []
        for ti in top_indices:
            row = cluster_df.iloc[ti]
            representatives.append({
                'order_id': row.get(order_col, ''),
                'text': str(row.get(config['data']['text_columns'][0], ''))[:200],
            })

        # 月度分布
        monthly = {}
        if date_col in cluster_df.columns:
            try:
                dates = pd.to_datetime(cluster_df[date_col], errors='coerce')
                monthly = dates.dt.to_period('M').value_counts().sort_index()
                monthly = {str(k): int(v) for k, v in monthly.items()}
            except Exception:
                pass

        # 业务子类分布
        biz_dist = {}
        if '业务子类' in cluster_df.columns:
            biz_dist = cluster_df['业务子类'].value_counts().head(5).to_dict()

        # 满意度分布
        sat_dist = {}
        if '客户是否满意' in cluster_df.columns:
            sat_dist = cluster_df['客户是否满意'].value_counts().to_dict()

        clusters[cid] = {
            'size': len(indices),
            'keywords': keywords,
            'auto_label': _generate_label(keywords),
            'work_order_ids': cluster_df[order_col].tolist(),
            'noise_ratio': cluster_df['noise_flag'].mean() if 'noise_flag' in cluster_df.columns else 0,
            'repeat_ratio': (cluster_df['是否为重复投诉'].astype(str) == '1').mean() if '是否为重复投诉' in cluster_df.columns else 0,
            'business_dist': biz_dist,
            'satisfaction_dist': sat_dist,
            'monthly_dist': monthly,
            'representatives': representatives,
        }

    # 噪声统计
    if labels.dtype == object:
        noise_mask = labels == noise_val
    else:
        noise_mask = labels == noise_val
    noise_count = noise_mask.sum()

    logger.info(f"分析完成: {len(clusters)} 个聚类, 噪声 {noise_count} 条")
    return clusters


def detect_notable_clusters(clusters: dict, config: dict) -> list:
    """识别值得审计关注的聚类，按优先级排序"""
    analysis_cfg = config['analysis']
    notable = []

    for cid, c in clusters.items():
        score = 0
        reasons = []

        # 小众问题
        if 3 <= c['size'] <= 50:
            score += 30
            reasons.append(f"小众问题({c['size']}条)")

        # 噪声比例低
        if c['noise_ratio'] < 0.1:
            score += 20
            reasons.append(f"噪声比例{c['noise_ratio']:.0%}")

        # 重复投诉率高
        if c['repeat_ratio'] > analysis_cfg['high_repeat_threshold']:
            score += 25
            reasons.append(f"重复投诉率{c['repeat_ratio']:.0%}")

        # 客户不满意
        sat = c['satisfaction_dist']
        total = sum(sat.values()) if sat else 0
        unsat = sat.get('不满意', 0) + sat.get(0, 0)
        if total > 0 and unsat / total > analysis_cfg['high_unsatisfied_threshold']:
            score += 15
            reasons.append(f"不满意率{unsat/total:.0%}")

        # 时间集中
        monthly = list(c['monthly_dist'].values()) if c['monthly_dist'] else []
        if len(monthly) >= 2:
            avg = sum(monthly) / len(monthly)
            if avg > 0 and max(monthly) > avg * 2:
                score += 15
                reasons.append("投诉量存在突增月份")

        notable.append({
            'cluster_id': cid,
            'auto_label': c['auto_label'],
            'size': c['size'],
            'priority_score': score,
            'reasons': reasons,
        })

    notable.sort(key=lambda x: x['priority_score'], reverse=True)
    return notable
