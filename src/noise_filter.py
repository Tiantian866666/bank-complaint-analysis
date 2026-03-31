"""噪声投诉标记模块：标记非银行责任的投诉，不删除数据"""
import logging
import re
import pandas as pd

logger = logging.getLogger(__name__)


def mark_noise(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """在 DataFrame 上添加 noise_flag 和 noise_reason 列"""
    keywords = config['noise_filter']['customer_fault_keywords']
    pattern = '|'.join(re.escape(kw) for kw in keywords)

    df = df.copy()
    df['noise_flag'] = 0
    df['noise_reason'] = ''

    col = '最终处理意见_cleaned'
    if col not in df.columns:
        logger.warning(f"列 {col} 不存在，跳过噪声标记")
        return df

    mask = df[col].astype(str).str.contains(pattern, na=False)
    df.loc[mask, 'noise_flag'] = 1
    df.loc[mask, 'noise_reason'] = '处理意见判定为非银行责任'

    noise_count = mask.sum()
    logger.info(f"噪声标记: {noise_count} 条 ({noise_count/len(df)*100:.1f}%)")
    return df
