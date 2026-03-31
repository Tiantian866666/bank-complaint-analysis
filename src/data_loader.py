"""数据加载模块：加载清洗后的 CSV 数据并校验必要列"""
import logging
import pandas as pd

logger = logging.getLogger(__name__)


def load(config: dict, nrows: int = None) -> pd.DataFrame:
    """加载清洗后的投诉数据"""
    data_cfg = config['data']
    path = data_cfg['csv_path']
    encoding = data_cfg['encoding']

    logger.info(f"加载数据: {path}")
    df = pd.read_csv(path, encoding=encoding, nrows=nrows)
    logger.info(f"原始数据: {len(df)} 行, {len(df.columns)} 列")

    # 校验必要列
    required = data_cfg['text_columns'] + [
        data_cfg['segmented_column'],
        data_cfg['order_id_column'],
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"缺少必要列: {missing}\n可用列: {list(df.columns)}")

    # 过滤文本列为空的行
    for col in data_cfg['text_columns']:
        before = len(df)
        df = df[df[col].notna() & (df[col].astype(str).str.strip() != '')]
        dropped = before - len(df)
        if dropped > 0:
            logger.info(f"过滤 {col} 为空的行: {dropped} 条")

    df = df.reset_index(drop=True)
    logger.info(f"有效数据: {len(df)} 行")
    return df
