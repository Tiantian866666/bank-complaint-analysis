"""向量化模块：自动检测 GPU，选择最优模型编码文本"""
import hashlib
import logging
from pathlib import Path
from typing import List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


def _detect_device(config: dict):
    """自动检测 GPU 并返回 (model_name, device, batch_size)"""
    emb_cfg = config['embedding']
    if emb_cfg.get('auto_detect_gpu', True) and torch.cuda.is_available():
        model_name = emb_cfg['gpu_model']
        device = 'cuda'
        batch_size = emb_cfg['gpu_batch_size']
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"检测到 GPU: {gpu_name} → 使用模型 {model_name}")
    else:
        model_name = emb_cfg['cpu_model']
        device = 'cpu'
        batch_size = emb_cfg['cpu_batch_size']
        logger.info(f"未检测到 GPU → 使用模型 {model_name}")
    return model_name, device, batch_size


def _compute_hash(texts: List[str], model_name: str) -> str:
    """计算文本+模型名的 SHA-256 哈希，用于缓存校验"""
    content = model_name + '\n' + '\n'.join(texts)
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def encode(texts: List[str], config: dict) -> np.ndarray:
    """将文本列表编码为语义向量，支持缓存"""
    emb_cfg = config['embedding']
    model_name, device, batch_size = _detect_device(config)

    cache_path = Path(emb_cfg['cache_path'])
    hash_path = Path(emb_cfg['cache_hash_path'])
    current_hash = _compute_hash(texts, model_name)

    # 检查缓存
    if cache_path.exists() and hash_path.exists():
        stored_hash = hash_path.read_text().strip()
        if stored_hash == current_hash:
            logger.info(f"命中向量缓存: {cache_path}")
            return np.load(cache_path)
        else:
            logger.info("文本或模型已变更，重新编码")

    # 编码
    logger.info(f"加载模型: {model_name}")
    model = SentenceTransformer(model_name, device=device)
    if emb_cfg.get('max_seq_length'):
        model.max_seq_length = emb_cfg['max_seq_length']

    logger.info(f"编码 {len(texts)} 条文本 (device={device}, batch_size={batch_size})")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=emb_cfg.get('normalize', True),
    )
    embeddings = np.array(embeddings, dtype=np.float32)
    logger.info(f"向量维度: {embeddings.shape}")

    # 保存缓存
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)
    hash_path.write_text(current_hash)
    logger.info(f"向量已缓存: {cache_path}")

    return embeddings
