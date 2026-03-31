# 银行投诉工单审计发现系统

面向消费者权益保护年度审计的投诉问题自动发现系统。从大量投诉工单中识别银行真正需要改进的问题，特别是新出现的细粒度问题模式。

## 功能

- 噪声投诉标记（客户无理取闹/非银行责任）
- 极细粒度聚类（最少3条即可成簇）
- 一条工单可归属多个问题类别
- 每个聚类列出全部工单编号，方便人工逐条查阅
- 4种聚类方法并行对比
- 自动检测GPU，有GPU用更强模型

## 四种聚类方法

| 方法 | 说明 |
|------|------|
| hdbscan_single | HDBSCAN 单层极细粒度聚类 (leaf模式) |
| hdbscan_twolayer | 两层聚类：第一层粗分大类，第二层细分子问题 |
| leiden | 基于k-NN图的Leiden社区检测，多resolution多标签 |
| bertopic | BERTopic神经主题模型，内置多标签+层级主题 |

## 安装

```bash
# 安装 Python 3.11+
# GPU 环境
pip install torch
# CPU 环境
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

## 使用

```bash
# 运行全部4种方法
python main.py --method all

# 运行单个方法
python main.py --method hdbscan_single

# 快速测试（仅200行）
python main.py --quick --method hdbscan_single
```

## 输出

每种方法在 `output/<方法名>/` 下生成：
- `cluster_workorders.csv` — 核心输出，每行一条工单，含聚类标签、工单编号、多标签归属
- `cluster_results.csv` — 完整结果，原始数据+聚类标签
- `plots/` — 散点图、聚类分布、优先级排名、词云、热力图、月度趋势

## 配置

所有参数在 `config.yaml` 中调整，包括聚类参数、噪声关键词、可视化设置等。
