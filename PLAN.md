# 银行投诉工单审计发现系统 — 实施计划

## Context

面向消费者权益保护年度审计的问题发现系统。核心目标：从大量投诉工单中自动识别银行真正需要改进的问题，特别是新出现的、细粒度的问题模式。一条工单可以同时属于多个问题类别。

### 业务需求

1. **过滤噪声投诉**：客户无理取闹、情绪化、恶意逃避还款等不是银行需要改进的问题，需标记降权
2. **发现新问题**：新业务带来的新投诉类型可能条数少（最少 3 条即可成簇）但价值高
3. **极细粒度聚类**：避免"银行卡类"这种粗糙分类，要细到"ETC黑名单解除流程缺陷"这个级别；4000+ 条工单预期产生 150-500 个聚类
4. **多标签归属**：一条工单可以同时属于多个问题类别
5. **工单溯源**：每个聚类列出所有工单编号，方便人工逐条查阅
6. **多方法对比**：同时运行 4 种聚类方法，用户自行对比选择最优结果
7. **年度复用**：每年拿到新数据后快速运行

### 数据现状

清洗后数据来自 `bank-complaint-cleaning` 项目，`output/cleaned_data.csv`（4382 行，59 列）。新增 5 列：

| 列名 | 说明 |
|------|------|
| `问题描述_cleaned` | 去除模板/PII/套话后的自然语句 |
| `问题描述_segmented` | jieba 分词结果（空格分隔） |
| `最终处理意见_cleaned` | 清洗后的处理意见 |
| `最终处理意见_segmented` | 分词结果 |
| `combined_text` | 两列分词合并 |

## 技术栈

| 技术 | 用途 | 选型原因 |
|------|------|---------|
| **sentence-transformers** | 将中文投诉文本编码为语义向量 | CPU 模式用 `shibing624/text2vec-base-chinese`（110M参数，384维）；GPU 模式用 `BAAI/bge-large-zh-v1.5`（326M参数，1024维，中文语义排行榜顶级模型，语义区分度更强）。通过 config.yaml 切换，代码无需修改 |
| **UMAP** (Uniform Manifold Approximation and Projection) | 高维向量降维 | 保留局部+全局拓扑结构；384→50 维用于聚类，384→2 维用于可视化 |
| **HDBSCAN** | 方法1: 单层密度聚类 | 不需预设聚类数；自动识别噪声点；`leaf` 模式产生极细粒度聚类 |
| **HDBSCAN 两层** | 方法2: 层级聚类 | 第一层粗聚类发现主要问题类型，第二层在每个大簇内细分发现子问题 |
| **Leiden** (leidenalg) | 方法3: 图社区检测 | 基于 k-近邻图的社区发现算法；resolution 参数精细控制粒度；对不同密度的社区自适应 |
| **BERTopic** | 方法4: 神经主题模型 | 封装 sentence-transformers+UMAP+HDBSCAN+c-TF-IDF；内置多标签归属（一条工单属于多个主题）；内置层级主题浏览；自动生成主题关键词描述 |
| **scikit-learn TfidfVectorizer** | 每个聚类提取关键词（方法1/2/3使用） | 对每簇内的分词文本做 TF-IDF，提取区分性最强的词 |
| **PyTorch** | sentence-transformers 运行时依赖 | CPU 环境安装 CPU 版（`--index-url https://download.pytorch.org/whl/cpu`）；GPU 环境安装 CUDA 版（`pip install torch`，自动匹配 CUDA） |
| **matplotlib + seaborn** | 可视化 | 散点图、柱状图、热力图 |
| **wordcloud** | 词云生成 | 每个聚类生成中文词云，SimHei 字体 |
| **pandas** | 数据处理 | CSV 读写、分组统计、交叉分析 |
| **PyYAML** | 配置管理 | 所有参数集中在 config.yaml |

### 四种聚类方法对比

| 特性 | 方法1: HDBSCAN 单层 | 方法2: HDBSCAN 两层 | 方法3: Leiden 社区检测 | 方法4: BERTopic |
|------|---------------------|---------------------|----------------------|-----------------|
| 预设聚类数 | 不需要 | 不需要 | 不需要 | 不需要 |
| 噪声点识别 | 有（label=-1） | 有 | 无（每条都分类） | 有（topic=-1） |
| 多标签归属 | 通过 soft clustering 概率实现 | 通过 soft clustering 概率实现 | 通过多 resolution 运行实现 | 内置 `.transform()` 多主题概率 |
| 粒度控制 | min_cluster_size + leaf/eom | 两层各自参数 | resolution 参数 | min_topic_size + nr_topics |
| 层级浏览 | 无 | 天然两层结构 | 无 | 内置 hierarchical_topics() |
| 自动主题命名 | 需手动 TF-IDF | 需手动 TF-IDF | 需手动 TF-IDF | 内置 c-TF-IDF |

### 技术流程

```
问题描述_cleaned + 最终处理意见_cleaned (拼接)
  │
  ▼ sentence-transformers 编码
384维语义向量 (N×384)          ←── 四种方法共享，只编码一次
  │
  ├──▶ UMAP → 50维 ──┬──▶ 方法1: HDBSCAN 单层 (min_cluster_size=3, leaf)
  │                   ├──▶ 方法2: HDBSCAN 两层 (第一层 size=20 eom → 第二层 size=3 leaf)
  │                   └──▶ 方法3: Leiden (k-NN图 → 社区检测, resolution=高)
  │
  ├──▶ 方法4: BERTopic (内部自行管理 UMAP+HDBSCAN, 输出多标签+层级主题)
  │
  └──▶ UMAP → 2维 ──▶ 可视化散点图（四种方法各一张）
```

**为什么 UMAP 降维再聚类？** HDBSCAN/Leiden 基于距离/密度，384 维空间中维度灾难导致距离趋同。UMAP 降到 50 维保留语义流形，让聚类有效。

**为什么 BERTopic 单独走？** BERTopic 内部封装了自己的 UMAP+HDBSCAN pipeline，参数独立控制，不与其他方法共享降维结果。

## 项目结构

```
C:\Users\Administrator\bank-complaint-analysis\
├── main.py                          # 入口，运行完整 pipeline，--method 选择方法或 all
├── config.yaml                      # 所有可调参数
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # 加载清洗后 CSV，校验列
│   ├── noise_filter.py              # 噪声投诉标记
│   ├── vectorizer.py                # sentence-transformers 向量化（带缓存）
│   ├── reducer.py                   # UMAP 降维
│   ├── methods/
│   │   ├── __init__.py
│   │   ├── hdbscan_single.py        # 方法1: HDBSCAN 单层
│   │   ├── hdbscan_twolayer.py      # 方法2: HDBSCAN 两层
│   │   ├── leiden_community.py      # 方法3: Leiden 社区检测
│   │   └── bertopic_model.py        # 方法4: BERTopic
│   ├── analyzer.py                  # 聚类分析（通用，适配四种方法的输出）
│   ├── visualizer.py                # 可视化
│   └── report.py                    # 导出工单编号清单和结果 CSV
└── output/
    ├── embeddings_cache.npy         # 向量缓存（四种方法共享）
    ├── hdbscan_single/              # 方法1 输出
    │   ├── cluster_workorders.csv
    │   ├── cluster_results.csv
    │   └── plots/
    ├── hdbscan_twolayer/            # 方法2 输出
    │   ├── cluster_workorders.csv
    │   ├── cluster_results.csv
    │   └── plots/
    ├── leiden/                      # 方法3 输出
    │   ├── cluster_workorders.csv
    │   ├── cluster_results.csv
    │   └── plots/
    └── bertopic/                    # 方法4 输出
        ├── cluster_workorders.csv
        ├── cluster_results.csv
        ├── topic_hierarchy.txt      # BERTopic 特有：层级主题树
        └── plots/
```

## Pipeline 流程

```
cleaned_data.csv
  │
  ▼
data_loader ─→ noise_filter ─→ vectorizer ─→ reducer
                   │               │             │
                   │ noise_flag    │ 384维向量    ├─→ 50维 (聚类用)
                   │               │ (缓存)      └─→ 2维 (可视化用)
                   ▼               ▼             ▼
              ┌─────────────────────────────────────────┐
              │  四种方法并行运行，各自输出到独立子目录     │
              │                                         │
              │  方法1: hdbscan_single  ─→ analyzer ─→ report + visualizer
              │  方法2: hdbscan_twolayer ─→ analyzer ─→ report + visualizer
              │  方法3: leiden_community ─→ analyzer ─→ report + visualizer
              │  方法4: bertopic_model   ─→ analyzer ─→ report + visualizer
              └─────────────────────────────────────────┘
```

## 各模块设计

### config.yaml

```yaml
data:
  csv_path: "C:\\Users\\Administrator\\Desktop\\bank-complaint-cleaning\\output\\cleaned_data.csv"
  encoding: "utf-8-sig"
  text_columns:
    - "问题描述_cleaned"
    - "最终处理意见_cleaned"
  text_combine_separator: " "
  segmented_column: "combined_text"
  order_id_column: "工单号"
  date_column: "受理日期"
  metadata_columns:
    - "事件类型"
    - "业务类型"
    - "业务子类"
    - "受理渠道"
    - "缓急程度"
    - "是否为有效投诉"
    - "客户是否满意"
    - "客户意见"
    - "客户意见子类"
    - "是否为重复投诉"
    - "责任机构层级"

noise_filter:
  customer_fault_keywords:
    - "客户自身原因"
    - "客户本人原因"
    - "无理"
    - "客户情绪"
    - "客户自行"
    - "客户个人原因"
    - "此笔工单我行无责"
    - "不属于我行"
    - "非我行原因"
    - "非银行原因"
    - "客户误解"
    - "客户理解有误"

embedding:
  # 自动检测：代码启动时通过 torch.cuda.is_available() 判断
  # 有 GPU → 自动使用 bge-large-zh-v1.5 (1024维) + cuda + batch_size 256
  # 无 GPU → 自动使用 text2vec-base-chinese (384维) + cpu + batch_size 64
  auto_detect_gpu: true
  cpu_model: "shibing624/text2vec-base-chinese"    # 110M参数, 384维
  gpu_model: "BAAI/bge-large-zh-v1.5"              # 326M参数, 1024维
  cpu_batch_size: 64
  gpu_batch_size: 256
  max_seq_length: 512
  normalize: true
  cache_path: "output/embeddings_cache.npy"
  cache_hash_path: "output/embeddings_hash.txt"

umap:
  n_neighbors: 15
  n_components: 50
  min_dist: 0.0
  metric: "cosine"
  random_state: 42
  viz_n_components: 2
  viz_min_dist: 0.1

# 方法1: HDBSCAN 单层
hdbscan_single:
  min_cluster_size: 3
  min_samples: 2
  metric: "euclidean"
  cluster_selection_method: "leaf"
  # 多标签：用 HDBSCAN 的 soft clustering，概率 > threshold 的主题都算归属
  multi_label_threshold: 0.05

# 方法2: HDBSCAN 两层
hdbscan_twolayer:
  layer1:
    min_cluster_size: 20
    min_samples: 10
    cluster_selection_method: "eom"    # 第一层粗聚类
  layer2:
    min_cluster_size: 3
    min_samples: 2
    cluster_selection_method: "leaf"   # 第二层细分
  multi_label_threshold: 0.05

# 方法3: Leiden 社区检测
leiden:
  k_neighbors: 15                      # k-NN 图的 k 值
  resolution: 3.0                      # 高 resolution → 更多更小的社区
  n_iterations: -1                     # -1 表示迭代到收敛
  # 多标签：在多个 resolution 下运行，工单在不同粒度下归属不同社区
  multi_resolution: [1.0, 3.0, 8.0]   # 粗/中/细三个粒度

# 方法4: BERTopic
bertopic:
  min_topic_size: 3
  # BERTopic 内部 UMAP 参数（独立于共享 UMAP）
  umap_n_neighbors: 15
  umap_n_components: 50
  umap_min_dist: 0.0
  # BERTopic 内部 HDBSCAN 参数
  hdbscan_min_cluster_size: 3
  hdbscan_min_samples: 2
  hdbscan_cluster_selection_method: "leaf"
  # 多标签：BERTopic 的 .transform() 返回每条文本对每个主题的概率
  multi_label_threshold: 0.05
  # 层级主题
  generate_hierarchy: true

analysis:
  top_keywords_per_cluster: 15
  sample_texts_per_cluster: 5
  high_repeat_threshold: 0.2
  high_unsatisfied_threshold: 0.3

visualization:
  dpi: 150
  figsize: [14, 10]
  font_path: "C:\\Windows\\Fonts\\simhei.ttf"
  top_n_clusters_for_wordcloud: 30
  max_words_per_cloud: 80
```

### main.py
- `argparse` 参数：
  - `--method`: `hdbscan_single` | `hdbscan_twolayer` | `leiden` | `bertopic` | `all`（默认 `all`）
  - `--quick`: 仅处理前 200 行用于快速测试
  - `--config`: 配置文件路径（默认 `config.yaml`）
- 共享步骤（只执行一次）：data_loader → noise_filter → vectorizer → reducer
- 按 `--method` 选择运行哪些聚类方法，每种方法输出到独立子目录
- 日志记录每个阶段耗时

### data_loader.py
- `load(config, nrows=None) -> pd.DataFrame`
- 校验 `text_columns`、`segmented_column`、`order_id_column` 存在
- 过滤任一 text_column 为空/NaN 的行

### noise_filter.py
- `mark_noise(df, config) -> pd.DataFrame`
- 添加 `noise_flag`（0/1）和 `noise_reason` 列
- 在 `最终处理意见_cleaned` 中匹配关键词
- 宁可漏标不误标

### vectorizer.py
- `encode(df, config) -> np.ndarray`
- 拼接 `问题描述_cleaned` + `最终处理意见_cleaned`
- **自动检测 GPU**：`torch.cuda.is_available()` 判断，选择对应模型/device/batch_size，日志输出检测结果
- SHA-256 哈希缓存（缓存 key 包含模型名，换模型自动重新编码）
- 输出 `(N, dim)` float32（CPU 模式 dim=384，GPU 模式 dim=1024）

### reducer.py
- `reduce(embeddings, config) -> (embeddings_50d, embeddings_2d)`
- 两路独立 UMAP（聚类用 50 维 + 可视化用 2 维）

### methods/hdbscan_single.py — 方法1
- `run(embeddings_50d, df, config) -> dict`
- `HDBSCAN(min_cluster_size=3, min_samples=2, cluster_selection_method='leaf', prediction_data=True)`
- 多标签：`hdbscan.all_points_membership_vectors(clusterer)` 获取每条工单对每个簇的概率，概率 > threshold 的簇都算归属
- 返回 `{labels, probabilities, multi_labels, method_name}`

### methods/hdbscan_twolayer.py — 方法2
- `run(embeddings_50d, df, config) -> dict`
- 第一层：`HDBSCAN(min_cluster_size=20, min_samples=10, cluster_selection_method='eom')` → 发现主要问题大类
- 第二层：对每个大簇（size > 20）内部的数据点，再做 `HDBSCAN(min_cluster_size=3, cluster_selection_method='leaf')` → 发现子问题
- 输出格式：`layer1_label`（大类）+ `layer2_label`（子类），如 `3-7` 表示大类3的子类7
- 多标签：第二层使用 soft clustering

### methods/leiden_community.py — 方法3
- `run(embeddings_50d, df, config) -> dict`
- 步骤：
  1. 用 `sklearn.neighbors.NearestNeighbors(n_neighbors=15)` 构建 k-NN 图
  2. 转为 `igraph.Graph`，边权重为余弦相似度
  3. `leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition, resolution_parameter=3.0)`
- 多标签：在 `multi_resolution: [1.0, 3.0, 8.0]` 三个粒度下各运行一次，工单在不同粒度下归属不同社区，合并为多标签
- 注意：Leiden 没有噪声点概念，每条工单都会被分到某个社区

### methods/bertopic_model.py — 方法4
- `run(embeddings_384d, df, texts, config) -> dict`
- 注意：BERTopic 接收原始 384 维向量，内部自行做 UMAP+HDBSCAN
- 初始化：
  ```python
  from bertopic import BERTopic
  topic_model = BERTopic(
      embedding_model=None,  # 我们已经编码好了，传入预计算向量
      umap_model=UMAP(n_components=50, ...),
      hdbscan_model=HDBSCAN(min_cluster_size=3, ...),
      min_topic_size=3,
      calculate_probabilities=True,
  )
  topics, probs = topic_model.fit_transform(texts, embeddings)
  ```
- 多标签：`probs` 矩阵 shape=(N, n_topics)，每条工单对每个主题有概率，> threshold 的都算归属
- 层级主题：`topic_model.hierarchical_topics(texts)` 生成主题层级树，输出到 `topic_hierarchy.txt`
- 主题关键词：BERTopic 内置 c-TF-IDF，自动生成每个主题的关键词描述

### analyzer.py — 通用分析（适配四种方法）
- `analyze(result_dict, segmented_texts, df, config) -> dict`
- 输入：各方法返回的 `result_dict`（包含 labels、multi_labels 等）
- 每簇统计：
  - 大小、工单号列表
  - TF-IDF 关键词 top15（方法1/2/3使用；方法4用 BERTopic 内置关键词）
  - 自动标签（前 3 关键词拼接）
  - 噪声比例、重复投诉率、客户满意度分布
  - 业务子类分布、受理渠道分布
  - 月度时间分布
  - 代表性工单（隶属概率最高的 5 条）
- `detect_notable_clusters(results) -> list`：多维度评分排序

### visualizer.py
每种方法在各自子目录的 `plots/` 下生成：
1. `umap_scatter.png` — 2D 散点图按簇着色
2. `cluster_size_distribution.png` — 聚类大小分布直方图
3. `cluster_priority_ranking.png` — 优先级排名柱状图
4. `wordcloud_cluster_{N}.png` — 每簇词云（top N 个簇）
5. `cluster_business_heatmap.png` — 聚类 vs 业务子类热力图
6. `cluster_timeline.png` — 高优先级聚类月度趋势图

方法2 额外生成：`twolayer_overview.png`（大类→子类的树状图）
方法4 额外生成：`topic_hierarchy.png`（BERTopic 层级主题可视化）

### report.py
每种方法在各自子目录下生成：
- `cluster_workorders.csv`（核心输出）：每行一条工单，包含 cluster_id、auto_label、priority_score、工单号、问题描述_cleaned、业务子类、noise_flag、multi_labels（多标签列，逗号分隔的多个 cluster_id）。UTF-8 BOM。
- `cluster_results.csv`：原始 DataFrame + cluster_label、cluster_probability、multi_labels 列。UTF-8 BOM。

方法4 额外输出：`topic_hierarchy.txt`（层级主题树的文本表示）

## 关键设计决策

| 决策 | 选择 | 原因 |
|------|------|------|
| 多方法对比 | 4 种方法并行，各自输出到独立子目录 | 用户自行对比选择最优 |
| 共享向量化 | 四种方法共享 sentence-transformer 编码结果 | 编码是最耗时步骤（~10分钟），只做一次 |
| 多标签归属 | 每种方法各自实现多标签逻辑 | HDBSCAN 用 soft clustering，Leiden 用多 resolution，BERTopic 用概率矩阵 |
| 聚类粒度 | min_cluster_size=3 | 3 条相似投诉即成簇，预期 150-500 个聚类 |
| 向量化输入 | `问题描述_cleaned` + `最终处理意见_cleaned` 拼接 | 投诉内容+处理方式共同刻画问题全貌 |
| 词云/TF-IDF | `combined_text` | 已分词，直接可用于词频统计 |
| 输出编码 | UTF-8 BOM | Windows Excel 打开中文 CSV 不乱码 |

## 依赖

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
sentence-transformers>=2.2.0
torch>=2.0.0
umap-learn>=0.5.4
hdbscan>=0.8.33
bertopic>=0.16.0
leidenalg>=0.10.0
igraph>=0.11.0
wordcloud>=1.9.0
matplotlib>=3.7.0
seaborn>=0.12.0
pyyaml>=6.0
tqdm>=4.65.0
```

新增依赖说明：
- `bertopic`：方法4，内部依赖 sentence-transformers/UMAP/HDBSCAN（已安装）
- `leidenalg`：方法3，Leiden 社区检测算法
- `igraph`：方法3，图数据结构，leidenalg 的依赖

安装：先装 CPU 版 PyTorch，再装其余依赖。

## 实施步骤

1. 创建项目目录和 `config.yaml`
2. 创建 `src/__init__.py`、`src/data_loader.py`
3. 创建 `src/noise_filter.py`
4. 创建 `src/vectorizer.py`
5. 创建 `src/reducer.py`
6. 创建 `src/methods/__init__.py`、`src/methods/hdbscan_single.py`
7. 创建 `src/methods/hdbscan_twolayer.py`
8. 创建 `src/methods/leiden_community.py`
9. 创建 `src/methods/bertopic_model.py`
10. 创建 `src/analyzer.py`
11. 创建 `src/visualizer.py`
12. 创建 `src/report.py`
13. 创建 `main.py`
14. 创建 `requirements.txt` 和 `README.md`

## 验证方式

1. 安装 Python 3.11+，创建虚拟环境，安装依赖
2. `python main.py --method hdbscan_single --quick` 快速测试单个方法
3. `python main.py --method all` 运行全部四种方法
4. 对比四个子目录下的 `cluster_workorders.csv`：
   - 聚类数量差异
   - 是否存在 size=3~10 的小聚类
   - multi_labels 列是否有工单归属多个类别
   - 工单号是否完整可查
5. 验证各 `plots/` 下图表正常生成

## CPU vs GPU 环境说明

代码完全相同，vectorizer.py 启动时自动通过 `torch.cuda.is_available()` 检测并选择最优配置：

| 配置项 | 无 GPU（自动） | 有 GPU（自动） |
|--------|---------------|---------------|
| 编码模型 | `shibing624/text2vec-base-chinese` (110M, 384维) | `BAAI/bge-large-zh-v1.5` (326M, 1024维) |
| device | `cpu` | `cuda` |
| batch_size | 64 | 256 |
| PyTorch 安装 | `pip install torch --index-url https://download.pytorch.org/whl/cpu` | `pip install torch`（自动匹配 CUDA） |
| 编码耗时（4000条） | ~8-10 分钟 | ~30 秒 |
| 全流程耗时 | ~15-20 分钟 | ~3-5 分钟 |

GPU 环境下用 `bge-large-zh-v1.5` 的优势：
- 1024 维向量比 384 维携带更丰富的语义信息，聚类边界更清晰
- 该模型在 C-MTEB（中文大规模文本嵌入基准）排行榜上排名顶级
- 对细粒度语义差异（如"ETC黑名单解除"vs"ETC绑定卡变更"）区分度更强

vectorizer.py 中会自动检测向量维度，后续 UMAP 和聚类模块无需关心具体维度。

## 前置条件

- 需先安装 Python 3.11+
- 清洗后数据需从 GitHub 仓库下载到本地
