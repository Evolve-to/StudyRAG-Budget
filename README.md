# StudyRAG-Budget · 跨语言问答中有限阅读预算的分配与证据核验

基于 MLQA 跨语言抽取式问答语料（印地语、中文等提问，英文维基段落检索库），实现首段阅读后的预算分配、前五段交叉编码器重排、成对答案仲裁与本地交互网页，并在离线实验中对比固定阅读预算下的分散覆盖与集中复查策略。

## 1. 目录与主要文件

| 文件 / 目录 | 说明 |
|---|---|
| `live_v3.py`、`live_v3.html` | 本地两步交互问答、候选核查与预算模拟 Web 服务（默认 `http://127.0.0.1:8766/`） |
| `evidence_graph.py`、`voi_policy.py`、`models_v3.py` | 答案归一化与证据路径构建、选题与成对仲裁模型、0-1 背包分配、阅读器与交叉编码器封装 |
| `run_v3_experiments.py` | 主实验、检索与精排对照、预算曲线、词元背包及开发集重抽样评估（对应表 1–3、表 5、图 2、第 5.1 与 5.3 节） |
| `paired_controls.py` | 固定精排换选题、固定选题换选段两组配对对照（对应表 4） |
| `budget_paths.py`、`path_analysis.py`、`plot_paths.py` | 开发集五折先导实验、多步阅读深度对照、风险校准、四语平行与标注段对照（对应第 3.6 节、表 6–9、图 3、第 5.2 节） |
| `prepare_v3.py`、`assets.json` | 下载语料与预训练模型权重并校验 SHA-256 |
| `rebuild_features.py`、`parallel_mlqa.py`、`check_live.py` | 从原始语料重新提取逐题特征、生成四语平行特征、执行本地服务自检与 100 题同步计时 |
| `v3_data/`、`measurements/` | 离线复算使用的逐题冻结特征与实测计时记录（详见 [PATHS.md](PATHS.md)） |
| `test_budget.py`、`test_policy.py`、`test_v3.py`、`test_controls.py`、`test_paths.py` | 自动化单元测试 |

仓库内同时保留早期原型阶段的脚本（`prepare.py`、`experiment.py`、`policy.py`、`report.py`、`sensitivity.py`、`robust.py`、`server.py`、`live.py`）。

## 2. 离线复算论文结果

克隆或解压后进入仓库根目录。脚本默认将统计结果写入上一级目录的 `../experiments/`，请确保父目录可写。参考环境为 64 位 CPython 3.9.25（Linux/macOS 将 `.venv/Scripts/python.exe` 替换为 `.venv/bin/python`）。本节直接读取 `v3_data/`，无需联网或 GPU。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-offline.txt
.venv/Scripts/python.exe -m unittest discover -v
.venv/Scripts/python.exe run_v3_experiments.py
.venv/Scripts/python.exe paired_controls.py
.venv/Scripts/python.exe path_analysis.py
```

运行后在 `../experiments/` 下生成以下文件：

| 输出文件 | 内容 |
|---|---|
| `v3_summary.json`、`v3_results.txt` | 各评测集召回率、单步选题与精排结果、纠错漏斗、预算曲线、词元背包分配、开发集抽样与历史 mBERT 对照 |
| `paired_controls.json`、`paired_rows.csv` | 选题与选段配对对照的胜负题对、双侧精确 McNemar 检验、5,000 次配对自助抽样区间及逐题明细 |
| `paths.json` | 开发集先导结果、10%–40% 阅读深度对照、风险校准与 BSS、词元 F1、机会数上限、四语平行与标注段对照 |

如需重新绘制图 3，安装 `matplotlib` 后运行 `.venv/Scripts/python.exe plot_paths.py`，图片输出至 `../experiments/paths.png`。

## 3. 下载模型并运行本地网页

在同一虚拟环境中按设备安装 PyTorch（二选一），再安装推理依赖并下载资产。模型、语料与索引保存在 `../work/`，完整准备约需 15 GB 磁盘空间（参考硬件：RTX 5060 Laptop GPU，CUDA 12.8，BF16；无 GPU 时自动使用 CPU FP32）。

```powershell
# CUDA 12.8
.venv/Scripts/python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# 或仅使用 CPU
.venv/Scripts/python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe prepare_v3.py --bge
.venv/Scripts/python.exe check_live.py
.venv/Scripts/python.exe live_v3.py
```

启动后在浏览器打开 `http://127.0.0.1:8766/`（可通过 `--port 8767` 指定端口）。

- 若仅使用默认 MiniLM 精排器，运行 `prepare_v3.py` 时可省略 `--bge`；若已有本地离线权重目录，可通过 `prepare_v3.py --cache <目录路径> --bge` 导入并校验。
- `prepare_v3.py` 根据 [assets.json](assets.json) 准备四部分资源：[MLQA 官方语料](https://github.com/facebookresearch/MLQA)、[Xenova/multilingual-e5-small](https://huggingface.co/Xenova/multilingual-e5-small) ONNX 检索器、[timpal0l/mdeberta-v3-base-squad2](https://huggingface.co/timpal0l/mdeberta-v3-base-squad2) 阅读器，以及 [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) 与 [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) 交叉编码器。
- `check_live.py` 自动校验本地接口与代表性样例输出；附加 `--benchmark` 参数可在 100 道中文测试题上执行分段同步计时并写入 `../experiments/live_timing.json`（参考记录见 `measurements/live_timing.json`）。

## 4. 从原始文本重新提取特征（可选）

完成第 3 节准备步骤后，可按 `v3_data/` 中的问题编号从 `MLQA.zip` 原文重新运行检索、滑窗阅读与交叉编码评分：

```powershell
.venv/Scripts/python.exe rebuild_features.py --limit 2
.venv/Scripts/python.exe rebuild_features.py
.venv/Scripts/python.exe parallel_mlqa.py
$env:STUDYRAG_FEATURES = (Resolve-Path ../experiments/rebuilt).Path
.venv/Scripts/python.exe run_v3_experiments.py
.venv/Scripts/python.exe paired_controls.py
.venv/Scripts/python.exe path_analysis.py
Remove-Item Env:STUDYRAG_FEATURES
```

`--limit 2` 用于快速连通性检查（输出至 `../experiments/smoke_features/`），全量重跑结果写入 `../experiments/rebuilt/`，亦可通过 `--split dev_v3` 单独重跑指定划分。
