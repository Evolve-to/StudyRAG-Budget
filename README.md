# StudyRAG · 跨语言问答中有限阅读预算的分配与证据核验

给定中文或印地语问题，先从英文候选中读第一段，再决定哪些问题值得多读一段。网页允许查看初答、前五段的次序和最终答案所在的原文。离线实验比较相同预算下扩大覆盖和同题复查的收益。交互端保留 VoI-CEV 单次补读流程，多步对照和平行语种只在离线评测中运行。

## 1. 复算论文结果

在空目录中克隆或解压仓库，进入包含本文件的目录。以下命令面向 Windows PowerShell，参考解释器为 64 位 CPython 3.9.25。Linux 用户将 `.venv/Scripts/python.exe` 换为 `.venv/bin/python`。安装依赖后本节不需要联网、GPU 或原文。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-offline.txt
.venv/Scripts/python.exe -m unittest discover -v
.venv/Scripts/python.exe run_v3_experiments.py
.venv/Scripts/python.exe paired_controls.py
.venv/Scripts/python.exe path_analysis.py
```

### 阅读深度与平行语料

[实验定义](PATHS.md) 给出字段顺序、数据来源、表号及预算口径。单独运行 `budget_paths.py` 可复算按文章分组的先导。完整的 `path_analysis.py` 包含先导、四档预算、风险校准、四语对照、指定标注段落与消融，输出 `../experiments/paths.json`。在发布的冻结特征上，按风险排序给不同问题各补读一段，主测、扩展库、中文集依次净纠正 41、38、58 题，固定连读两段依次净纠正 24、18、27 题。

仓库上一级目录需可写。默认输出到同级的 `experiments/`，原始权重、语料和向量放在同级的 `work/`。不同项目应使用独立父目录，防止混用索引。离线脚本使用发布的 `v3_data/` 逐题记录重新拟合校准器、分配名额和计算指标。输入包括原始问题编号、候选统计量和评价标签，不含段落正文。测试检查参考答案标签不会影响已经训练好的门控、选段和换答决策。

| 文件 | 对应内容 |
|---|---|
| v3_summary.json、v3_results.txt | 主结果、可纠错机会、预算曲线、背包分配、开发集抽样、早期 mBERT 对照 |
| paired_controls.json | 补充实验的胜负对、精确双侧 McNemar 检验、5,000 次题级配对重抽样区间及门限 |
| paired_rows.csv | 按问题输出初答、校准次段、风险选题、同题次段、五段精排的正确标记和可纠错标记 |

以 20% 的题数为预算时，双因子价值选题配合 MiniLM 在印地语主测、同题扩展库和中文集的 EM 分别为 39.92%、37.04%、28.63%。主测与扩展库共享 1,215 题，不能合并为独立样本。历史 mBERT 对照由已有配对缓存复算。不同版本的数值库可能影响门限附近的排序和少数预算统计，复算请使用所列版本。

### 两组配对对照

| 条件 | 固定精排和换答，价值选题独对 / 风险选题独对 | 同一批入选问题，次段 / 精排可纠错数 | 同题精排独对 / 次段独对 |
|---|---:|---:|---:|
| 印地语主测 | 12 / 8 | 30 / 46 | 19 / 3 |
| 同文扩展库 | 12 / 13 | 28 / 39 | 12 / 2 |
| 中文迁移 | 19 / 18 | 37 / 61 | 29 / 5 |

第一组只换问题排序。第二组按五段价值选题统一入选问题，改变补读段落，先统计换答前的机会，再用各自在开发集标定的换答器测最终结果。次段门限 0.45，五段门限 0.55。第一组没有发现价值排序相对风险排序的显著优势。每次重抽样都重新排序分配名额。补充检验未校正多重比较。

原运行记录见 [配对结果](measurements/paired_controls.json) 与 [100 题同步计时](measurements/live_timing.json)。后者的两列按题记录首读和追加阶段耗时，单位为毫秒，包含局部句核验。

## 2. 重建索引并运行网页

以下步骤在同一目录继续执行。建议为模型、依赖和缓存预留至少 15 GB 空间。参考机器使用 RTX 5060 Laptop GPU、PyTorch 2.8.0+cu128、BF16。无 CUDA 时使用 CPU 和 FP32。请选择适合设备的 PyTorch 发行包，两条安装命令只选一条。

```powershell
# CUDA 12.8
.venv/Scripts/python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# CPU
.venv/Scripts/python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe prepare_v3.py --bge
.venv/Scripts/python.exe check_live.py --benchmark
.venv/Scripts/python.exe live_v3.py
```

访问 [本地网页](http://127.0.0.1:8766/)。可用 `--port 8767` 更换端口。准备脚本按 [assets.json](assets.json) 指定的来源和版本下载并检查 SHA-256。只用 MiniLM 可以省略 `--bge`，首次切换 BGE 前建议重新加该参数准备权重。若下载站点不可达，可按清单相对路径准备缓存，再运行 `prepare_v3.py --cache D:/StudyRAG-cache --bge`。脚本拒绝覆盖校验不符的资产。旧版 prepare.py 只面向早期印地语实验。

- `MLQA.zip` 为 [MLQA 官方压缩包](https://github.com/facebookresearch/MLQA)，原始文本遵循数据发布方条款。用四份 v3_data 文件的 uid 及顺序还原已选样本，无需任何前期实验目录。开发集按段落去重为 423 段；印地语主测 1,215 段；扩展库加入同文其他 1,022 段；中文 1,579 段。
- `model.onnx` 与 `tokenizer.json` 来自 [Xenova 量化 E5](https://huggingface.co/Xenova/multilingual-e5-small)。构建结果为 pool.json、docs.npy、blind_zhen_pool.json、blind_zhen_docs.npy。问句加 query 前缀，段落加 passage 前缀，向量归一化后用内积排序。
- `models_v3/` 下依次使用 [mDeBERTa](https://huggingface.co/timpal0l/mdeberta-v3-base-squad2)、[MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) 和 [BGE](https://huggingface.co/BAAI/bge-reranker-v2-m3) 的固定版本。开发集校准器每次启动时从开发缓存重新拟合。
- `check_live.py` 在本机临时端口测试首页、统计、提问和补读，期望布朗案例得到 1978，Windows NT 保留 Microsoft，印地语 SPICE 得到 CMMI。可选的 benchmark 以种子 42 从中文集无放回抽 110 题，前 10 题预热，后 100 题都执行首读和补读，CUDA 分段同步计时，输出 live_timing.json。计时包含服务内部处理，排除 HTTP 和浏览器。
- 网页问答以价值除以四个候选平均词元数的取整值给出建议，实际比较使用完整门限，用户自行触发补读。MiniLM 默认启用局部句核验，门限 0.47。预算看板来自离线汇总，主实验不启用局部句核验。32.98 ms 是 20% 补读时由组件均值折算的估计，不能作为单次交互实测值。代理词元上限不保证实际补读词元或精排总开销。

## 3. 从原文重新推理

先完成上节含 BGE 的准备步骤。快速检查每个划分的前两题，再按需运行完整神经推理。耗时与显存取决于硬件。复建程序只读取发布缓存中的问题编号；按原文检索、抽取、重排、计算两种核验分和答案指标。标准答案仅用于标注和评估。旧 mBERT 对照仍使用单独的历史配对缓存。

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

限量检查写入 smoke_features，不能用作完整评测。全量结果写入 rebuilt，原 v3_data 保持不变。可用 `--split dev_v3` 等单独复建各划分。按题推理的窗口批次、设备和精度可能改变末位分数和排序。核对论文表格应使用第一节的冻结输出。重新评测会覆盖同名统计文件，比较前请另存结果。恢复默认后重新运行第一节的三条评测命令即可恢复看板。

早期实验保留在 experiment.py、sensitivity.py、report.py、robust.py。当前论文对应 run_v3_experiments.py、paired_controls.py、budget_paths.py 与 path_analysis.py。
