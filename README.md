# StudyRAG · VoI-CEV（跨语言问答中价值引导的证据升级检索与交叉核验）

面向预算受限跨语言检索式问答（`hi→en` 与零调参 `zh→en`）的两阶段证据升级与交叉核验框架：

- **阶段一（零精排开销·事前门控）**：冻结 `multilingual-e5-small` 双塔召回 Top-5，冻结 `mDeBERTa-v3-base-squad2` 仅阅读首段并构建字符偏移规范化答案证据图（无答案校正分 `Δ_ans`、去重分差 `m_dist`、候选熵 `H`、段内佐证频次与双语类型冲突标记），计算事前期望信息价值 `VoI = P(y1=0 | x1)·P(2≤R≤5 | x1)`，并结合代理词元 0-1 背包动态规划或在线边际密度门限 `ρ*` 决定是否触发升级。
- **阶段二（预算触发·Top-5 精排与非对称仲裁）**：仅对触发样本调用多语言交叉编码器（`mmarco-mMiniLMv2-L12-H384-v1` 或 `BAAI/bge-reranker-v2-m3`）对 Top-5 候选精排，跨越无关第 2 段直接单段补读最优候选 `d*`，可选用局部证据句核验，默认采用开发集 5 折文章分组交叉验证标定的去偏非对称仲裁器完成最终换答。

校准使用印地语开发集的 507 题。印地语主测与同文扩展库共用 1,215 个问题，段落数分别为 1,215 和 2,237。主测用于前期误差分析。中文迁移集含 1,579 个不同问题，沿用印地语开发集的模型与门限。

---

## 一、离线复算全部 V3 实验与防泄漏测试（无需 GPU 或联网）

推荐在独立上级目录克隆本仓库。脚本在仓库同级目录写入 `experiments/v3_summary.json` 与 `experiments/v3_results.txt`。所有离线评测输入均为匿名统计缓存（`v3_data/`），不含任何维基百科原文或私有权重。

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python run_v3_experiments.py
```

### 核心模块说明

| 文件 | 作用 |
|---|---|
| `evidence_graph.py` | 官方 MLQA v1 英文归一化（含空串防护）、中印双语与英文复数数词冲突规则、规范化答案节点聚合与 RECONSIDER 局部句提取 |
| `voi_policy.py` | 阶段一零后验泄漏 VoI 门控、5 折文章分组交叉验证非对称仲裁器、按位压缩精确 0-1 背包 DP 与在线门限 `ρ*` |
| `models_v3.py` | 冻结 `mDeBERTa-v3-base-squad2`（CUDA BF16 32-滑窗微批调度与官方 `min_null_score`）与 `mMiniLM` / `BGE-M3` 交叉编码器封装 |
| `run_v3_experiments.py` | 一键离线复现旧版 `mBERT` CEV 控制变量消融、三套评测集主对比、等估算时延对照、0-1 背包、RECONSIDER 局句消融与 30 次开发集重抽样稳定性 |
| `test_v3.py` | 6 项 V3 单元测试与防泄漏断言（包含篡改 2–5 段全部阅读与 CE 得分时阶段一 VoI 比特级不变断言） |
| `live_v3.py` / `live_v3.html` | 严格两步契约的本地 GPU/CPU 实时交互式 Web 演示系统（支持中→英与印→英提问） |

### 复现关键结果摘要

- **固定旧版 `mBERT` 控制变量消融**：仅替换仲裁器，TEST 100% 由 `+12/-16`（净降 4 题）翻转为 `+15/-0`（`mMiniLM`，`p = 0.0001`）与 `+21/-2`（`BGE-M3`，`p = 0.0001`）。
- **`hi→en` 主测试集（1,215 题）**：20% 升级预算（由 RTX 5060 组件均值折算，每题约 `32.98 ms`）下，`VoI-CEV Top-5 (mMiniLM)` 将 EM 由 `36.21%` 提至 `39.92%`（`+45/-0`），显著优于 `V2-Cal Top-2`（`38.27%`，`p = 0.0005`）及等估算时延 `V2-Cal Top-2 (28.9%)`（`38.68%`，`p = 0.0135`）；`BGE-M3` 达 `40.66%`（`+54/-0`）。
- **`zh→en` 跨语迁移集（1,579 篇独立文章）**：参数完全冻结自印地语开发集，`VoI-CEV Top-5 (mMiniLM 20%)` 将 EM 由 `24.89%` 提至 `28.63%`（`+60/-1`），显著优于等估算时延 `V2-Cal Top-2 (28.9%)`（`27.36%`，`p = 0.0045`）；`BGE-M3` 达 `29.20%`（`+69/-1`），20% 代理词元精确 0-1 背包进一步达到 `31.54%`（`+105` 净增，且实际阅读词元低于固定 20%）。
- 代理词元上限仅约束候选长度的估计值。以 MiniLM 中文集为例，背包法预计使用 95,014 个词元，实际补读使用 126,315 个词元，另有 482 次五段精排。按单位成本价值贪心与背包法的 EM 均为 30.34%。

---

## 二、启动本地实时交互 Web 系统（GPU / CPU）

先运行上述 `python run_v3_experiments.py` 生成离线看板数据，在具备本地模型权重（或可访问 Hugging Face 自动拉取）与检索语料索引时启动实时服务：

```sh
python live_v3.py
```

浏览器访问 `http://127.0.0.1:8766/`：
1. 点击 **“① 首段阅读 + VoI 门控”** 调用 `/start`，仅运行双塔检索与首段无答案校准阅读，输出实时 `VoI`、代理词元代价与单位密度门限建议（零精排开销）。
2. 点击 **“② 触发 Top-5 交叉核验与补读”** 调用 `/expand`，对 Top-5 候选执行交叉精排、单段补读最优证据并输出 `RECONSIDER` 局部句分与最终仲裁答案。
3. 页面底部内置三套评测集的配对指标与预算—精度帕累托曲线看板。服务仅监听本机环回地址，`Ctrl+C` 退出。

---

## 三、数据与开源模型引用

- [MLQA v1](https://aclanthology.org/2020.acl-main.653/)（Lewis et al., ACL 2020）及[官方英文评价脚本](https://github.com/facebookresearch/MLQA/blob/master/mlqa_evaluation_v1.py)，原数据遵循 CC BY-SA 3.0；本仓库仅包含匿名评测统计缓存，不分发维基百科正文。
- 冻结检索模型：[intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)（ONNX 量化版本）。
- 冻结阅读模型：[timpal0l/mdeberta-v3-base-squad2](https://huggingface.co/timpal0l/mdeberta-v3-base-squad2)（基于 He et al., ICLR 2023）。
- 冻结交叉编码器：[cross-encoder/mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) 与 [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)（Chen et al., Findings of ACL 2024）。

---

## 四、历史 V2 / V1 基线复算（回归保留）

仓库完整保留了前期 V2（`experiment.py`、`sensitivity.py`、`policy.py`、`live.py`、`test_policy.py`）与 V1（`report.py`、`robust.py`、`server.py`、`test_budget.py`）代码与匿名数据，以便对比验证由 V2 到 V3 的演进增益：

```sh
python experiment.py
python sensitivity.py
python report.py
python robust.py
```
