# 阅读深度与多语对照数据说明

本文档说明 `budget_paths.py`、`path_analysis.py`、`parallel_mlqa.py` 的运行逻辑与 `../experiments/paths.json` 的字段结构。

## 1. 脚本职责

- `budget_paths.py`：实现五种多步预算分配策略（`wide` 分散、`deep` 集中、`conflict` 答案分歧触发、`support` 相关性触发、`unresolved` 双低分触发）的容量计算 `capacity(d, mode)`、预算调度 `schedule()` 与向量化回放 `replay()`。直接运行该脚本会在印地语开发集（507 题、217 篇文章）上执行按文章分组的五折交叉验证先导实验（20% 预算共 100 次补读）及文章级精确符号置换检验，输出 `../experiments/pilot.json`。
- `path_analysis.py`：在完整印地语开发集上拟合风险模型与成对仲裁器，在 `test_v3`、`expanded_v3`、`blind_zhen_v3` 及四语平行集 `aligned_{en,de,es,hi}` 上统一评估四档预算（10%–40%）、配对自助置信区间、概率校准、词元 F1、机会数上限与消融实验，输出 `../experiments/paths.json`。
- `parallel_mlqa.py`：从 `MLQA.zip` 筛选与 `test_v3` 共有的英、德、西、印四语平行问题（95 组、共 380 条查询），在同一 1,215 段英文索引上提取特征并写入 `../experiments/rebuilt/aligned_*.json`（冻结版本位于 `v3_data/aligned_*.json`）。
- `plot_paths.py`：读取 `../experiments/paths.json` 绘制图 3（`../experiments/paths.png`）。

## 2. `paths.json` 字段定义

- `pilot`（对应第 3.6 节）：各策略的 8 维整数统计 `[触达题数, 二次补读数, 首补独有机会, 再补新增机会, 纠错数, 误改数, 初答正确数, 最终正确数]`（总补读次数为前两项之和），以及 `article_p`（分散相对集中的双侧精确置换检验 p 值）。
- `tests[split][frac][mode]`（对应表 6、图 3）：二元组 `[计数数组, 配对检验]`。计数数组同 `pilot` 的 8 维顺序；配对检验为 `[分散独对数, 对照独对数, 双侧精确 McNemar p 值]`。其中 `matched` 按单次阅读 `23.14 ms`、每组五段精排 `10.29 ms` 的线性估算时延上限计算集中策略可执行的整数阅读次数。
- `intervals[split]`（对应第 4.8 节）：20% 预算下分散相对集中策略的 EM 差值 95% 置信区间（单位：百分点，随机种子 42，5,000 次题级有放回重抽样并重排分配预算）。
- `oracle_gap[split]`（对应第 4.8 节）：`[分散策略实得净增题数, 集中策略全部纠错机会上限, 两者差值]`。
- `f1[split]`（对应第 4.8 节）：20% 预算下的词元 F1（%），含初答基准 `base` 及各策略的 `[最终 F1, 相对初答增幅]`。
- `calibration[split]` 与 `bss[split]`（对应表 7、第 4.9 节）：`calibration` 依次为 `[预测风险均值, 实际错误率, 布里尔分数, 10 等宽分箱 ECE, 半覆盖错误率, AURC]`；`bss` 为相对于各划分自身常数错误率方差的布里尔技巧分 `1 - Brier / [p(1 - p)]`。
- `aligned[lang]`、`shared`、`agreement`（对应表 8、第 4.10 节）：`aligned[lang]` 前两项为 `[首位命中数, 前五命中数]`，后接 8 维回放计数与相对英语的配对比较 `[英语独对, 该语种独对, p 值]`；`shared["1"]` 与 `shared["5"]` 为四语共同命中题数及各语种最终正确数；`agreement` 为 0 至 4 种语言同时答对的题目频数。
- `gold[lang]`（对应表 9、第 4.11 节）：依次为 `[共同首位子集初答正确数, 标注段直接阅读正确数, 恢复数, 标注段转错数, p 值, 英语独对数, 该语种独对数, p 值]`。
- `robust` 与 `shift`（对应第 4.8、5.2 节）：`robust` 记录双因子价值排序（`value`）与去除类型冲突规则（`no_rule`）条件下分散与集中的最终正确题数；`shift` 记录 `test_v3` 相对 `expanded_v3` 在首位命中、前五命中与首段正确上的配对变化 `[主测独有, 扩展库独有, p 值]`。
