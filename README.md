# StudyRAG Budget · 跨语言问答中追加证据的纠错效应

对印地语问题检索英文段落，用多语言 BERT 抽取候选答案。系统将阅读前的选题、阅读后的候选比较和最终计分分开，跟踪在有限预算下，追加段落如何影响答题结果。

## 一、复算正式论文（无需模型或网络）

推荐在单独的上级文件夹内克隆本仓库。脚本在仓库同级目录创建 work 和 experiments，不要在已有同名数据的目录运行。测试环境为 Windows x64、Python 3.9.13。以下命令均在仓库根目录执行。仅复算统计使用前四个数值计算和分词依赖及 scikit-learn。也可用下方完整安装。

```sh
python -m pip install -r requirements.txt
python experiment.py
python sensitivity.py
python -m unittest -v
```

- dev_pairs.json 为开发集 507 题，dev_groups.json 为文章组号。test_pairs.json 与 expanded_pairs.json 分别是 1,215 题在单段库、同文干扰库中的匿名观测。题序与 holdout.json 相同。数据不含参考文本、私人记录或模型权重。
- features 的两行分别为两段的检索分、最佳跨度分、胜出窗口内相邻名次跨度分差、数量类型冲突。same 表示归一化后两答案一致。cost 为第二段全部输入窗口的非填充词元总数。rank 是标注段落排名，em_f1 为首段、第二段和标注段落的阅读结果得分。测试标签仅用于评测。
- 输出 test_summary.json、expanded_summary.json。metrics 每行依次是追加题数、追加输入词元、命中数、可纠错数、改对数、改错数、正确总数、EM 百分数、F1 百分数。curve 在每行之前加预算百分比。diagnostics.intervals 两行是 95% 区间下界与上界，单位为百分点，各列依次是相对首答的 EM、F1，相对分差选题加跨度选答的 EM，新增命中率，相对分差选题加跨度选答的 F1，相对随机期望的覆盖率增量。
- policy.py 用开发集按列标准化。目标事件为第二段命中，另拟合初答风险和候选正确性。重采样中只重新排序和分配，保持拟合参数不变。sensitivity.py 另外以文章为单位重抽开发子集检查拟合波动。测试精确背包时用小规模穷举逐例核对。

## 二、启动实时系统

先执行上面的统计计算，再运行以下命令。需要下载公开 MLQA、E5 和 mBERT，建议有至少 3 GB 可用空间。

```sh
python prepare.py
python live.py
```

访问 http://127.0.0.1:8766/ 。第一次操作只推理首段，点击追加第二段才再次运行阅读器。上半部是实时查询，改变问题会重新计算答案；底部回放全部样本的预算曲线。候选得分不等于事实正确的保证。系统仅监听本机，不向外部发送用户的查询。用 Ctrl+C 停止服务。

## 三、从原始文件重新提取候选

按顺序执行。该过程重建本地观测文件，建议在独立副本中运行。CPU 推理可能需要数分钟。两个模型均固定 Hugging Face 版本，权重用 SHA-256 检查。

```sh
python prepare.py
python contexts.py
python reader.py
python evidence.py
python expanded_reader.py
python check_reader.py
python experiment.py
python sensitivity.py
```

已有原始 JSON 时，给 prepare.py 传入 test-context-en-question-hi.json 的完整路径，给 contexts.py 和 expanded_reader.py 各传入包含该测试文件与 dev-context-en-question-hi.json 的目录。不传参数则从 prepare.py 下载的 MLQA.zip 中读取。主库以 holdout.json 的题号恢复。expanded_reader.py 复用内容完全相同的问句与段落组合，新增 710 组阅读。check_reader.py 使用实际阅读器分词器重新核对成本。跨度解码的分差在最佳窗口内部计算，允许跨度相互重叠。

- [MLQA 原论文](https://aclanthology.org/2020.acl-main.653/)与[英文评分口径](https://github.com/facebookresearch/MLQA/blob/master/mlqa_evaluation_v1.py)
- [多语言 BERT 阅读器](https://huggingface.co/mrm8488/bert-multi-cased-finetuned-xquadv1/tree/610161fac355eac3e06ac622d376e178a948a5d0)和[问答解码参数](https://github.com/huggingface/transformers/blob/v4.46.3/examples/pytorch/question-answering/run_qa.py)

---

# 附录　早期 StudyRAG V2 日志与检索实验

下列操作对应早期分析与论文引言中的历史案例，独立于上述正式实验。

跨语言检索与复问纠错实验。对印地语问题检索英文证据，比较追加阅读段落的分配策略；在已有问答记录上分开统计复问候选和筛选后答案。

## 复算论文数据

在本目录执行。已验证 Python 3.9.13、Windows x64 及下列依赖。工作文件写入仓库同级的 work、experiments 目录，建议单独放在项目文件夹中。

```sh
python -m pip install -r requirements.txt
python report.py
python robust.py
python -m unittest -v
```

无需网络即可从逐题观测复算表格。observations.json 为 400 道题匿名配对得分（非原文或回答文本），C0 为重排初答，O 为仅标注段落，Bx 为直接检索，G 为通用复问，F 为定向复问，policy_all 为全量复问。raw 表示替换为未筛选的复问输出，缺省为筛选后、拒答前。cost 为整条路径每题输入与输出词元总数。conf 是初答评分，gap 是前两段得分之差，risk 是历史规则的实际触发标记。报告中区间单位为百分点。

holdout.json 记录 1,215 个 MLQA 问题编号、目标段落排名、首段分数和分差。expanded.json 加入同文段落，batch8.json 保留批量编码的敏感性对照。report.py 曲线各列依次为预算百分比、额外段落数、随机期望覆盖率、低分覆盖率、分差覆盖率、分差新增命中数、分差相对随机增量。robust.py 在每次文章重采样中重新分配名额。所有输入文件均为已保存观测，运行前不需要修改。

## 生成向量并启动本地系统

```sh
python prepare.py
python server.py
```

首次准备需访问 Hugging Face 及 MLQA 官方下载站。已有原始数据可用 python prepare.py 路径/test-context-en-question-hi.json 。模型和原始文件均验证 SHA-256。浏览器访问 http://127.0.0.1:8765/ 。检索框使用本机实时编码，预算面板和复问面板按已保存实验记录计算。服务仅监听本机，Ctrl+C 停止。系统不调用在线生成接口。

prepare.py 根据已发布题号重建语料并重新计算排名，保存 experiments/replication.json。硬件及运行库差异可能影响近分候选。运行 python distractors.py 路径/test-context-en-question-hi.json 复测同文干扰。可将输出与 expanded.json 比较。

## 从原始实验档案重建（可选）

历史 StudyRAG V2 生成记录及训练材料不随本仓库发布。公开复现从匿名配对观测开始，不需要这些档案。具有本地档案时令环境变量 STUDYRAG 指向归档根目录。先运行 prepare.py 准备编码器，再运行 fresh.py 重新抽样、编码并生成 rank.npz，最后运行 audit.py。该步骤会更新两份主观测文件，宜在独立副本操作。依赖如下：

- mlqa_split.json、test-context-en-question-hi.json、corpus_mlqa_en{,_dev,_v1}.jsonl
- inputs_mlqa_test.jsonl、refs_mlqa_test.jsonl、predictions_E1_mlqa.jsonl、predictions_E5_policy.jsonl

norm.py 沿用 StudyRAG V2 的英文归一化逻辑。固定一篇一题，按题号破同分。批量实验使用按长度分组的八条一批，正式复现为一条一批。按段落数比较预算，不能将检索覆盖率解释为答案准确率。

## 数据与模型

- [MLQA](https://github.com/facebookresearch/MLQA)，Lewis、Oğuz、Rinott、Riedel、Schwenk，2020。原文来自各语种 Wikipedia 贡献者。原数据及其改编数据遵循 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。本项目筛选题号并新增检索排名及评测统计，未分发文章正文。
- [Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small)，[量化 ONNX 文件](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78)，代码固定版本和哈希。

