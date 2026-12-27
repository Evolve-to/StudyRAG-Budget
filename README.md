# StudyRAG Budget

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
