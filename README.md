# 从条件概率到前沿模型

**Frontier AI Lab**　中文自学课程 · 数学推导 · CPU 实验 · 论文复现与模型跟踪

从四条观测开始，亲手更新两个分数，训练一个 13,578 参数的 Transformer，再用同一模型做微调、偏好学习和内部干预。最后回到 OpenAI 与 Anthropic 的真实系统卡，判断一次新发布到底改了什么，哪些问题还无法回答。

**[现在开始 · 35 分钟](lessons/00-start.md)**　·　[直接看最新案例](lessons/12-frontier.md)　·　[90 组中英术语](research/glossary.md)　·　[下载课程和代码](https://github.com/Sebastian-Bian/frontier-ai-lab/archive/refs/heads/main.zip)

## 第一个问题

每次出现分隔符，后面只可能是 a 或 b。四条记录里三次 a，一次 b。模型最初各给一半概率。让模型只学一步，为什么它给 a 的概率会变成 62.25%？为什么同一步让另一批数据上的预测变差了？

```bash
git clone https://github.com/Sebastian-Bian/frontier-ai-lab.git
cd frontier-ai-lab
python3 labs/first_step.py
```

已有副本直接进入仓库跑最后一行。第一步只需 Python。想先读书或动手调节学习率，下载解压后用浏览器双击打开 [study.html](study.html)。它包含全书、可搜索目录、交互演示和进度标记，无需服务器。GitHub 的 HTML 文件页展示源码，可以直接用下方 Markdown 目录在线学习。

## 路线图

适合学过微积分、高等代数、概率统计，做过一点 Python 数据分析或数值实验的读者。**不预设能独立写深度学习代码。** 先用条件期望、有限差分、样本外检验建立联系，随后补齐张量、自动微分和训练循环。以语言模型为主线，视觉、音频、生成、智能体和可解释性沿实际问题展开。

| 建议周次 | 讲义 | 把这一关讲明白 |
| --- | --- | --- |
| 1 | [00　起点自测和第一次更新](lessons/00-start.md) · [01　AI 的发展脉络](lessons/01-history.md) | 搜索、预测、生成和决策需要哪些不同信息？ |
| 2–3 | [02　条件概率、分词、交叉熵](lessons/02-probability.md) | 用纸笔和中心差分分别求出同一个梯度。 |
| 4–5 | [03　神经网络、自动微分与优化](lessons/03-learning.md) | 什么时候一列手工特征足以胜过多层网络？ |
| 6–7 | [04　手算并实现 Transformer](lessons/04-transformer.md) | 每个头在读什么？怎样测试它没有看见未来？ |
| 8–9 | [05　从头预训练与泛化](lessons/05-pretrain.md) | 为什么四字母能复制，改成三个就失败？ |
| 10–11 | [06　扩展规律和训练系统](lessons/06-systems.md) · [拆解 DeepSeek‑V3 与 gpt-oss](research/architecture.md) | 复算总量、激活量、训练算力和推理缓存。 |
| 12–13 | [微调实战　LoRA 与遗忘](research/finetune.md) · [07　SFT、RLHF、Constitutional AI、DPO](lessons/07-alignment.md) | 偏好损失变小为何仍答不对？ |
| 14–15 | [08　推理强化学习、蒸馏与验证](lessons/08-reasoning.md) | 为什么给更多尝试有时反而更差？ |
| 16 | [09　RAG、工具与智能体](lessons/09-agents.md) | 怎样阻止未来的修订进入历史问答？ |
| 17 | [10　图文学习、生成与多模态](lessons/10-multimodal.md) | 模型学到了目标还是背景？ |
| 18–19 | [11　可信评估和机制干预](lessons/11-evaluation.md) | 给差值加区间，再对注意力头做一次干预。 |
| 20 | [12　读懂 OpenAI 与 Anthropic 的更新](lessons/12-frontier.md) | 从系统卡提取分母、成本、回退与仍未披露的设计。 |
| 21–24 | [独立研究项目](research/projects.md) | 交付别人能重跑、也能质疑的两页研究报告。 |

**节奏是建议。** 常规每周约 5 小时，用 2 小时学原理、2 小时做实验、1 小时读原文并闭卷复述。忙时每周两次各 45 分钟，先做一道题和一个对照，周次顺延。每学四周，用最后一节重做之前失败的题。不要按网页阅读进度判断掌握程度。

- **能证明 P**　适合交叉熵梯度、方差缩放、KL 约束与 DPO 的关键变形。关掉讲义能从假设写到结论。
- **能讲思路 S**　适合反向传播、注意力、分块归一化与采样算法。画出信息如何流动，解释成本和失败条件。
- **能正确调用 U**　适合分布式并行、设备核算和厂商评估。说清单位、口径、依据和适用范围。遇到研究需要再加深。

每一关留下一个带数字的发现、一个反例和一句英文复述。若暂时只想跟进新发布，先读 12，沿里面的链接回补 06–11，再从 00 顺序做实验。

## 实验入口

已在 macOS、Python 3.12、PyTorch 2.3.0 的 CPU 环境运行。下列教学实验使用合成数据，不下载大模型，不要求 GPU、付费服务或 API 密钥。首次安装依赖需要网络，若已有兼容环境直接跑测试。[详细环境说明](lessons/00-start.md)

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

| 在根目录运行 | 先预测什么 |
| --- | --- |
| `python3 labs/first_step.py --lr 10` | 步长过大时第一步的方向与损失 |
| `python3 labs/learning.py --size 32` | 加交互项、MLP 哪个更容易过拟合 |
| `python3 labs/tiny_lm.py --inspect` | 去掉位置表示会怎样 |
| `python3 labs/budget.py` | 哪部分存储随上下文一起增长 |
| `python3 -m labs.finetune --task shift --replay` | 旧例回放会保住多少复制能力 |
| `python3 labs/preference.py` 和 `python3 labs/preference.py --tiny` | 偏好、覆盖率和最后选中正确答案的概率能否背离 |
| `python3 labs/retrieval.py --k 1` | 先截断再过滤会漏掉哪些答案 |
| `python3 labs/multimodal.py` | 换掉背景，原来的匹配规则还成立吗 |
| `python3 -m labs.intervene` | 权重较大的头，移除后一定更伤准确率吗 |

## 如何长期积累

- [论文工作台](research/reading.md) 把主论文、阅读位置、代码和对照实验放在一起。先做一张[论文笔记](research/templates/paper.md)，再留一份[实验记录](research/templates/experiment.md)。
- [追踪新发布](research/watch.md)　手动运行 `python3 tools/updates.py` 查看官方新增网址。它需要联网，只在本机 `notes/` 记录索引和清单。首次建立基线，此后按需重新运行。用[更新模板](research/templates/update.md)区分原文披露、复现、假设和未知。
- [构建和维护离线版](tools/README.md)　修改讲义后可从源码重新构建。阅读不需要安装构建依赖。

**资料范围**　前沿案例查阅至 2026-12-26。公开权重和技术报告可以用来复算许多实现细节，商业模型只按各自公开资料讨论。本地结果用于研究机制，不代表线上系统的独立测评。课程由 Codex 辅助编写和测试，所有示例均为教学用途。
