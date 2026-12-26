# 读论文的目标是把一句结论变成自己的实验

[路线图](../README.md) · [笔记空表](templates/paper.md) · [研究项目](projects.md) · [追踪更新](watch.md)

遇到缩写先查 [90 组术语](glossary.md)。每周最多把一篇当主论文，其他只解答一个具体问题。论文里分量最重的内容可能是一项失败的消融，也可能是一条脚注里的评估约束。

## 一篇论文的三轮阅读

1. **15 分钟，判断值不值得精读。** 先看摘要、总图、主表、局限和结论。合上论文用中文写“在什么预算内，作者改变什么，比谁好，在哪些任务还不知道”。若写不出比较对象，回到实验设置。
2. **45 分钟，追一条证据。** 从主表的一格倒着查指标定义、题数、数据版本、预算、参数、先验和目标函数。只复推一条公式，标清维度。带着推导读实现，找到输入、损失和一处最可能的错误，把它变成单测。
3. **90 分钟起，做一次缩小的复现。** 先定主指标和失败条件，跑基线，改一项，再做反例。原论文的规模、数据或训练目标被换掉时，明确写成“机制检验”。完成后用英语录 90 秒讲解，隔日与七日后各从空白页重建一次。

在仓库根目录给自己的记录留位置。`notes/` 已在忽略列表，适合放私人笔记，不会随普通提交自动进入仓库。每次改文件名，避免覆盖。

```bash
mkdir -p notes
cp -n research/templates/paper.md notes/attention-v1.md
cp -n research/templates/experiment.md notes/copy-v1.md
cp -n research/templates/update.md notes/release-v1.md
```

**积累时用同一条索引**　一个问题占一行，列出最早的解释 → 后续改进 → 自己的代码 → 负例 → 尚未排除的解释。每四周把两篇谈同一瓶颈的论文放在一起，删去重复摘要，保留矛盾的假设、量级和指标。

## 示范笔记　Transformer 真的解决了长依赖吗？

**文献与问题**　[Vaswani 等，2017，Attention Is All You Need](https://arxiv.org/abs/1706.03762)，图 1、图 2、式 (1)、表 1、表 3。旧架构让很远的两个位置经过许多串行步骤。论文把序列内部的通信交给自注意力，同时用位置编码补充顺序信息。

**我会复算的量**　图 2 中 $Q,K,V$ 都取 128 行、64 列。一个头的 $QK^\top$ 是 128×128，乘 V 回到 128×64。若长度翻两倍而每头维度不变，得分矩阵元素数四倍，单个位置通向另一个可见位置的最短路径仍可只有一层。这里的并行性针对已给定输入的训练或前向，逐 token 生成仍有时间依赖。

**对照证据**　表 3 中正弦和可学习位置表示的比较在两边都保留了顺序信息。它没有检验“完全删除位置是否无害”。原工作做编码器与解码器翻译。我们用单层、仅解码器的合成复制任务，换了目标和评测单位。

**我的机制检验**　[05](../lessons/05-pretrain.md) 的 `python3 labs/tiny_lm.py --inspect` 固定切分、训练步数与种子 42。有位置表示时验证整串 97.9%，去掉后 0.3%，前者改成三字母时 0%。新假设是模型利用固定位置关系，未获得对任意长度都适用的复制方法。**还不能说**失败只因为没学相对位置。分隔符本身也换了位置，可尝试混合长度训练和位置偏移两项独立干预。

**跨文献连接**　[FlashAttention](https://arxiv.org/abs/2205.14135) 把同一注意力的执行方式改成分块，目标是减少显存读写。它没有替模型提供新位置规则。若实验只提高吞吐，不能用来支持长度泛化假设。

**英文口述**　*Self-attention shortens communication paths. In a fixed-length copy task, the model still failed when the separator moved. I would vary position and length separately before claiming it learned a general copying algorithm.*

## 主论文顺序

每行左边只精读一篇，右边是遇到对应问题时才打开的对照。圆括号里的位置用于直接跳读。论文版本变动时按章节名或公式内容定位。

| 配合课次 | 主读与先看位置 | 需要交出的东西 | 按需对照 |
| --- | --- | --- | --- |
| 01–03 | [ResNet](https://arxiv.org/abs/1512.03385) 的残差块图与深度退化实验 | 展开两层跳连的梯度路径，解释深度退化和过拟合的差别 | [反向传播](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf)、[Adam 算法 1](https://arxiv.org/abs/1412.6980) |
| 04 | [Transformer](https://arxiv.org/abs/1706.03762) 式 (1)、图 2 | 复算遮罩前后的一行，写一个防泄漏测试 | [早期翻译对齐](https://arxiv.org/abs/1409.0473)、[Mamba](https://arxiv.org/abs/2312.00752) |
| 05 | [GPT‑3](https://arxiv.org/abs/2005.14165) 的图 1 和任务设定 | 同一题写零示例、少示例、微调三个协议，注明哪里更新权重 | [BERT](https://arxiv.org/abs/1810.04805)、[BPE](https://arxiv.org/abs/1508.07909) |
| 06a | [Chinchilla](https://arxiv.org/abs/2203.15556) 三种拟合方法与算力约束 | 参数增倍时反推可用 token 数，列出 6ND 忽略的成本 | [Kaplan 等](https://arxiv.org/abs/2001.08361) |
| 06b | [FlashAttention](https://arxiv.org/abs/2205.14135) 算法 1 | 分两块更新归一化常数，跟一次性计算比较 | [GQA](https://arxiv.org/abs/2305.13245) |
| 06c | [DeepSeek‑V3](https://arxiv.org/abs/2412.19437) 架构、成本表 | [复算总量和激活量](architecture.md)，标出哪些项不参与每个 token | [gpt-oss](https://arxiv.org/abs/2508.10925)、[Llama 3](https://arxiv.org/abs/2407.21783) |
| 微调 | [LoRA](https://arxiv.org/abs/2106.09685) 图 1 与秩、插入位置实验 | 固定可训练参数量，只换插入位置 | [QLoRA](https://arxiv.org/abs/2305.14314) |
| 07a | [InstructGPT](https://arxiv.org/abs/2203.02155) 图 2 | 对同一输入分别写示范、比较对与奖励 | [Constitutional AI](https://arxiv.org/abs/2212.08073) |
| 07b | [DPO](https://arxiv.org/abs/2305.18290) 式 (4)–(7) | 重推归一化项如何消失，解释失败实验 | [奖励过度优化](https://arxiv.org/abs/2210.10760) |
| 08a | [DeepSeek‑R1](https://arxiv.org/abs/2501.12948) 的 R1‑Zero 和 R1 流程 | 区分冷启动、可验证奖励、拒绝采样、蒸馏 | [DeepSeekMath](https://arxiv.org/abs/2402.03300)、[过程监督](https://arxiv.org/abs/2305.20050) |
| 08b | [推理时计算分配](https://arxiv.org/abs/2408.03314) 的难度分层 | 画预算与成功率曲线，写出验证器出错的代价 | [OpenAI o1 研究说明](https://openai.com/index/learning-to-reason-with-llms/) |
| 09 | [RAG](https://arxiv.org/abs/2005.11401) 的两种边缘化 | 区分证据找不到、找错版本、读错、答非所问 | [ReAct](https://arxiv.org/abs/2210.03629)、[长上下文](https://arxiv.org/abs/2307.03172) |
| 10 | [CLIP](https://arxiv.org/abs/2103.00020) 图 3 | 手算双向损失，指出负样本被误标的情形 | [ViT](https://arxiv.org/abs/2010.11929)、[视觉指令训练](https://arxiv.org/abs/2304.08485)、[DDPM](https://arxiv.org/abs/2006.11239) |
| 11 | [HELM](https://arxiv.org/abs/2211.09110) 的场景与指标 | 自制评估矩阵，选一个会被均值遮掉的子群 | [校准](https://arxiv.org/abs/1706.04599)、[机制追踪](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) |
| 12 | [OpenAI 系统卡](https://deploymentsafety.openai.com/gpt-6-3-astra) 或 [Anthropic 系统卡](https://www.anthropic.com/system-cards) | 做一次证据审查，写下无法从公开资料推出的技术细节 | [Anthropic 的后训练说明](https://alignment.anthropic.com/training/interventions/) |

## 用课程补缺口

| 遇到的实际障碍 | 只去这里补一次 | 返回的任务 |
| --- | --- | --- |
| 泛化、偏差方差和交叉验证 | [ISLP](https://www.statlearning.com/) 分类与重采样两章 | 看 03 的验证差异，设计按来源分组的重采样 |
| 张量与链式法则 | [动手学深度学习](https://zh.d2l.ai/) 自动微分、MLP，配 [PyTorch](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) | 重写 03 的训练循环 |
| 不懂嵌入与序列模型 | [Stanford CS224N](https://web.stanford.edu/class/cs224n/) 词向量与注意力 | 解释相似度与因果遮罩为什么分开做 |
| 想自己实现现代语言模型 | [Stanford CS336 2026](https://cs336.stanford.edu/) 或 [2025 归档](https://cs336.stanford.edu/spring2025/) | 从作业 1 选分词和注意力，作业 2–4 选一次性能分析、拟合和数据清洗，作业 5 读对齐与推理。完整大规模作业另需算力。 |

[下一步　把笔记变成一份研究报告](projects.md)
