"""一层自回归 Transformer。命令行示例见 lessons/04-transformer.md 和 05-pretrain.md。"""
import argparse
from itertools import combinations, permutations
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

SYMBOLS = "abcdefgh^|"  # ^ 表示开始，| 分隔两段
BOS, SEP = 8, 9
VOCAB = len(SYMBOLS)
WIDTH = 4
CONTEXT = 2 * WIDTH + 1  # 10 个 token 组成 9 个预测位置


def documents(groups):
    """同一组四个符号的所有排列都放在同一分区。"""
    return torch.tensor([(BOS, *p, SEP, *p) for g in groups for p in permutations(g)])


def split_data(split_seed=19):
    groups = list(combinations(range(BOS), WIDTH))
    random.Random(split_seed).shuffle(groups)
    return documents(groups[:46]), documents(groups[46:58]), documents(groups[58:])


def text(row):
    return "".join(SYMBOLS[int(i)] for i in row)


def attention(q, k, v):
    """q, k, v 的末两维为 [时间, 每头宽度]。返回每个位置读到的值和权重。"""
    t, d = q.shape[-2:]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    future = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return weights @ v, weights


class TinyLM(nn.Module):
    """无 dropout 的单层 Pre-LN decoder，便于对照有无绝对位置表示。"""

    def __init__(self, positions=True, width=32, heads=2):
        super().__init__()
        if width % heads:
            raise ValueError("隐藏层宽度必须能被头数整除")
        self.heads = heads
        self.positions = positions
        self.token = nn.Embedding(VOCAB, width)
        self.pos = nn.Embedding(CONTEXT, width)
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.ln2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Linear(4 * width, width))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, VOCAB))

    def forward(self, ids, show_weights=False):
        b, t = ids.shape
        x = self.token(ids)  # [B, T, D]
        if self.positions:
            x = x + self.pos(torch.arange(t, device=ids.device))
        fused = self.qkv(self.ln1(x))  # 一次矩阵乘法获得三组投影
        q, k, v = fused.reshape(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        values, weights = attention(q, k, v)
        joined = values.transpose(1, 2).reshape(b, t, -1)
        x = x + self.mix(joined)
        x = x + self.ff(self.ln2(x))
        logits = self.out(x)
        if show_weights:
            return logits, weights
        return logits


def fit_bigram(train):
    """只看当下符号。每格加一次虚拟计数，避免没见过的转移产生无穷损失。"""
    pairs = train[:, :-1] * VOCAB + train[:, 1:]
    counts = torch.bincount(pairs.flatten(), minlength=VOCAB**2).view(VOCAB, VOCAB)
    log_counts = (counts + 1).float().log()
    return lambda ids: log_counts[ids]  # 经 softmax 等价于按行归一化计数


def lm_loss(model, docs):
    # logits[b,t,:] 以 docs[b,:t+1] 为条件，预测 docs[b,t+1]。
    logits = model(docs[:, :-1])
    return F.cross_entropy(logits.reshape(-1, VOCAB), docs[:, 1:].reshape(-1))


@torch.no_grad()
def generate(model, prompt, steps):
    ids = prompt
    for _ in range(steps):
        next_id = model(ids)[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    return ids[:, prompt.size(1):]


@torch.no_grad()
def report(model, docs, name):
    # 预测下一个 token 的损失用真实前缀，整串正确率必须改用模型自己生成的前缀。
    loss = lm_loss(model, docs).item()
    length = (docs.size(1) - 2) // 2
    answers = docs[:, -length:]
    pred = generate(model, docs[:, :-length], length)
    correct = pred.eq(answers)
    first = correct[:, 0].float().mean().item()
    exact = correct.all(dim=1).float().mean().item()
    print(f"{name:<18} loss={loss:.3f}  ppl={math.exp(loss):.3f}  "
          f"first={first:6.1%}  exact={exact:6.1%}  {text(docs[0, :-length])}{text(pred[0])}")


def train_model(train, valid, positions, steps, seed):
    torch.manual_seed(seed)
    model = TinyLM(positions=positions)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    batches = torch.Generator().manual_seed(seed + 1)
    for step in range(1, steps + 1):
        model.train()
        docs = train[torch.randint(len(train), (64,), generator=batches)]
        optimizer.zero_grad(set_to_none=True)
        loss = lm_loss(model, docs)
        loss.backward()
        optimizer.step()
        if step in {1, steps // 2, steps}:
            model.eval()
            with torch.no_grad():
                print(f"step={step:4d}  train={lm_loss(model, train):.3f}  "
                      f"valid={lm_loss(model, valid):.3f}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=220, help="每个模型更新次数")
    parser.add_argument("--seed", type=int, default=42, help="参数初始化和批次采样种子")
    parser.add_argument("--split-seed", type=int, default=19, help="分组切分种子")
    parser.add_argument("--few", action="store_true", help="仅用每个训练组的一条随机排列")
    parser.add_argument("--test", action="store_true", help="协议固定后才计算测试集结果")
    parser.add_argument("--inspect", action="store_true", help="印出手算题与验证样本的注意力")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    train, valid, test = split_data(args.split_seed)
    if args.few:
        rng = torch.Generator().manual_seed(123)
        train = train[24 * torch.arange(46) + torch.randint(24, (46,), generator=rng)]
    print(f"torch={torch.__version__} seed={args.seed} split={args.split_seed} "
          f"steps={args.steps} train/valid/test={len(train)}/{len(valid)}/{len(test)}")
    if args.inspect:
        q = torch.tensor([[1.], [1.], [1.]])
        k = torch.tensor([[0.], [math.log(3)], [10.]])
        v = torch.tensor([[2.], [6.], [90.]])
        values, weights = attention(q, k, v)
        print("manual weights:", weights, "\nmanual values:", values.flatten())
    report(fit_bigram(train), valid, "bigram/valid")
    for positions in (False, True):
        name = "pos" if positions else "no-pos"
        print(f"\n{name}")
        model = train_model(train, valid, positions, args.steps, args.seed)
        report(model, train, f"{name}/train")
        report(model, valid, f"{name}/valid")
        if args.inspect:
            with torch.no_grad():
                _, weights = model(valid[:1, :-1], show_weights=True)
            print("prefix:", text(valid[0, :WIDTH + 2]), "  attention from | by head:")
            print(weights[0, :, WIDTH + 1, :])
        if args.test:
            report(model, test, f"{name}/test")
        if positions:
            shorter = documents(combinations(range(BOS), WIDTH - 1))
            report(model, shorter, "pos/length-3")


if __name__ == "__main__":
    main()
