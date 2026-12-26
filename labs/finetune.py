"""用相同的预训练模型比较不更新、全参微调、低秩微调。见 research/finetune.md。"""
import argparse
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .tiny_lm import BOS, WIDTH, VOCAB, generate, split_data, train_model

PROMPT = WIDTH + 2


def new_task(copy_docs, task):
    """第 5 位用 ^ 表示本轮新任务，用 | 表示复制。前缀不同，两个任务没有相互矛盾的标签。"""
    docs = copy_docs.clone()
    docs[:, PROMPT - 1] = BOS
    letters = docs[:, 1:1 + WIDTH]
    if task == "reverse":
        docs[:, PROMPT:] = letters.flip(1)
    elif task == "shift":
        docs[:, PROMPT:] = (letters + 1) % BOS  # 8 个字母内循环
    else:
        raise ValueError(f"未知任务 {task}")
    return docs


def answer_loss(model, docs):
    # 下标 5 的 logits 预测下标 6 的 token，直到下标 8 的 logits。
    logits = model(docs[:, :-1])[:, PROMPT - 1:]
    answers = docs[:, PROMPT:]
    return F.cross_entropy(logits.reshape(-1, VOCAB), answers.reshape(-1))


class LowRank(nn.Module):
    """冻结原有投影，仅训练两次小矩阵乘法组成的增量分支。"""

    def __init__(self, base, rank=4, alpha=4):
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError("rank 超出了可用范围")
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(rank, base.in_features) * 0.02)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x):
        if not self.enabled:
            return self.base(x)
        return self.base(x) + self.scale * F.linear(F.linear(x, self.a), self.b)


def adapt(base, method, rank=4, mix=False):
    model = deepcopy(base)
    model.zero_grad(set_to_none=True)
    if method == "full":
        return model.requires_grad_(True)
    model.requires_grad_(False)
    if method == "lora":
        model.qkv = LowRank(model.qkv, rank=rank)
        if mix:
            model.mix = LowRank(model.mix, rank=rank)
    elif method != "frozen":
        raise ValueError(f"未知方法 {method}")
    return model


def finetune(model, train, steps, lr, seed, replay=False, task="reverse"):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return model.eval()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    targets = new_task(train, task)
    batches = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        indices = torch.randint(len(train), (64,), generator=batches)
        docs = targets[indices]
        if replay:  # 总批量固定，后 32 条改回原任务
            docs[32:] = train[indices[32:]]
        optimizer.zero_grad(set_to_none=True)
        loss = answer_loss(model, docs)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def exact(model, docs):
    prediction = generate(model, docs[:, :PROMPT], WIDTH)
    return prediction.eq(docs[:, PROMPT:]).all(dim=1).float().mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["reverse", "shift"], default="reverse")
    parser.add_argument("--mix", action="store_true", help="额外对注意力输出投影使用 LoRA")
    parser.add_argument("--rank", type=int, default=4, help="LoRA 的秩，alpha 固定为 4")
    parser.add_argument("--steps", type=int, default=160, help="微调步数")
    parser.add_argument("--lr", type=float, default=0.01, help="两种微调共用的学习率")
    parser.add_argument("--seed", type=int, default=123, help="仅影响微调，不改变基座")
    parser.add_argument("--replay", action="store_true", help="把每批 64 条中的 32 条换回旧任务")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.rank <= 32 or args.lr <= 0:
        parser.error("steps 和 lr 须为正，rank 须介于 1 与 32 之间")
    torch.set_num_threads(1)
    train, valid, _ = split_data()
    base = train_model(train, valid, positions=True, steps=220, seed=42)
    print(f"task={args.task} mix={args.mix} rank={args.rank} "
          f"steps={args.steps} lr={args.lr} seed={args.seed} replay={args.replay}")
    original = exact(base, valid)
    for method in ("frozen", "full", "lora"):
        torch.manual_seed(args.seed)
        model = adapt(base, method, args.rank, args.mix)
        finetune(model, train, args.steps, args.lr, args.seed + 1, args.replay, args.task)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        new = exact(model, new_task(valid, args.task))
        old = exact(model, valid)
        print(f"{method:<6} trainable={count:5d}  {args.task}={new:6.1%}  "
              f"copy={old:6.1%}  copy_drop={(original - old)*100:5.1f} pp")
        if method == "lora":
            model.qkv.enabled = False
            if args.mix:
                model.mix.enabled = False
            print(f"adapter off: copy={exact(model, valid):.1%}")


if __name__ == "__main__":
    main()
