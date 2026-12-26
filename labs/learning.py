"""同一分类问题，比较线性、手工交互和多层感知机。"""
import argparse

import torch
from torch import nn
from torch.nn import functional as F


def dataset(size, seed, noise):
    gen = torch.Generator().manual_seed(seed)
    x = 2 * torch.rand(size, 2, generator=gen) - 1
    y = (x[:, 0] * x[:, 1] > 0).long()
    flips = (torch.rand(size, generator=gen) < noise).long()
    return x, y ^ flips


def features(x, model_type):
    if model_type == "product":
        return torch.cat([x, x[:, :1] * x[:, 1:]], dim=1)
    return x


def build(kind):
    if kind == "mlp":
        return nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
    return nn.Linear(3 if kind == "product" else 2, 2)


def metrics(logits, y):
    loss = F.cross_entropy(logits, y)
    accuracy = (logits.argmax(dim=1) == y).float().mean()
    return loss.item(), accuracy.item()


def fit(kind, train, valid, seed=17, steps=200):
    torch.manual_seed(seed)
    net = build(kind)
    opt = torch.optim.Adam(net.parameters(), lr=0.04)
    x, y = train
    x = features(x, kind)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = net(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        v, labels = valid
        return (sum(p.numel() for p in net.parameters()), *metrics(net(x), y),
                *metrics(net(features(v, kind)), labels))


def autograd_check():
    z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    loss = F.cross_entropy(z.expand(4, 2), torch.tensor([0, 0, 0, 1]))
    loss.backward()
    return z.grad.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.05)
    args = parser.parse_args()
    if args.size < 1 or args.steps < 1 or not 0 <= args.noise <= 1:
        parser.error("size 与 steps 应为正整数，noise 在 [0,1] 内")
    torch.set_num_threads(1)
    # 固定数据，不同 --seed 只改变初始化
    train = dataset(args.size, 101, args.noise)
    valid = dataset(2048, 102, args.noise)
    print("first_step gradient via autograd:", autograd_check())
    print("model     params   train_NLL  train_acc   valid_NLL  valid_acc")
    for kind in ("linear", "product", "mlp"):
        n, tl, ta, vl, va = fit(kind, train, valid, args.seed, args.steps)
        print(f"{kind:8s} {n:7d} {tl:11.4f} {ta:10.2%} {vl:11.4f} {va:10.2%}")


if __name__ == "__main__":
    main()
