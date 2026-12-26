"""第 07–08 课。二选一策略的 DPO 与固定策略的多次采样。默认仅需标准库，--tiny 需要 PyTorch。"""

import argparse
import math
import random
from collections import Counter

# 每对答案按偏好顺序相减，特征为「单位是否匹配」和「多写了几句」。
# 参考策略对两个答案各给 1/2 的概率，因此参考 log odds 为 0。
LONG_WINS = (1, 2)
SHORT_WINS = (1, -2)
BUDGETS = (1, 4, 16, 64)


def sigmoid(z):
    """两条分支避免 exp(很大的正数)。"""
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    return math.exp(z) / (1 + math.exp(z))


def log_odds(weights, features):
    return weights[0] * features[0] + weights[1] * features[1]


def dpo_loss_grad(weights, pairs, beta=1.0):
    """返回平均 DPO 损失和对两个权重的解析梯度。"""
    if not pairs or beta <= 0:
        raise ValueError("需要至少一个偏好对，且 beta 必须为正")
    loss = g_unit = g_length = 0.0
    for pair in pairs:
        z = beta * log_odds(weights, pair)
        loss += max(0, -z) + math.log1p(math.exp(-abs(z)))  # -log(sigmoid(z))
        factor = -beta * sigmoid(-z)
        g_unit += factor * pair[0]
        g_length += factor * pair[1]
    n = len(pairs)
    return loss / n, (g_unit / n, g_length / n)


def fit(pairs, steps=80, lr=0.2, beta=1.0):
    w = (0.0, 0.0)
    for _ in range(steps):
        _, grad = dpo_loss_grad(w, pairs, beta)
        w = (w[0] - lr * grad[0], w[1] - lr * grad[1])
    return w


def advantages(rewards):
    """结果奖励的组内标准化，使用总体标准差。此处仅演示 GRPO 的优势项。"""
    if not rewards:
        raise ValueError("奖励组不能为空")
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    if std == 0:
        return [0.0] * len(rewards)
    return [(r - mean) / std for r in rewards]


# 题目要求以「百分点」为单位回答从 2% 到 3% 的变化量。
# 固定策略的四种输出。评分表是人为设定的有缺陷的验证器。
CORRECT = "1"
SCORES = {"1": 0.9, "50": 0.3, "0.01": 0.2, "3": 1.0}


def sample_answer(rng, trap_rate):
    u = rng.random()
    if u < 0.40:
        return "1"
    if u < 0.75:
        return "50"
    if u < 1 - trap_rate:
        return "0.01"
    return "3"  # 误报期末值，最受评分表青睐


def evaluate(answers, scores=SCORES):
    """返回是否覆盖正确答案、投票是否正确、代理评分最高者是否正确。"""
    # 同票时选最早出现的答案，不利用标准答案打破平局。
    vote = Counter(answers).most_common(1)[0][0]
    best = max(answers, key=scores.get)
    return CORRECT in answers, vote == CORRECT, best == CORRECT


def simulate(trials=10000, seed=7, trap_rate=0.05, trap_score=1.0):
    """对每轮同一串候选取不同长度前缀，让预算间可配对比较。"""
    if trials < 1 or not 0 <= trap_rate <= 0.25:
        raise ValueError("trials 应为正整数，trap-rate 范围为 [0, 0.25]")
    scores = {**SCORES, "3": trap_score}
    rng = random.Random(seed)
    counts = {k: [0, 0, 0] for k in BUDGETS}
    for _ in range(trials):
        answers = [sample_answer(rng, trap_rate) for _ in range(max(BUDGETS))]
        for k in BUDGETS:
            for j, success in enumerate(evaluate(answers[:k], scores)):
                counts[k][j] += success
    return {k: tuple(c / trials for c in row) for k, row in counts.items()}


def tiny_demo():
    """选做实验。在同一个已学会复制的 Transformer 上比较 SFT 与 DPO。"""
    from copy import deepcopy
    import torch
    from torch.nn import functional as F

    if __package__:
        from .tiny_lm import BOS, WIDTH, generate, split_data, train_model
    else:
        from tiny_lm import BOS, WIDTH, generate, split_data, train_model

    torch.set_num_threads(1)
    train, valid, _ = split_data()
    ref = train_model(train, valid, positions=True, steps=220, seed=42)
    ref.eval().requires_grad_(False)

    def score(model, docs, remap):
        """计算指定四个答案 token 的条件对数概率之和，不对提示词计分。"""
        prefix, answer = docs[:, :-WIDTH], docs[:, -WIDTH:]
        if remap:
            answer = BOS - 1 - answer
        inputs = torch.cat([prefix, answer[:, :-1]], dim=1)
        logits = model(inputs)[:, -WIDTH:, :]
        logp = logits.log_softmax(-1).gather(-1, answer.unsqueeze(-1))
        return logp.squeeze(-1).sum(1)

    def margin(model, docs):
        return score(model, docs, True) - score(model, docs, False)

    @torch.no_grad()
    def report(model, label):
        prefix, answer = valid[:, :-WIDTH], valid[:, -WIDTH:]
        pred = generate(model, prefix, WIDTH)
        exact = pred.eq(BOS - 1 - answer).all(1).float().mean()
        copy = pred.eq(answer).all(1).float().mean()
        win = score(model, valid, True)
        lose = score(model, valid, False)
        print(f"{label:8}  logP_map={win.mean():7.2f}  logP_copy={lose.mean():7.2f}  "
              f"remap={exact:6.1%}  copy={copy:6.1%}")

    report(ref, "base")
    batches = torch.randint(len(train), (80, 64), generator=torch.Generator().manual_seed(13))
    for method in ("SFT", "DPO"):
        model = deepcopy(ref).requires_grad_(True).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        for step, idx in enumerate(batches, 1):
            docs = train[idx]
            if method == "SFT":
                loss = -score(model, docs, True).mean()
            else:
                delta = margin(model, docs) - margin(ref, docs)
                loss = -F.logsigmoid(0.1 * delta).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step in (20, 80):
                report(model.eval(), f"{method}/{step}")
                model.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trap-rate", type=float, default=0.05)
    parser.add_argument("--trap-score", type=float, default=1.0)
    parser.add_argument("--tiny", action="store_true", help="运行 PyTorch 复制与替换实验")
    args = parser.parse_args()
    if args.tiny:
        tiny_demo()
        return
    if args.trials < 1 or not 0 <= args.trap_rate <= 0.25:
        parser.error("trials 应为正整数，trap-rate 范围为 [0, 0.25]")

    print("07  DPO | train_loss  w_unit  w_length  P(long wins)  P(short wins)")
    for name, pairs in (
        ("biased", [LONG_WINS, LONG_WINS]),
        ("balanced", [LONG_WINS, SHORT_WINS]),
    ):
        w = fit(pairs)
        loss, _ = dpo_loss_grad(w, pairs)
        p_long = sigmoid(log_odds(w, LONG_WINS))
        p_short = sigmoid(log_odds(w, SHORT_WINS))
        print(f"{name:8}  {loss:10.4f}  {w[0]:6.3f}  {w[1]:8.3f}  "
              f"{p_long:12.4f}  {p_short:13.4f}")

    print("\n08  GRPO advantages", advantages([1, 1, 0, 0]))
    print(f"trials={args.trials} seed={args.seed} trap_rate={args.trap_rate} "
          f"trap_score={args.trap_score}")
    print(" k  coverage    vote   best-of-k")
    rows = simulate(args.trials, args.seed, args.trap_rate, args.trap_score)
    for k, (coverage, vote, best) in rows.items():
        print(f"{k:2}  {coverage:8.4f}  {vote:6.4f}  {best:10.4f}")


if __name__ == "__main__":
    main()
