"""从 4 个观测学一个分布。仅用 Python 标准库。"""
import argparse
import math

OBS = (0, 0, 0, 1)  # 每次看到 | 后下一个字母是 a、a、a、b


def softmax(z):
    peak = max(z)
    weights = [math.exp(v - peak) for v in z]
    return [w / sum(weights) for w in weights]


def objective(z, labels=OBS):
    peak = max(z)
    log_sum = math.log(sum(math.exp(v - peak) for v in z))
    return sum(log_sum - (z[y] - peak) for y in labels) / len(labels)


def gradient(z, labels=OBS):
    p = softmax(z)
    return [v - labels.count(i) / len(labels) for i, v in enumerate(p)]


def numerical(z, h=1e-5):
    ans = []
    for j in range(len(z)):
        plus, minus = z.copy(), z.copy()
        plus[j] += h
        minus[j] -= h
        ans.append((objective(plus) - objective(minus)) / (2 * h))
    return ans


def step(z, lr):
    return [v - lr * g for v, g in zip(z, gradient(z))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    if args.steps < 1 or not math.isfinite(args.lr) or abs(args.lr) > 1000:
        ap.error("steps >= 1, |lr| <= 1000")
    z = [0.0, 0.0]
    print("gradient:", gradient(z), "central difference:", numerical(z))
    print(" step      z_a      z_b     p(a)   train_NLL    shift_NLL")
    for i in range(args.steps + 1):
        if i in {0, 1, 2, 5, args.steps}:
            print(f"{i:5} {z[0]:8.4f} {z[1]:8.4f} {softmax(z)[0]:8.4f}"
                  f" {objective(z):11.5f} {objective(z, (0, 1, 1, 1)):12.5f}")
        z = step(z, args.lr)


if __name__ == "__main__":
    main()
