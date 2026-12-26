"""第 06 课。仅用标准库核对理论数量级，避免申请任何模型权重或显存。"""

import argparse
import math

GIB = 2**30
BILLION = 10**9


def positive(*counts):
    if any(n <= 0 for n in counts):
        raise ValueError("计数必须为正")


def train_flops(parameters, tokens):
    """稠密模型主要线性层，忽略 attention 点积等额外成本。"""
    positive(parameters, tokens)
    return 6 * parameters * tokens


def adam_bytes(parameters):
    """假设低精度参数与梯度，FP32 主副本、一阶矩、二阶矩。"""
    positive(parameters)
    return (2 + 2 + 4 + 4 + 4) * parameters


def cache_bytes(batch, length, layers, width, item_bytes=2):
    """width 是单个 token 在一层缓存的全部标量数，已含 K 和 V。"""
    positive(batch, length, layers, width, item_bytes)
    return batch * length * layers * width * item_bytes


def oss_cache(batch, length):
    """gpt-oss-120b 理想化紧凑缓存。18 全局层，18 局部层。"""
    width = 2 * 8 * 64
    global_cache = cache_bytes(batch, length, 18, width)
    local_cache = cache_bytes(batch, min(128, length), 18, width)
    return global_cache + local_cache


def v3_matrices(active=False):
    """V3 主干大矩阵。按 token 计算时，忽略输入查表的一行。"""
    d, heads, layers, dense_layers = 7168, 128, 61, 3
    moe_layers = layers - dense_layers
    query = d * 1536 + 1536 * heads * (128 + 64)
    key_value = d * (512 + 64) + 512 * heads * (128 + 128)
    output = heads * 128 * d
    one_expert = 3 * d * 2048
    routed = 8 if active else 256
    return {
        "embedding + output": d * 129280 * (1 if active else 2),
        "MLA": layers * (query + key_value + output),
        "dense FFN": dense_layers * 3 * d * 18432,
        "router": moe_layers * d * 256,
        "experts": moe_layers * (1 + routed) * one_expert,
    }


def online_attention(pairs):
    """给一行有限的 (score, scalar_value)，依次归并单元素块。"""
    maximum = -math.inf
    numerator = denominator = 0.0
    for score, value in pairs:
        new_max = max(maximum, score)
        old_scale = math.exp(maximum - new_max)
        weight = math.exp(score - new_max)
        numerator = numerator * old_scale + weight * value
        denominator = denominator * old_scale + weight
        maximum = new_max
    if denominator == 0:
        raise ValueError("至少需要一个可见的键")
    return numerator / denominator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=8192, help="每条序列已缓存的 token 数")
    parser.add_argument("--batch", type=int, default=1, help="等长、无共享前缀的并行请求数")
    args = parser.parse_args()
    if min(args.batch, args.length) <= 0:
        parser.error("--batch 和 --length 必须为正整数")

    print("稠密模型 | 参数 B | 训练 token B | 训练 FLOPs | Adam 状态合计 GiB")
    for n, t in [(1, 20), (2, 10), (4, 5)]:
        cost = train_flops(n * BILLION, t * BILLION)
        print(f"{n:>15} {t:>14} {cost:>16.2e} {adam_bytes(n * BILLION) / GIB:>15.3f}")

    print(f"KV 缓存 GiB | batch={args.batch} length={args.length} 2 bytes/标量")
    for name, heads in [("MHA", 32), ("GQA", 8), ("MQA", 1)]:
        size = cache_bytes(args.batch, args.length, 32, 2 * heads * 128)
        print(f"  {name:>3} (32 层示例)      {size / GIB:.6f}")
    expanded = cache_bytes(args.batch, args.length, 61, 128 * (128 + 64 + 128))
    compact = cache_bytes(args.batch, args.length, 61, 512 + 64)
    print(f"  V3 展开缓存         {expanded / GIB:.6f}")
    print(f"  V3 压缩缓存         {compact / GIB:.6f}")
    print(f"  gpt-oss-120b        {oss_cache(args.batch, args.length) / GIB:.6f}")

    total, active = v3_matrices(), v3_matrices(active=True)
    print("V3 大矩阵 | 总量 B | 每 token 活跃量 B")
    for name in total:
        print(f"  {name:<18} {total[name] / BILLION:>9.4f} {active[name] / BILLION:>9.4f}")
    print(f"  合计               {sum(total.values()) / BILLION:>9.4f} "
          f"{sum(active.values()) / BILLION:>9.4f}")
    merged = online_attention([(1000.0, 1.0), (1000.0 + math.log(3), 5.0)])
    print(f"在线 softmax 加权值 = {merged:.6f}")


if __name__ == "__main__":
    main()
