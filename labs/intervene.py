"""在已训练的 TinyLM 内部，对 | 位置各头的输出做干预。"""
import argparse

import torch

from labs.tiny_lm import WIDTH, split_data, train_model, generate


def first_token_accuracy(model, valid):
    prompt = valid[:, :WIDTH + 2]
    return (generate(model, prompt, 1)[:, 0] == valid[:, WIDTH + 2]).float().mean().item()


def intervene(model, valid, head, action):
    """改写 mix 之前的单头读出。不会修改训练参数。"""
    if not 0 <= head < model.heads or action not in {"zero", "shift", "identity"}:
        raise ValueError("请检查头编号和干预方式")

    def patch(module, inputs):
        x, = inputs
        y = x.clone()
        width = x.size(-1) // model.heads
        loc = slice(head * width, (head + 1) * width)
        values = x[:, WIDTH + 1, loc]
        if action == "zero":
            y[:, WIDTH + 1, loc] = 0.
        elif action == "shift":
            y[:, WIDTH + 1, loc] = values.roll(1, dims=0)
        return (y,)

    hook = model.mix.register_forward_pre_hook(patch)
    try:
        return first_token_accuracy(model, valid)
    finally:
        hook.remove()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.set_num_threads(1)
    train, valid, _ = split_data()
    model = train_model(train, valid, True, steps=220, seed=args.seed)
    model.eval()
    perm = torch.randperm(len(valid), generator=torch.Generator().manual_seed(71))
    valid = valid[perm]
    with torch.no_grad():
        _, weights = model(valid[:, :WIDTH + 2], show_weights=True)
        print(f"baseline first-token accuracy = {first_token_accuracy(model, valid):.2%}")
        for h in range(model.heads):
            focus = weights[:, h, WIDTH + 1, 1].mean().item()
            print(f"head={h}  weight_on_first={focus:.3f}", end="")
            for act in ("identity", "zero", "shift"):
                print(f"  {act}={intervene(model, valid, h, act):.2%}", end="")
            print()


if __name__ == "__main__":
    main()
