"""收益来自检索、过滤时点，还是允许拒答？全为合成档案和确定性规则。"""
import argparse
from dataclasses import dataclass
from random import Random
from statistics import mean


@dataclass(frozen=True)
class Record:
    name: str
    published: int
    value: int
    terms: frozenset


@dataclass(frozen=True)
class Case:
    target: str
    cutoff: int
    records: tuple
    truth: int | None


def sample(seed, size):
    """每题一个独立资料库。已知答案来自生成过程，不调用检索函数。"""
    r = Random(seed)
    cases = []
    for i in range(size):
        entity = f"A{i}"
        cost = r.randint(2, 12)
        known = r.random() < .8
        basic = frozenset(("03", "cost"))
        docs = [Record("B", 3, cost + 10, basic | {"B"})]
        if known:
            terms = basic | {entity} if r.random() < .8 else {"03", entity, "fee"}
            docs.append(Record(entity, 3, cost, frozenset(terms)))
        if r.random() < .65 or not known:
            docs.append(Record(entity, 5, cost + 1, basic | {entity}))
        r.shuffle(docs)
        cases.append(Case(entity, 3, tuple(docs), cost if known else None))
    return cases


def retrieve(case, k, policy):
    docs = case.records
    if policy == "before":
        docs = [x for x in docs if x.published <= case.cutoff]
    elif policy not in {"after", "unfiltered"}:
        raise ValueError("unknown policy")
    query = {"03", "cost", case.target}
    docs = sorted(docs, key=lambda x: (len(query & x.terms), x.published), reverse=True)[:k]
    if policy == "after":
        docs = [x for x in docs if x.published <= case.cutoff]
    return docs


def answer(case, k, policy):
    docs = retrieve(case, k, policy)
    # 阅读器只核验主体，时间规则是本实验唯一改变的模块。
    return next((d for d in docs if d.name == case.target), None)


def metrics(cases, k, policy):
    predictions = [answer(c, k, policy) for c in cases]
    correct, wrong, abstain, future = 0, 0, 0, 0
    outcomes = []
    for case, pred in zip(cases, predictions):
        if pred is None:
            abstain += 1
            outcomes.append(0)
        elif pred.published > case.cutoff or pred.value != case.truth:
            future += int(pred.published > case.cutoff)
            wrong += 1
            outcomes.append(-2)
        else:
            correct += 1
            outcomes.append(1)
    return correct, wrong, abstain, future, outcomes


def paired_bootstrap(a, b, seed=42, repeats=2000):
    """对每道题先取 b-a，再按题有放回重采样，取近似百分位区间。"""
    if len(a) != len(b) or not a or repeats < 40:
        raise ValueError("需要非空配对数据和至少 40 次重采样")
    diff = [y - x for x, y in zip(a, b)]
    rng = Random(seed)
    sims = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(repeats))
    return mean(diff), sims[int(.025 * repeats)], sims[int(.975 * repeats)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=120)
    parser.add_argument("--k", type=int, default=1)
    args = parser.parse_args()
    if min(args.size, args.k) < 1:
        parser.error("size, k 应为正数")
    cases = sample(args.seed, args.size)
    print("known =", sum(c.truth is not None for c in cases), "total =", len(cases))
    values = {}
    print("policy        correct wrong abstain future coverage utility")
    for policy in ("unfiltered", "after", "before"):
        hit, miss, skip, future, values[policy] = metrics(cases, args.k, policy)
        print(f"{policy:12} {hit:8} {miss:5} {skip:7} {future:6} "
              f"{1-skip/len(cases):8.1%} {mean(values[policy]):7.3f}")
    estimate, low, high = paired_bootstrap(values["after"], values["before"])
    print(f"before - after (utility): {estimate:.3f}  paired bootstrap 95% [{low:.3f}, {high:.3f}]")


if __name__ == "__main__":
    main()
