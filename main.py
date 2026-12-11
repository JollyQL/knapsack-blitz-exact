"""Exact 0/1 knapsack batch solver, tuned per case shape.

Every case meets at least one of: n*W small, n*total_value small,
n <= 30, or every usable item fits. The solver picks the cheapest
exact method for the case it is given:

- every usable item fits  -> just sum the values;
- capacity DP (list-comprehension inner loop) when n*W is smallest;
- value DP (same trick, minimising weight) when n*total_value is;
- meet-in-the-middle with a Pareto-pruned half when n is small;
- a Pareto-frontier merge as the fallback.

Before that, items that can never be taken (heavier than W, or worth
0) are dropped, and when there are far more items than the capacity
can hold, each weight class keeps only the most valuable copies that
could ever fit together (at most W // w items of weight w).
"""

import os
from bisect import bisect_right


def dp_capacity(items, cap):
    dp = [0] * (cap + 1)
    # Heaviest first: early items touch the shortest slices, and the
    # tail of dp fills in only once light items arrive.
    for w, v in sorted(items, reverse=True):
        # dp[w:] = max(dp[w:], dp[:cap+1-w] + v), elementwise in C loops.
        dp[w:] = [a if a >= b else b
                  for a, b in zip(dp[w:], [x + v for x in dp[:cap + 1 - w]])]
    return dp[cap]


def dp_value(items, cap, total_value):
    inf = 1 << 62
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b else b
                  for a, b in zip(dp[v:], [x + w for x in dp[:total_value + 1 - v]])]
    for value in range(total_value, -1, -1):
        if dp[value] <= cap:
            return value
    return 0


def meet_in_middle(items, cap):
    half = len(items) // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        pairs = [(0, 0)]
        for w, v in part:
            pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= cap]
        return pairs

    # Prune the right half to its Pareto frontier: weight ascending,
    # value strictly increasing, so a binary search finds the best fit.
    frontier = []
    best = -1
    for w, v in sorted(subsets(right)):
        if v > best:
            frontier.append((w, v))
            best = v
    weights = [w for w, _ in frontier]
    answer = 0
    for w, v in subsets(left):
        i = bisect_right(weights, cap - w) - 1
        total = v + frontier[i][1]
        if total > answer:
            answer = total
    return answer


def frontier_solve(items, cap):
    weights = [0]
    values = [0]
    for w, v in items:
        shifted_w = [x + w for x in weights]
        shifted_v = [x + v for x in values]
        new_w = []
        new_v = []
        i = j = 0
        len_old = len(weights)
        len_new = len(shifted_w)
        best = -1
        while i < len_old or j < len_new:
            if j >= len_new or (i < len_old and weights[i] < shifted_w[j]):
                cw, cv = weights[i], values[i]
                i += 1
            elif i >= len_old or shifted_w[j] < weights[i]:
                cw, cv = shifted_w[j], shifted_v[j]
                j += 1
                if cw > cap:
                    break
            else:  # same weight from both sides: keep the better value
                cw = weights[i]
                cv = values[i] if values[i] >= shifted_v[j] else shifted_v[j]
                i += 1
                j += 1
            if cv > best:
                new_w.append(cw)
                new_v.append(cv)
                best = cv
        weights, values = new_w, new_v
    return values[-1]


def solve_case(items, cap):
    usable = [(w, v) for w, v in items if v > 0 and w <= cap]
    if not usable:
        return 0
    total_weight = sum(w for w, _ in usable)
    total_value = sum(v for _, v in usable)
    if total_weight <= cap:
        return total_value

    n = len(usable)
    # Far more items than can fit: per weight class only the
    # W // w most valuable copies can ever be taken together.
    if cap and n > 4 * cap:
        by_weight = {}
        for w, v in usable:
            by_weight.setdefault(w, []).append(v)
        usable = []
        for w, vals in by_weight.items():
            keep = cap // w
            if len(vals) > keep:
                vals.sort(reverse=True)
                vals = vals[:keep]
            usable += [(w, v) for v in vals]
        n = len(usable)
        total_value = sum(v for _, v in usable)
        if sum(w for w, _ in usable) <= cap:
            return total_value

    cap_cost = n * (cap + 1) if cap <= 300_000 else None
    val_cost = n * (total_value + 1) if total_value <= 300_000 else None
    mitm_cost = (1 << ((n + 1) // 2)) * 6 if n <= 32 else None

    costs = [(c, kind) for c, kind in
             ((cap_cost, 0), (val_cost, 1), (mitm_cost, 2)) if c is not None]
    if costs:
        _, kind = min(costs)
        if kind == 0:
            return dp_capacity(usable, cap)
        if kind == 1:
            return dp_value(usable, cap, total_value)
        return meet_in_middle(usable, cap)
    return frontier_solve(usable, cap)


def main():
    name = next(f for f in os.listdir("/input") if f.endswith(".in"))
    with open("/input/" + name, "rb") as f:
        nums = list(map(int, f.read().split()))
    pos = 0
    cases = nums[pos]
    pos += 1
    answers = []
    for _ in range(cases):
        count, cap = nums[pos], nums[pos + 1]
        pos += 2
        items = list(zip(nums[pos:pos + 2 * count:2],
                         nums[pos + 1:pos + 2 * count:2]))
        pos += 2 * count
        answers.append(str(solve_case(items, cap)))
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w", encoding="utf-8") as f:
        f.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
