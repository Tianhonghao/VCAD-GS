"""Offline checks for VCAD-GS analytical claims. Run with Python 3.9+.
These tests use exact fractions and synthetic examples, without any scene data.
They do not evaluate a trained model or validate the manuscript benchmark scores.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, log10


def check(ok, case):
    if not ok:
        raise AssertionError(case)


def endpoint_counts(n, k):
    # Indices are zero-based here and one-based in the manuscript.
    counts = [0] * n
    for sample in combinations(range(n), k):
        counts[sample[0]] += 1
        counts[sample[-1]] += 1
        distances = [i * i + 2 * i + 1 for i in sample]
        total = sum(abs(a - b) for a, b in zip(distances, distances[1:]))
        check(total == distances[-1] - distances[0], sample)
    expected = [comb(n - 1 - i, k - 1) + comb(i, k - 1) for i in range(n)]
    check(counts == expected, (n, k))
    check(sum(counts) == 2 * comb(n, k), (n, k, "normalization"))
    return counts


def clip(x):
    return max(F(0), min(x, F(1)))


def verify_filter():
    tau = F(1, 10)
    count = 0
    for i, j, m in product(range(-5, 26), range(21), range(-4, 5)):
        x, target, correction = F(i, 20), F(j, 20), F(m, 40)
        out = clip(x + correction)
        lower = max(0, abs(clip(x) - target) - tau)
        exact = max(0, clip(x - tau) - target, target - clip(x + tau))
        check(abs(out - target) >= exact >= lower, (x, target, correction))
        best = clip(x + max(-tau, min(tau, target-x)))
        check(abs(best-target) == exact, (x, target, "attainment"))
        count += 1
    uniform = [F(4, 100)] * 100
    concentrated = [F(4, 10)] + [F(0)] * 99
    def floor(errors, cap):
        return sum(max(F(0), e - cap) ** 2 for e in errors) / len(errors)
    raw = floor(uniform, 0)
    check(raw == floor(concentrated, 0) == F(16, 10000), "MSE")
    check(floor(uniform, tau) == 0, "uniform")
    bound = floor(concentrated, tau)
    check(bound == F(9, 10000), "concentrated")
    gain = (raw - bound) / raw
    check(gain == F(7, 16), "relative MSE reduction")
    check(round(-10 * log10(bound), 2) == 30.46, "PSNR")
    print(f"Clipping and error bound: {count} scalar combinations")
    print(f"MSE {float(raw):.4f}, floor {float(bound):.4f}, ceiling {-10*log10(bound):.2f} dB")
    print(f"Maximum relative MSE reduction {float(gain):.2%}")


if __name__ == "__main__":
    total = 0
    for n in range(4, 15):
        for k in range(4, n + 1):
            counts = endpoint_counts(n, k)
            total += comb(n, k)
            if (n, k) == (8, 4):
                print("Endpoint counts for 70 subsets:", counts)
    print(f"Telescoping and endpoint formula: {total} subsets")
    verify_filter()
