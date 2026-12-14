"""Week 02: study-time statistics. Run: python study_time_stats.py"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save the plot without needing a display
import matplotlib.pyplot as plt

# Self-created synthetic data (8 days)
STUDY_HOURS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
QUIZ_MARKS = [42, 48, 55, 62, 68, 74, 81, 88]
OUT = Path(__file__).parent / "outputs"


def mean(x):
    if not x:
        raise ValueError("list must not be empty")
    return sum(x) / len(x)


def median(x):
    s, n = sorted(x), len(x)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def variance(x, sample=False):
    """Population variance divides by n; sample variance divides by n-1."""
    m = mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - (1 if sample else 0))


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return sum(p * q for p, q in zip(a, b))


def covariance(x, y, sample=False):
    if len(x) != len(y):
        raise ValueError("lists must have the same length")
    mx, my = mean(x), mean(y)
    total = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return total / (len(x) - (1 if sample else 0))


def correlation(x, y):
    """Pearson r. Returns None when a list is constant (std = 0)."""
    sx, sy = math.sqrt(variance(x)), math.sqrt(variance(y))
    if sx == 0 or sy == 0:
        return None
    return covariance(x, y) / (sx * sy)


def gradient_descent(x, y, rate, steps=100):
    """Fit y = w*x + b by minimising mean squared error, starting at w=b=0."""
    w = b = 0.0
    n = len(x)

    def loss():
        return sum((w * a + b - t) ** 2 for a, t in zip(x, y)) / n

    losses = [loss()]
    for _ in range(steps):
        errors = [w * a + b - t for a, t in zip(x, y)]
        dw = 2 / n * dot(errors, x)
        db = 2 / n * sum(errors)
        w, b = w - rate * dw, b - rate * db
        losses.append(loss())
    return w, b, losses


def summary(name, x):
    print(f"\n{name}: {x}")
    print(f"  mean                = {mean(x):.4f}")
    print(f"  median              = {median(x):.4f}")
    print(f"  population variance = {variance(x):.4f}")
    print(f"  sample variance     = {variance(x, True):.4f}")
    print(f"  population std dev  = {math.sqrt(variance(x)):.4f}")
    print(f"  sample std dev      = {math.sqrt(variance(x, True)):.4f}")


def show_r(r):
    return "undefined (a list has zero standard deviation)" if r is None else f"{r:.4f}"


def main():
    OUT.mkdir(exist_ok=True)

    print("=== 1. Descriptive statistics ===")
    summary("Study hours", STUDY_HOURS)
    summary("Quiz marks", QUIZ_MARKS)

    print("\n=== 2. Dot product, covariance, correlation ===")
    a, b = [1, 2, 3], [4, 5, 6]
    print(f"  dot({a}, {b})       = {dot(a, b)}")
    print(f"  dot(hours, marks)          = {dot(STUDY_HOURS, QUIZ_MARKS):.1f}")
    print(f"  population covariance      = {covariance(STUDY_HOURS, QUIZ_MARKS):.4f}")
    print(f"  sample covariance          = {covariance(STUDY_HOURS, QUIZ_MARKS, True):.4f}")
    print(f"  Pearson correlation        = {show_r(correlation(STUDY_HOURS, QUIZ_MARKS))}")

    print("\n=== 3. Outlier test (5.0 -> 25.0) ===")
    outlier = STUDY_HOURS[:-1] + [25.0]
    summary("Hours with outlier", outlier)
    print(f"  correlation with marks     = {show_r(correlation(outlier, QUIZ_MARKS))}")

    print("\n=== 4. Constant vector test ===")
    constant = [5] * 8
    summary("Constant hours", constant)
    print(f"  correlation with marks     = {show_r(correlation(constant, QUIZ_MARKS))}")

    print("\n=== 5. Gradient descent: marks = w*hours + b (100 iterations) ===")
    plt.figure(figsize=(8, 5))
    for rate, style in ((0.01, "-"), (0.1, "--")):
        w, bias, losses = gradient_descent(STUDY_HOURS, QUIZ_MARKS, rate)
        print(f"\n  learning rate {rate}")
        for i in (0, 1, 5, 10, 50, 100):
            print(f"    iteration {i:3d}: loss = {losses[i]:.6g}")
        print(f"    final w = {w:.6g}, b = {bias:.6g}")
        plt.plot(losses, style, label=f"learning rate {rate}")

    # Exact least-squares answer, to judge how close gradient descent got
    w_best = covariance(STUDY_HOURS, QUIZ_MARKS) / variance(STUDY_HOURS)
    b_best = mean(QUIZ_MARKS) - w_best * mean(STUDY_HOURS)
    best = mean([(w_best * h + b_best - m) ** 2 for h, m in zip(STUDY_HOURS, QUIZ_MARKS)])
    print(f"\n  exact least squares: w = {w_best:.4f}, b = {b_best:.4f}, loss = {best:.4f}")

    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (log scale)")
    plt.title("Loss against iteration")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "loss_vs_iteration.png", dpi=150)
    print("\nPlot saved to outputs/loss_vs_iteration.png")


if __name__ == "__main__":
    main()
