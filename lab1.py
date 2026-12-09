import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from math import log
from pathlib import Path
from statistics import median
from time import perf_counter


K = 500
LIMIT_SECONDS = 60


def power_naive(a, y, b):
    residue = 1
    for _ in range(y):
        residue = residue * a % b
    return residue


def count_naive(a: int, b: int, c: int) -> int:
    return sum(power_naive(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    residue = 1
    count = int(residue == c)
    for _ in range(1, b):
        residue = residue * a % b
        if residue == c:
            count += 1
    return count


def sparse_exponents(b):
    if b <= K:
        return range(b)
    return [i * (b - 1) // (K - 1) for i in range(K)]


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(power_naive(a, y, b) == c for y in sparse_exponents(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_exponents(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    exponents = set(sparse_exponents(b))
    residue = 1
    count = int(residue == c)
    for y in range(1, b):
        residue = residue * a % b
        if y in exponents and residue == c:
            count += 1
    return count


FULL_METHODS = {
    "naive": count_naive,
    "fastpow": count_fastpow,
    "iter": count_iter,
}
SPARSE_METHODS = {
    "naive": count_sp_naive,
    "fastpow": count_sp_fastpow,
    "iter": count_sp_iter,
}


def neighbors(a, b, c):
    yield "a_minus", ((a - 1) % b, b, c)
    yield "a_plus", ((a + 1) % b, b, c)
    if b > 2:
        yield "b_minus", (a % (b - 1), b - 1, c % (b - 1))
    yield "b_plus", (a, b + 1, c)
    yield "c_minus", (a, b, (c - 1) % b)
    yield "c_plus", (a, b, (c + 1) % b)


def relative_input(point, neighbor):
    return max(
        Fraction(abs(new - old), max(abs(old), 1))
        for old, new in zip(point, neighbor)
    )


def changes(point, count):
    n = count(*point)
    for change, neighbor in neighbors(*point):
        input_change = relative_input(point, neighbor)
        if input_change == 0:
            continue
        n_neighbor = count(*neighbor)
        sensitivity = Fraction(abs(n_neighbor - n), max(n, 1)) / input_change
        yield change, neighbor, n_neighbor, input_change, sensitivity


def kappa_row(point, count):
    change, neighbor, n_neighbor, step, sensitivity = max(
        changes(point, count), key=lambda item: item[-1]
    )
    a, b, c = point
    return {
        "a": a, "b": b, "c": c, "n": count(*point),
        "kappa": float(sensitivity), "kappa_fraction": str(sensitivity),
        "change": change, "neighbor": neighbor, "n_neighbor": n_neighbor,
        "input_change": float(step), "input_change_fraction": str(step),
    }


@cache
def residue_counts(a, b):
    counts = [0] * b
    residue = 1
    counts[residue] += 1
    for _ in range(1, b):
        residue = residue * a % b
        counts[residue] += 1
    return counts


def count_from_table(a, b, c):
    return residue_counts(a, b)[c]


def check_row(a, b, c, methods):
    answers = {name: count(a, b, c) for name, count in methods.items()}
    if len(set(answers.values())) != 1:
        raise RuntimeError(f"Методы дали разные ответы для {(a, b, c)}: {answers}")
    return {"a": a, "b": b, "c": c, **answers}


def full_checks():
    cases = [(2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 1),
             (0, 7, 0, 1), (0, 7, 1, 1)]
    rows = []
    for a, b, c, expected in cases:
        row = check_row(a, b, c, FULL_METHODS)
        row["expected"] = expected
        row["solutions"] = [y for y in range(b) if pow(a, y, b) == c]
        rows.append(row)
    return rows


def sparse_checks():
    cases = [(2, 1000, 1), (3, 1000, 7), (0, 1000, 0),
             (5, 10_000, 125), (499, 100_000, 1), (10, 100_000, 0)]
    return [check_row(*point, SPARSE_METHODS) for point in cases]


def measure(count, a, b, c):
    started = perf_counter()
    answer = count(a, b, c)
    first = perf_counter() - started
    if first >= 0.15:
        return answer, first
    repeats = max(1, min(3_000, int(0.015 / max(first, 1e-9))))
    samples = []
    for _ in range(3):
        started = perf_counter()
        for _ in range(repeats):
            count(a, b, c)
        samples.append((perf_counter() - started) / repeats)
    return answer, median(samples)


def log_slope(rows, method):
    x = [log(row["b"]) for row in rows]
    y = [log(row[method]) for row in rows]
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    covariance = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    variance = sum((xi - mean_x) ** 2 for xi in x)
    return covariance / variance


def full_benchmarks():
    rows = []
    for b in (100, 300, 1_000, 3_000, 10_000):
        row = {"b": b}
        answers = set()
        for name, count in FULL_METHODS.items():
            answer, elapsed = measure(count, 2, b, 1)
            answers.add(answer)
            row[name] = elapsed
        if len(answers) != 1:
            raise RuntimeError(f"Методы дали разные ответы для b={b}")
        rows.append(row)
    return rows


def sparse_benchmarks():
    rows = []
    anchors = {}
    for b in (10**3, 10**5, 10**7, 10**9, 10**12, 10**15):
        row = {"b": b}
        work = {"naive": sum(sparse_exponents(b)), "iter": b - 1}
        expected = count_sp_fastpow(2, b, 1)
        for name, count in SPARSE_METHODS.items():
            if name in anchors:
                anchor_b, anchor_work, anchor_seconds = anchors[name]
                estimate = anchor_seconds * work[name] / anchor_work
                if estimate > LIMIT_SECONDS:
                    row[name] = {
                        "seconds": estimate, "estimated": True, "anchor_b": anchor_b,
                    }
                    continue
            answer, elapsed = measure(count, 2, b, 1)
            if answer != expected:
                raise RuntimeError(f"Неверный результат {name} для b={b}")
            row[name] = {"seconds": elapsed, "estimated": False}
            if name in work:
                anchors[name] = (b, work[name], elapsed)
        rows.append(row)
    return rows


def perturbation_table():
    rows = []
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                row = {"a": a, "b": b, "c": c, "n": count_from_table(a, b, c)}
                row.update(
                    (change, count_from_table(*point)) for change, point in neighbors(a, b, c)
                )
                rows.append(row)
    return rows


def selected_kappa():
    points = [(2, 7, 3), (2, 7, 4), (3, 7, 1), (5, 7, 0), (2, 11, 1),
              (3, 11, 1), (5, 13, 1), (2, 17, 1), (3, 17, 6), (5, 17, 3)]
    return [kappa_row(point, count_from_table) for point in points]


def zero_examples():
    examples = []
    cases = [((2, 7, 3), "a_plus"), ((2, 7, 0), "b_plus"), ((5, 7, 0), "c_plus")]
    for point, direction in cases:
        for change, neighbor, n_neighbor, step, sensitivity in changes(point, count_from_table):
            if change == direction:
                examples.append({
                    "p": point, "neighbor": neighbor, "n": count_from_table(*point),
                    "n_neighbor": n_neighbor, "change": change, "input_change": float(step),
                    "input_change_fraction": str(step), "sensitivity": float(sensitivity),
                    "sensitivity_fraction": str(sensitivity),
                })
                break
    return examples


def survey():
    histogram = Counter()
    shares = []
    maximum = Fraction(-1)
    max_point = None
    stable = None
    for b in range(2, 51):
        changed = 0
        for a in range(b):
            for c in range(b):
                point = (a, b, c)
                histogram[count_from_table(*point)] += 1
                kappa = max(item[-1] for item in changes(point, count_from_table))
                if kappa > maximum:
                    maximum, max_point = kappa, point
                if kappa > 0:
                    changed += 1
                elif b >= 3 and stable is None:
                    stable = point
        shares.append({"b": b, "changed": changed, "total": b * b, "share": changed / (b * b)})
    return {
        "total": sum(histogram.values()), "zeros": histogram[0],
        "at_least_two": sum(n for value, n in histogram.items() if value >= 2),
        "maximum": kappa_row(max_point, count_from_table),
        "stable": kappa_row(stable, count_from_table),
        "histogram": dict(sorted(histogram.items())), "shares": shares,
    }


def sparse_kappa():
    rows = []
    for b in (10**6, 10**9, 10**12):
        point = (10, b, 1)
        row = kappa_row(point, count_sp_fastpow)
        row["neighbor_counts"] = {
            name: n_neighbor for name, _, n_neighbor, _, _ in changes(point, count_sp_fastpow)
        }
        rows.append(row)
    return rows


def collect_results():
    results = {"checks": full_checks(), "full_times": full_benchmarks()}
    full_times = results["full_times"]
    last = full_times[-1]
    results["full_slopes"] = {method: log_slope(full_times, method) for method in FULL_METHODS}
    results["full_ratio"] = last["naive"] / last["iter"]
    results["full_naive_100000"] = last["naive"] * (100_000 * 99_999) / (10_000 * 9_999)
    results["perturbations"] = perturbation_table()
    results["selected_kappa"] = selected_kappa()
    results["zero_examples"] = zero_examples()
    results["survey"] = survey()
    results["sparse_checks"] = sparse_checks()
    results["sparse_times"] = sparse_benchmarks()
    results["sparse_kappa"] = sparse_kappa()
    results["sparse_counterexample"] = [
        {"a": a, "b": 10**12, "c": 1, "n": count_sp_fastpow(a, 10**12, 1)}
        for a in (1, 2)
    ]
    return results


def draw_plots(results, directory):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    rows = results["full_times"]
    figure, axis = plt.subplots(figsize=(7.6, 3.65), layout="constrained")
    for method, marker, color in zip(FULL_METHODS, ("o", "s", "^"), ("#1565a8", "#b74d31", "#247456")):
        axis.loglog(
            [row["b"] for row in rows], [row[method] for row in rows],
            marker=marker, color=color, label=FULL_METHODS[method].__name__,
        )
    axis.set(xlabel="Модуль b", ylabel="Время, с")
    axis.grid(True, which="both", alpha=0.22)
    axis.legend()
    figure.savefig(directory / "full_times.png", dpi=180)
    plt.close(figure)

    histogram = results["survey"]["histogram"]
    values = sorted(int(value) for value in histogram)
    figure, axis = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    frequencies = [histogram.get(value, histogram.get(str(value))) for value in values]
    axis.bar(values, frequencies, color="#1565a8", width=0.76)
    axis.set(xlabel="Число решений N", ylabel="Число точек", yscale="log", xlim=(-1, 51))
    axis.grid(True, axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.savefig(directory / "histogram.png", dpi=180)
    plt.close(figure)

    shares = results["survey"]["shares"]
    figure, axis = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    axis.plot(
        [row["b"] for row in shares], [100 * row["share"] for row in shares],
        marker="o", markersize=3, color="#247456",
    )
    axis.set(xlabel="Модуль b", ylabel="Доля точек с изменением N, %", ylim=(0, 105))
    axis.grid(True, alpha=0.25)
    figure.savefig(directory / "changed_share.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Эксперименты лабораторной работы 1")
    parser.add_argument("--output-dir", type=Path, default=Path("lab1_results"))
    parser.add_argument("--no-plots", action="store_true", help="Вычислить результаты без графиков")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = collect_results()
    with (args.output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    rows = results["perturbations"]
    fields = ["a", "b", "c", "n", "a_minus", "a_plus", "b_minus", "b_plus", "c_minus", "c_plus"]
    with (args.output_dir / "perturbations.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    if not args.no_plots:
        draw_plots(results, args.output_dir)
    print(f"Результаты сохранены в {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
