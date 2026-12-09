import argparse
from decimal import Decimal, localcontext
import json
from math import ceil, isfinite, nextafter, sqrt
from pathlib import Path


GOLD = (sqrt(5) - 1) / 2
C = 0.37
R = 0.4
DEFAULT_INTERVAL = (-2.0, 2.0)
GRID_LIMIT = 100_000
METHOD_NAMES = {
    "grid": "Сетка",
    "dichotomy": "Дихотомия",
    "golden": "Золотое сечение",
    "fibonacci": "Фибоначчи",
    "brent": "Брент",
}


def f3(x):
    return (x - C) ** 2


def f5(x):
    return (x - C) ** 4


FUNCTIONS = {
    "f0": (lambda x: 1.0, 1.0, DEFAULT_INTERVAL),
    "f1": (lambda x: x, -2.0, (-2.0, -2.0)),
    "f2": (lambda x: -x, -2.0, (2.0, 2.0)),
    "f3": (f3, 0.0, (C, C)),
    "f4": (lambda x: abs(x - C), 0.0, (C, C)),
    "f5": (f5, 0.0, (C, C)),
    "f6": (lambda x: max(abs(x - C) - R, 0.0) ** 2, 0.0, (C - R, C + R)),
    "edge": (lambda x: (x - 2) ** 2, 0.0, (2.0, 2.0)),
    "g": (lambda x: min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15),
          0.0, (1.2, 1.2)),
}


class Search:
    def __init__(self, function, a, b, epsilon, budget):
        if not a < b or (epsilon is None and budget is None):
            raise ValueError("Нужны a < b и точность или бюджет")
        if epsilon is not None and epsilon <= 0:
            raise ValueError("Точность должна быть положительной")
        if budget is not None and budget < 3:
            raise ValueError("Бюджет должен быть не меньше 3")
        self.function = function
        self.start = (a, b)
        self.a, self.b = a, b
        self.epsilon, self.budget = epsilon, budget
        self.values = {}
        self.history = []
        self.evaluate(a)
        self.evaluate(b)
        self.record()

    @property
    def length(self):
        return self.b - self.a

    @property
    def middle(self):
        return self.a + self.length / 2

    def evaluate(self, x):
        if x not in self.values:
            self.values[x] = self.function(x)
        return self.values[x]

    def can_try(self, *points):
        if self.budget is None:
            return True
        new_points = set(points) - self.values.keys()
        return len(self.values) + len(new_points) + 1 <= self.budget

    def done(self):
        return self.epsilon is not None and self.length <= 2 * self.epsilon

    def record(self, c=None, d=None, fc=None, fd=None, step=None):
        self.history.append({
            "k": len(self.history), "a": self.a, "b": self.b,
            "c": c, "d": d, "fc": fc, "fd": fd, "step": step,
        })

    def compare(self, c, d, step):
        fc, fd = self.evaluate(c), self.evaluate(d)
        keep_left = fc <= fd
        if keep_left:
            self.b = d
        else:
            self.a = c
        self.record(c, d, fc, fd, step)
        return keep_left

    def result(self, reason, **details):
        x = self.middle
        fx = self.evaluate(x)
        return {
            "nf": len(self.values), "iterations": len(self.history) - 1,
            "interval": (self.a, self.b), "length": self.length,
            "x": x, "fx": fx, "reason": reason, "history": self.history,
            **details,
        }


def grid_search(function, a, b, epsilon, budget):
    required_nodes = ceil((b - a) / epsilon) + 1 if epsilon is not None else None
    node_count = required_nodes if budget is None else budget - 1
    if node_count + 1 > GRID_LIMIT:
        return {
            "nf": 0, "iterations": 0, "interval": None, "length": None,
            "x": None, "fx": None, "reason": "limit", "history": [],
            "required_nodes": node_count,
        }
    search = Search(function, a, b, epsilon, budget)
    step = (b - a) / (node_count - 1)
    nodes = [a] + [a + i * step for i in range(1, node_count - 1)] + [b]
    if len(set(nodes)) != node_count:
        return search.result("rounding", required_nodes=required_nodes)
    best = min(range(node_count), key=lambda i: search.evaluate(nodes[i]))
    search.a = nodes[max(0, best - 1)]
    search.b = nodes[min(node_count - 1, best + 1)]
    search.record(search.a, search.b, search.evaluate(search.a),
                  search.evaluate(search.b), "grid")
    if search.done():
        reason = "length"
    elif budget is not None:
        reason = "budget"
    else:
        reason = "rounding"
    return search.result(reason, required_nodes=required_nodes, grid_nodes=node_count,
                         grid_best=nodes[best],
                         grid_trials=[(x, search.values[x]) for x in nodes])


def dichotomy(search, delta):
    while not search.done():
        c = search.middle - delta / 2
        d = search.middle + delta / 2
        if not search.a < c < d < search.b:
            return search.result("rounding", delta=delta)
        if not search.can_try(c, d):
            return search.result("budget", delta=delta)
        search.compare(c, d, "dichotomy")
    return search.result("length", delta=delta)


def golden(search):
    c = search.b - GOLD * search.length
    d = search.a + GOLD * search.length
    while not search.done():
        if not search.a < c < d < search.b:
            return search.result("rounding")
        if not search.can_try(c, d):
            return search.result("budget")
        if search.compare(c, d, "golden"):
            d = c
            c = search.b - GOLD * search.length
        else:
            c = d
            d = search.a + GOLD * search.length
    return search.result("length")


def fibonacci(search, delta):
    numbers = [0, 1, 1, 2, 3]
    if search.budget is None:
        while search.length / numbers[-1] + delta > 2 * search.epsilon:
            numbers.append(numbers[-2] + numbers[-1])
    else:
        target_index = search.budget - 2
        if target_index < 4:
            return search.result("length" if search.done() else "budget", delta=delta)
        while len(numbers) <= target_index:
            numbers.append(numbers[-2] + numbers[-1])

    m = len(numbers) - 1
    if search.budget is not None:
        delta = min(delta, search.length / (100 * numbers[m]))
    details = {"fib_index": m, "delta": delta, "fib_bound": search.length / numbers[m] + delta}
    c = search.a + numbers[m - 2] / numbers[m] * search.length
    d = search.a + numbers[m - 1] / numbers[m] * search.length

    while m > 3 and not search.done():
        if not search.a < c < d < search.b:
            return search.result("rounding", **details)
        if not search.can_try(c, d):
            return search.result("budget", **details)
        keep_left = search.compare(c, d, "fibonacci")
        m -= 1
        if keep_left:
            d = c
            c = search.a + numbers[m - 2] / numbers[m] * search.length
            middle = d
        else:
            c = d
            d = search.a + numbers[m - 1] / numbers[m] * search.length
            middle = c

    if search.done():
        return search.result("length", **details)
    c = middle
    d = max(c + delta, nextafter(c, search.b))
    if not search.a < c < d < search.b:
        return search.result("rounding", **details)
    if not search.can_try(c, d):
        return search.result("budget", **details)
    search.compare(c, d, "fibonacci_last")
    reason = "length" if search.done() else "budget" if search.budget is not None else "rounding"
    return search.result(reason, **details)


def parabola_vertex(x, fx, w, fw, v, fv):
    if len({x, w, v}) < 3:
        return None
    u, t = w - x, v - x
    slope_w = (fw - fx) / u
    slope_v = (fv - fx) / t
    quadratic = (slope_v - slope_w) / (t - u)
    if quadratic <= 0 or not isfinite(quadratic):
        return None
    linear = slope_w - quadratic * u
    vertex = x - (linear / quadratic) / 2
    return vertex if isfinite(vertex) else None


def brent(search):
    if search.done():
        return search.result("length")
    x = search.a + (1 - GOLD) * search.length
    if not search.a < x < search.b:
        return search.result("rounding")
    if not search.can_try(x):
        return search.result("budget")
    fx = search.evaluate(x)
    w = v = x
    fw = fv = fx
    previous_step = search.length
    margin = search.epsilon / 4

    while not search.done():
        trial = parabola_vertex(x, fx, w, fw, v, fv)
        if (trial is not None
                and search.a + margin <= min(trial, x)
                and max(trial, x) <= search.b - margin
                and margin <= abs(trial - x) <= previous_step / 2):
            step = "parabolic"
        else:
            bound = search.b if x < search.middle else search.a
            trial = x + (1 - GOLD) * (bound - x)
            step = "golden"
        c, d = sorted((trial, x))
        if not search.a < c < d < search.b:
            return search.result("rounding")
        if not search.can_try(trial):
            return search.result("budget")
        previous_step = abs(trial - x)
        keep_left = search.compare(c, d, step)
        ft = search.values[trial]
        if (keep_left and trial == c) or (not keep_left and trial == d):
            v, fv = w, fw
            w, fw = x, fx
            x, fx = trial, ft
        elif w == x or ft <= fw:
            v, fv = w, fw
            w, fw = trial, ft
        elif v == x or v == w or ft <= fv:
            v, fv = trial, ft
    return search.result("length")


def run(function_name, method, epsilon=None, budget=None,
        bounds=DEFAULT_INTERVAL, scale=None):
    function, minimum_value, (left_min, right_min) = FUNCTIONS[function_name]
    evaluated = function
    if scale is not None:
        factor, shift = scale
        evaluated = lambda x: factor * function(x) + shift

    if method == "grid":
        result = grid_search(evaluated, *bounds, epsilon, budget)
    else:
        search = Search(evaluated, *bounds, epsilon, budget)
        delta = epsilon / 2 if epsilon is not None else 1e-6
        if method == "dichotomy":
            result = dichotomy(search, delta)
        elif method == "fibonacci":
            result = fibonacci(search, delta)
        elif method == "golden":
            result = golden(search)
        elif method == "brent":
            result = brent(search)
        else:
            raise ValueError(f"Неизвестный метод {method}")

    x = result["x"]
    first_loss = next((row for row in result["history"]
                       if row["b"] < left_min or row["a"] > right_min), None)
    result.update(function=function_name, method=method, epsilon=epsilon, budget=budget,
                  start=bounds, first_loss=first_loss,
                  ex=max(left_min - x, x - right_min, 0.0) if x is not None else None,
                  ef=function(x) - minimum_value if x is not None else None)
    return result


def comparison(left, right):
    return (left > right) - (left < right)


def scale_details(result, baseline, factor, shift):
    power = 2 if result["function"] == "f3" else 4
    first_change = None
    first_decision_change = None
    with localcontext() as context:
        context.prec = 80
        for row in result["history"][1:]:
            c = Decimal.from_float(row["c"]) - Decimal("0.37")
            d = Decimal.from_float(row["d"]) - Decimal("0.37")
            exact_c = Decimal(str(factor)) * c ** power + Decimal(str(shift))
            exact_d = Decimal(str(factor)) * d ** power + Decimal(str(shift))
            exact_sign = comparison(exact_c, exact_d)
            float_sign = comparison(row["fc"], row["fd"])
            change = {**row, "exact_sign": exact_sign, "float_sign": float_sign,
                      "exact_c": str(exact_c), "exact_d": str(exact_d)}
            if first_change is None and float_sign != exact_sign:
                first_change = change
            if first_decision_change is None and (float_sign <= 0) != (exact_sign <= 0):
                first_decision_change = change
    result.update(factor=factor, shift=shift, first_change=first_change,
                  first_decision_change=first_decision_change,
                  x_diff=result["x"] - baseline["x"],
                  shifted_ef=result["fx"] - shift)
    return result


def experiments():
    methods = ("grid", "dichotomy", "golden", "fibonacci")
    accuracy = [run(f"f{i}", method, epsilon=epsilon)
                for i in range(1, 7) for method in methods
                for epsilon in (1e-2, 1e-4, 1e-6)]
    special = [run(name, method, epsilon=1e-4)
               for name in ("f0", "edge") for method in methods]
    budget = [run(name, method, budget=n) for name in ("f3", "f6")
              for method in methods for n in (10, 20, 40)]
    shrinkage = [run("f3", method, epsilon=1e-6) for method in methods[1:]]
    for row in shrinkage:
        lengths = [step["b"] - step["a"] for step in row["history"]]
        row["lengths"] = lengths
        row["ratios"] = [after / before for before, after in zip(lengths, lengths[1:])]
    nonunimodal = [run("g", method, epsilon=1e-4, bounds=bounds)
                   for bounds in (DEFAULT_INTERVAL, (0.5, 2.0)) for method in methods]
    scaling = []
    for name in ("f3", "f5"):
        baseline = run(name, "golden", epsilon=1e-6)
        for factor in (1e-12, 1.0, 1e12):
            for shift in (0.0, 1e16):
                result = run(name, "golden", epsilon=1e-6, scale=(factor, shift))
                scaling.append(scale_details(result, baseline, factor, shift))
    brent_results = [run(name, method, epsilon=epsilon)
                     for name in ("f3", "f4", "f5") for epsilon in (1e-4, 1e-6)
                     for method in ("golden", "brent")]
    return dict(accuracy=accuracy, special=special, budget=budget, shrinkage=shrinkage,
                nonunimodal=nonunimodal, scaling=scaling, brent=brent_results)


def save_figure(plt, figure, directory, filename):
    figure.savefig(directory / filename, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_shrinkage(plt, results, directory):
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    for row in results["shrinkage"]:
        label = METHOD_NAMES[row["method"]]
        left.semilogy(range(len(row["lengths"])), row["lengths"], "o-", ms=2, label=label)
        right.plot(range(len(row["ratios"])), row["ratios"], "o-", ms=3, label=label)
    left.set(xlabel="Номер интервала k", ylabel="$L_k$")
    right.set(xlabel="Номер шага k", ylabel="$L_{k+1}/L_k$")
    left.legend(fontsize=8)
    right.legend(fontsize=8)
    save_figure(plt, figure, directory, "shrinkage.png")


def plot_accuracy(plt, results, directory):
    figure, axes = plt.subplots(2, 3, figsize=(9, 5), layout="constrained")
    for i, axis in enumerate(axes.flat, 1):
        for method in list(METHOD_NAMES)[:4]:
            rows = [r for r in results["accuracy"]
                    if r["function"] == f"f{i}" and r["method"] == method and r["nf"]]
            axis.loglog([r["epsilon"] for r in rows], [r["nf"] for r in rows],
                        "o-", ms=3, label=METHOD_NAMES[method])
        axis.set(title=f"$f_{i}$", xlabel="$\\varepsilon_x$", ylabel="$N_f$")
        axis.invert_xaxis()
    axes[0, 0].legend(fontsize=7)
    save_figure(plt, figure, directory, "accuracy.png")


def plot_budget(plt, results, directory):
    figure, axes = plt.subplots(2, 3, figsize=(9, 5), layout="constrained")
    metrics = (("length", "$L_k$"), ("ex", "$E_x$"), ("ef", "$E_f$"))
    for name, row_axes in zip(("f3", "f6"), axes):
        for axis, (key, label) in zip(row_axes, metrics):
            for method in list(METHOD_NAMES)[:4]:
                rows = [r for r in results["budget"]
                        if r["function"] == name and r["method"] == method]
                axis.plot([r["nf"] for r in rows], [r[key] for r in rows],
                          "o-", ms=3, label=METHOD_NAMES[method])
            axis.set(xlabel="$N_f$", ylabel=label, title=f"$f_{name[-1]}$")
            if key == "length":
                axis.set_yscale("log")
            else:
                axis.set_yscale("symlog", linthresh=1e-8)
    axes[0, 0].legend(fontsize=7)
    save_figure(plt, figure, directory, "budget.png")


def plot_nonunimodal(plt, results, directory):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.15), layout="constrained")
    for axis, (a, b) in zip(axes, (DEFAULT_INTERVAL, (0.5, 2.0))):
        x = [a + (b - a) * i / 600 for i in range(601)]
        axis.plot(x, [FUNCTIONS["g"][0](point) for point in x])
        axis.scatter([1.2], [0], color="tab:red", label="Глобальный минимум", zorder=3)
        if a < 0:
            axis.scatter([-0.8], [0.15], color="tab:orange", label="Локальный минимум", zorder=3)
        axis.set(xlabel="x", ylabel="g(x)", title=f"[{a:g}; {b:g}]")
        axis.legend(fontsize=8)
    save_figure(plt, figure, directory, "nonunimodal.png")

    figure, axes = plt.subplots(2, 3, figsize=(9, 5), layout="constrained")
    sequential = [r for r in results["nonunimodal"] if r["method"] != "grid"]
    for axis, row in zip(axes.flat, sequential):
        history = row["history"]
        axis.hlines([s["k"] for s in history], [s["a"] for s in history],
                    [s["b"] for s in history], color="tab:blue")
        axis.axvline(1.2, color="tab:red", linestyle="--", linewidth=1)
        a, b = row["start"]
        axis.set(xlabel="x", ylabel="k", xlim=(a, b),
                 title=f"{METHOD_NAMES[row['method']]} [{a:g}; {b:g}]")
        axis.invert_yaxis()
    save_figure(plt, figure, directory, "intervals.png")


def plot(results, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    plot_shrinkage(plt, results, directory)
    plot_accuracy(plt, results, directory)
    plot_budget(plt, results, directory)
    plot_nonunimodal(plt, results, directory)


def main():
    parser = argparse.ArgumentParser(description="Поиск минимума без производной")
    parser.add_argument("--output", type=Path, default=Path("lab2_results"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = experiments()
    (args.output / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    if not args.no_plots:
        plot(results, args.output)
    print(f"Выполнено {sum(map(len, results.values()))} запусков. Результаты: {args.output}")


if __name__ == "__main__":
    main()
