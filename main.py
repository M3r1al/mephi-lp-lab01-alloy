"""ЛР 1. Минимальная стоимость шихты заданного состава."""
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from common import (LP_OPTIONS, SEED, TOL, ensure, launch, optimal, pyplot, save_csv, save_json)
from report import write_reports


def generate():
    rng = np.random.default_rng(SEED)
    names = ["Возвратный лом", "Первичный алюминий", "Силумин", "Лигатура Al–Mg",
             "Лигатура Al–Mn", "Сортированный лом"]
    # Состав поставок в массовых процентах. Остальное условно считаем алюминием.
    chemistry = [[5, .25, 1.5, .16], [.2, .03, .07, .03], [13, .32, .36, .12],
                 [1.1, 8, .18, .05], [.7, .14, .25, 7], [7, .6, .52, .32]]
    price = np.array([118, 206, 178, 242, 252, 157]) + rng.integers(-4, 5, 6)
    return {"seed": SEED, "mass_t": 100, "elements": ["Si", "Mg", "Fe", "Mn"],
            "signs": [">=", ">=", "<=", ">="], "limits_pct": [7.2, .48, .75, .32],
            "items": [{"name": n, "price_k_rub_t": int(p), "stock_t": s, "pct": a}
                      for n, p, s, a in zip(names, price, [50, 60, 65, 12, 12, 28], chemistry)],
            "shortage_item": 5, "shortage_factor": .8, "stress_fe_limit_pct": .44}


def model(data):
    items = data["items"]
    costs = np.array([i["price_k_rub_t"] for i in items])
    stock = np.array([i["stock_t"] for i in items], dtype=float)
    pct = np.array([i["pct"] for i in items]).T
    limits = np.array(data["limits_pct"], dtype=float)
    signs = np.array([-1 if s == ">=" else 1 for s in data["signs"]])
    return costs, stock, pct, limits, signs


def solve(costs, stock, pct, limits, signs, mass, method="highs-ds", display=True):
    return linprog(costs, A_ub=signs[:, None] * pct, b_ub=signs * limits * mass,
                   A_eq=np.ones((1, len(costs))), b_eq=[mass],
                   bounds=list(zip(np.zeros(len(stock)), stock)), method=method,
                   options={**LP_OPTIONS, "disp": display})


def verify(data, x, stock, limits, objective):
    # Пересчёт по записям о партиях, вне матрицы ограничений решателя.
    spec = np.array([i["pct"] for i in data["items"]])
    kg = x @ spec * 10  # 1% от тонны = 10 кг
    target_kg = data["mass_t"] * limits * 10
    residual = np.where(np.array(data["signs"]) == ">=", target_kg - kg, kg - target_kg)
    cost = sum(i["price_k_rub_t"] * amount for i, amount in zip(data["items"], x))
    checks = {"mass_error_t": float(abs(sum(x) - data["mass_t"])),
              "negative_t": float(max(0, -min(x))), "over_stock_t": float(max(0, max(x-stock))),
              "max_spec_violation_kg": float(max(0, max(residual))),
              "content_kg": dict(zip(data["elements"], kg.tolist())),
              "cost_k_rub": float(cost), "objective_error_k_rub": float(abs(cost-objective))}
    ensure(max(checks[k] for k in ("mass_error_t", "negative_t", "over_stock_t",
               "max_spec_violation_kg", "objective_error_k_rub")) <= TOL, "Ошибка проверки смеси")
    return checks


def benchmark(out):
    # Увеличиваем число партий и число проверяемых показателей.
    rng = np.random.default_rng(SEED)
    rows = []
    for n in range(20, 201, 20):
        m = n // 4
        pct = rng.uniform(.1, 10, (m, n))
        feasible = rng.uniform(.3, 1.3, n)
        mass = feasible.sum()
        signs = np.where(np.arange(m) % 2, 1, -1)
        limits = pct @ feasible / mass + signs * .08
        stock = feasible * rng.uniform(1.2, 3.2, n)
        costs = rng.uniform(90, 230, n)
        values = []
        for method in ["highs-ds", "highs-ipm"]:
            print(f"Бенчмарк n={n}, m={m}, {method} (контрольный запуск)", flush=True)
            result = optimal(solve(costs, stock, pct, limits, signs, mass, method))
            times = []
            for _ in range(5):
                start = perf_counter()
                rep = optimal(solve(costs, stock, pct, limits, signs, mass, method, False))
                times.append(1000 * (perf_counter()-start))
            values.append(result.fun)
            rows.append(dict(n=n, m=m, method=method, median_ms=float(np.median(times)),
                             iterations=result.nit, crossover_pushes=result.crossover_nit,
                             objective=rep.fun))
        ensure(abs(values[0]-values[1]) <= 1e-7 * max(1, abs(values[0])), "Разные цели методов")
    save_csv(out / "benchmark.csv", rows)
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for method, name, color in [("highs-ds", "Двойственный симплекс", "#17658a"),
                                ("highs-ipm", "Внутренняя точка", "#b65127")]:
        rr = [r for r in rows if r["method"] == method]
        for ax, col, label in zip(axes, ["median_ms", "iterations"], ["Медиана, мс", "Итерации метода"]):
            ax.plot([r["n"] for r in rr], [r[col] for r in rr], "o-", color=color, label=name)
            ax.set(xlabel="Число партий", ylabel=label)
            ax.grid(alpha=.22)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "benchmark.png")
    plt.close(fig)
    return rows


def experiments(data, out):
    costs, stock, pct, limits, signs = model(data)
    mass, idx = data["mass_t"], data["shortage_item"]
    limited = stock.copy()
    limited[idx] *= data["shortage_factor"]
    stress_limits = limits.copy()
    fe = data["elements"].index("Fe")
    stress_limits[fe] = data["stress_fe_limit_pct"]
    cases = [("Базовый", stock, limits), ("Дефицитный", limited, limits),
             ("Стрессовый", limited, stress_limits)]
    results, solutions, scenarios, checks, prices = [], [], [], {}, []
    for name, available, norms in cases:
        print(f"Сценарий {name}", flush=True)
        result = optimal(solve(costs, available, pct, norms, signs, mass))
        results.append(result)
        checks[name] = verify(data, result.x, available, norms, result.fun)
        scenarios.append(dict(scenario=name, status="optimal", stock_t=available[idx],
                              fe_max_pct=norms[fe], cost_k_rub=result.fun))
        for i, item in enumerate(data["items"]):
            solutions.append(dict(scenario=name, item=item["name"], amount_t=result.x[i],
                                  stock_t=available[i], cost_k_rub=result.x[i]*costs[i]))
        prices.append(dict(scenario=name, constraint="Масса партии", unit="т при фиксированных RHS состава",
                           slack=0., marginal=result.eqlin.marginals[0]))
        for i, el in enumerate(data["elements"]):
            prices.append(dict(scenario=name, constraint=el, unit="процентный пункт",
                               slack=result.ineqlin.residual[i]/mass,
                               marginal=result.ineqlin.marginals[i]*signs[i]*mass))
        for i, item in enumerate(data["items"]):
            prices.append(dict(scenario=name, constraint="Запас: "+item["name"], unit="т",
                               slack=available[i]-result.x[i], marginal=result.upper.marginals[i]))
            prices.append(dict(scenario=name, constraint="Нижняя граница: "+item["name"], unit="т",
                               slack=result.x[i], marginal=result.lower.marginals[i]))
    base = results[0]
    shadow = base.upper.marginals[idx]
    for row in scenarios:
        row["prediction_change_k_rub"] = (shadow*(row["stock_t"]-stock[idx]) +
                 base.ineqlin.marginals[fe]*signs[fe]*mass*(row["fe_max_pct"]-limits[fe]))
        row["actual_change_k_rub"] = row["cost_k_rub"]-base.fun
    save_csv(out/"solution.csv", solutions)
    save_csv(out/"scenarios.csv", scenarios)
    save_csv(out/"shadow_prices.csv", prices)
    save_json(out/"check.json", checks)
    rows = benchmark(out)
    write_reports(data, out, results, scenarios, prices, checks, rows)


if __name__ == "__main__":
    launch(__file__, generate, experiments)
