import time

import click
import matplotlib.pyplot as plt
import numpy as np

from discrete_opt import (
    Item,
    brute_force_knapsack,
    dp_memo_knapsack,
    greedy_knapsack,
)
from continuous_opt import genetic_algorithm, rastrigin, simulated_annealing


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
    }
)


def generate_items(n: int, seed: int = 42):
    """Создает воспроизводимый набор предметов."""
    rng = np.random.default_rng(seed)
    return [
        Item(
            f"Item_{i}",
            int(rng.integers(10, 100)),
            int(rng.integers(5, 50)),
        )
        for i in range(n)
    ]


@click.group()
def cli():
    """Инструменты для исследования алгоритмов оптимизации."""
    pass


@cli.command()
@click.option("--save-plots/--no-plots", default=True, help="Сохранять графики.")
def knapsack(save_plots: bool):
    """Сравнить алгоритмы решения задачи о рюкзаке 0/1."""
    items = generate_items(18, seed=42)
    capacities = [50, 100, 150, 200]
    results = {}

    for capacity in capacities:
        value_bf, _ = brute_force_knapsack(items, capacity)
        value_dp, _ = dp_memo_knapsack(items, capacity)
        value_greedy_value, _ = greedy_knapsack(
            items, capacity, lambda item: item.value
        )
        value_greedy_weight, _ = greedy_knapsack(
            items, capacity, lambda item: 1.0 / item.weight
        )
        value_greedy_density, _ = greedy_knapsack(
            items, capacity, lambda item: item.density
        )

        results[capacity] = {
            "BF": value_bf,
            "DP": value_dp,
            "G_val": value_greedy_value,
            "G_wt": value_greedy_weight,
            "G_dens": value_greedy_density,
        }
        click.echo(
            f"W={capacity}: DP/BF={value_dp}/{value_bf}, "
            f"Greedy(dens)={value_greedy_density}, "
            f"Greedy(val)={value_greedy_value}, "
            f"Greedy(wt)={value_greedy_weight}"
        )

    n_values = [6, 8, 10, 12, 14, 16, 18, 20]
    time_brute_force, time_dp, time_greedy = [], [], []

    for n in n_values:
        sub_items = generate_items(n, seed=10)
        capacity = n * 12

        start = time.perf_counter()
        brute_force_knapsack(sub_items, capacity)
        time_brute_force.append(time.perf_counter() - start)

        start = time.perf_counter()
        dp_memo_knapsack(sub_items, capacity)
        time_dp.append(time.perf_counter() - start)

        start = time.perf_counter()
        greedy_knapsack(sub_items, capacity, lambda item: item.density)
        time_greedy.append(time.perf_counter() - start)

    if not save_plots:
        return

    methods = ["DP", "G_dens", "G_val", "G_wt"]
    labels = [
        "ДП (оптимум)",
        "Жадный (плотность)",
        "Жадный (ценность)",
        "Жадный (вес)",
    ]
    x_positions = np.arange(len(capacities))
    width = 0.18

    plt.figure(figsize=(10, 5.5))
    for index, (method, label) in enumerate(zip(methods, labels)):
        values = [results[capacity][method] for capacity in capacities]
        plt.bar(
            x_positions + index * width,
            values,
            width=width,
            label=label,
        )
    plt.xticks(
        x_positions + 1.5 * width,
        [f"W = {capacity}" for capacity in capacities],
    )
    plt.ylabel("Суммарная ценность")
    plt.title("Сравнение методов на задаче 0/1 о рюкзаке (n = 18)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig1_knapsack_methods.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9.5, 5.5))
    plt.plot(
        n_values,
        time_brute_force,
        "o-",
        color="#e74c3c",
        linewidth=2,
        label="Полный перебор O(2^n)",
    )
    plt.plot(
        n_values,
        time_dp,
        "s-",
        color="#2980b9",
        linewidth=2,
        label="ДП с мемоизацией",
    )
    plt.plot(
        n_values,
        time_greedy,
        "^-",
        color="#27ae60",
        linewidth=2,
        label="Жадный алгоритм O(n log n)",
    )
    plt.yscale("log")
    plt.xlabel("Число предметов n")
    plt.ylabel("Время выполнения, с (лог. шкала)")
    plt.title("Масштабируемость алгоритмов дискретной оптимизации")
    plt.grid(True, which="both", linestyle="--", alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig2_knapsack_scaling.png", dpi=300)
    plt.close()


@cli.command()
@click.option("--runs", default=30, show_default=True, type=click.IntRange(min=1))
@click.option("--save-plots/--no-plots", default=True, help="Сохранять графики.")
def continuous(runs: int, save_plots: bool):
    """Сравнить стохастические методы на функции Растригина."""
    sa_bests, ga_bests = [], []
    sa_curves, ga_curves = [], []

    for run in range(runs):
        result_sa = simulated_annealing(rastrigin, n_iter=2000, seed=run)
        result_ga = genetic_algorithm(
            rastrigin,
            pop_size=40,
            n_gen=50,
            seed=run,
        )
        sa_bests.append(result_sa["best_f"])
        ga_bests.append(result_ga["best_f"])
        sa_curves.append(result_sa["best_history"])
        ga_curves.append(result_ga["best_history"])

    click.echo(
        f"SA ({runs} runs): median f* = {np.median(sa_bests):.4f}, "
        f"success (<1.0) = {np.mean(np.array(sa_bests) < 1.0) * 100:.1f}%"
    )
    click.echo(
        f"GA ({runs} runs): median f* = {np.median(ga_bests):.4f}, "
        f"success (<1.0) = {np.mean(np.array(ga_bests) < 1.0) * 100:.1f}%"
    )

    if not save_plots:
        return

    grid = np.linspace(-5.12, 5.12, 250)
    x_grid, y_grid = np.meshgrid(grid, grid)
    z_grid = (
        20.0
        + (x_grid**2 - 10.0 * np.cos(2.0 * np.pi * x_grid))
        + (y_grid**2 - 10.0 * np.cos(2.0 * np.pi * y_grid))
    )

    demo_sa = simulated_annealing(
        rastrigin,
        n_iter=2000,
        start_pos=np.array([-4.1, 3.9]),
        seed=7,
    )
    demo_ga = genetic_algorithm(
        rastrigin,
        pop_size=40,
        n_gen=50,
        seed=7,
    )

    figure, (axis_1, axis_2) = plt.subplots(1, 2, figsize=(13, 5.5))
    contour = axis_1.contourf(
        x_grid, y_grid, z_grid, levels=30, cmap="viridis"
    )
    axis_1.plot(
        demo_sa["path"][:, 0],
        demo_sa["path"][:, 1],
        color="white",
        alpha=0.6,
        linewidth=0.8,
        label="Траектория отжига",
    )
    axis_1.scatter(
        [demo_sa["best_x"][0]],
        [demo_sa["best_x"][1]],
        color="#e74c3c",
        marker="*",
        s=180,
        zorder=5,
        label=f"Найденный min (f={demo_sa['best_f']:.3f})",
    )
    axis_1.set_title("Имитация отжига (Simulated Annealing)")
    axis_1.set_xlabel("x")
    axis_1.set_ylabel("y")
    axis_1.legend(loc="upper right", fontsize=8.5)

    axis_2.contourf(x_grid, y_grid, z_grid, levels=30, cmap="viridis")
    axis_2.scatter(
        demo_ga["init_pop"][:, 0],
        demo_ga["init_pop"][:, 1],
        color="#f39c12",
        alpha=0.7,
        s=25,
        label="Начальная популяция",
    )
    axis_2.scatter(
        demo_ga["final_pop"][:, 0],
        demo_ga["final_pop"][:, 1],
        color="white",
        edgecolors="black",
        s=45,
        label="Финальная популяция",
    )
    axis_2.scatter(
        [demo_ga["best_x"][0]],
        [demo_ga["best_x"][1]],
        color="#e74c3c",
        marker="*",
        s=180,
        zorder=5,
        label=f"Найденный min (f={demo_ga['best_f']:.3f})",
    )
    axis_2.set_title("Генетический алгоритм (Genetic Algorithm)")
    axis_2.set_xlabel("x")
    axis_2.legend(loc="upper right", fontsize=8.5)

    figure.colorbar(
        contour,
        ax=[axis_1, axis_2],
        shrink=0.85,
        label="f(x, y)",
    )
    plt.suptitle(
        "Глобальная оптимизация функции Растригина "
        "на области [-5.12, 5.12]^2",
        fontsize=13,
    )
    plt.savefig("fig3_rastrigin_opt.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    sa_matrix = np.array(sa_curves)
    ga_matrix = np.array(ga_curves)
    evaluations_sa = np.arange(sa_matrix.shape[1])
    evaluations_ga = np.arange(ga_matrix.shape[1]) * 40

    plt.figure(figsize=(9.5, 5.5))
    sa_median = np.median(sa_matrix, axis=0)
    sa_q25, sa_q75 = np.percentile(sa_matrix, [25, 75], axis=0)
    ga_median = np.median(ga_matrix, axis=0)
    ga_q25, ga_q75 = np.percentile(ga_matrix, [25, 75], axis=0)

    epsilon = 1e-12
    plt.plot(
        evaluations_sa,
        np.maximum(sa_median, epsilon),
        color="#e74c3c",
        linewidth=2,
        label="Имитация отжига (медиана)",
    )
    plt.fill_between(
        evaluations_sa,
        np.maximum(sa_q25, epsilon),
        np.maximum(sa_q75, epsilon),
        color="#e74c3c",
        alpha=0.2,
    )
    plt.plot(
        evaluations_ga,
        np.maximum(ga_median, epsilon),
        color="#2980b9",
        linewidth=2,
        label="Генетический алгоритм (медиана)",
    )
    plt.fill_between(
        evaluations_ga,
        np.maximum(ga_q25, epsilon),
        np.maximum(ga_q75, epsilon),
        color="#2980b9",
        alpha=0.2,
    )
    plt.yscale("log")
    plt.xlabel("Количество вычислений целевой функции")
    plt.ylabel("Лучшее значение f(x, y) (лог. шкала)")
    plt.title(
        f"Сходимость алгоритмов при равном бюджете ({runs} запусков)"
    )
    plt.grid(True, which="both", linestyle="--", alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig4_opt_convergence.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    cli()
