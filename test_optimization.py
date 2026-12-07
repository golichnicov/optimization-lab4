import numpy as np

from discrete_opt import (
    Item,
    brute_force_knapsack,
    dp_memo_knapsack,
    greedy_knapsack,
)
from continuous_opt import (
    genetic_algorithm,
    rastrigin,
    simulated_annealing,
)


def test_dp_matches_brute_force():
    rng = np.random.default_rng(123)
    items = [
        Item(
            f"I{i}",
            int(rng.integers(5, 80)),
            int(rng.integers(3, 30)),
        )
        for i in range(12)
    ]

    for capacity in [30, 60, 100]:
        value_bf, _ = brute_force_knapsack(items, capacity)
        value_dp, taken_dp = dp_memo_knapsack(items, capacity)
        assert value_dp == value_bf
        assert sum(item.weight for item in taken_dp) <= capacity


def test_greedy_suboptimal_vs_dp():
    items = [
        Item("A", value=60, weight=10),
        Item("B", value=100, weight=20),
        Item("C", value=120, weight=30),
    ]

    value_greedy, _ = greedy_knapsack(
        items,
        max_weight=50,
        key_fn=lambda item: item.density,
    )
    value_dp, _ = dp_memo_knapsack(items, max_weight=50)

    assert value_greedy == 160
    assert value_dp == 220


def test_simulated_annealing_convergence():
    result = simulated_annealing(rastrigin, n_iter=2000, seed=42)
    assert result["best_f"] < 1.0


def test_genetic_algorithm_convergence():
    result = genetic_algorithm(
        rastrigin,
        pop_size=40,
        n_gen=50,
        seed=42,
    )
    assert result["best_f"] < 0.2


def test_stochastic_reproducibility():
    result_1 = genetic_algorithm(
        rastrigin,
        pop_size=20,
        n_gen=20,
        seed=99,
    )
    result_2 = genetic_algorithm(
        rastrigin,
        pop_size=20,
        n_gen=20,
        seed=99,
    )

    assert result_1["best_f"] == result_2["best_f"]
    assert np.array_equal(result_1["best_x"], result_2["best_x"])
