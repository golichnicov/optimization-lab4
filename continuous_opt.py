from typing import Callable, Dict, Optional, Tuple

import numpy as np


ObjectiveFunction = Callable[[np.ndarray], float]


def rastrigin(pos: np.ndarray) -> float:
    """Функция Растригина для двумерного вектора."""
    point = np.asarray(pos, dtype=float)
    if point.shape != (2,):
        raise ValueError("Функция Растригина ожидает двумерный вектор.")

    x, y = point
    return float(
        20.0
        + (x**2 - 10.0 * np.cos(2.0 * np.pi * x))
        + (y**2 - 10.0 * np.cos(2.0 * np.pi * y))
    )


def simulated_annealing(
    func: ObjectiveFunction,
    bounds: Tuple[float, float] = (-5.12, 5.12),
    n_iter: int = 2000,
    t_init: float = 20.0,
    alpha: float = 0.995,
    start_pos: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
) -> Dict:
    """Минимизирует функцию методом имитации отжига."""
    if bounds[0] >= bounds[1]:
        raise ValueError("Левая граница должна быть меньше правой.")
    if n_iter < 0:
        raise ValueError("Число итераций не может быть отрицательным.")
    if t_init <= 0:
        raise ValueError("Начальная температура должна быть положительной.")
    if not 0 < alpha <= 1:
        raise ValueError("Коэффициент охлаждения alpha должен быть в диапазоне (0, 1].")

    rng = np.random.default_rng(seed)
    low, high = bounds

    if start_pos is not None:
        curr_x = np.asarray(start_pos, dtype=float).copy()
        if curr_x.shape != (2,):
            raise ValueError("Начальная позиция должна быть двумерной.")
        if np.any(curr_x < low) or np.any(curr_x > high):
            raise ValueError("Начальная позиция должна находиться внутри bounds.")
    else:
        curr_x = rng.uniform(low, high, size=2)

    curr_f = float(func(curr_x))
    best_x = curr_x.copy()
    best_f = curr_f

    path = [curr_x.copy()]
    best_history = [best_f]
    temp = t_init

    for _ in range(n_iter):
        step_scale = max(0.02, 1.5 * np.sqrt(temp / t_init))
        cand_x = np.clip(curr_x + rng.normal(0.0, step_scale, size=2), low, high)
        cand_f = float(func(cand_x))

        delta = cand_f - curr_f
        if delta <= 0 or rng.random() < np.exp(-delta / max(temp, 1e-12)):
            curr_x = cand_x
            curr_f = cand_f
            if curr_f < best_f:
                best_f = curr_f
                best_x = curr_x.copy()

        path.append(curr_x.copy())
        best_history.append(best_f)
        temp *= alpha

    return {
        "best_x": best_x,
        "best_f": float(best_f),
        "path": np.array(path),
        "best_history": np.array(best_history),
    }


def genetic_algorithm(
    func: ObjectiveFunction,
    bounds: Tuple[float, float] = (-5.12, 5.12),
    pop_size: int = 40,
    n_gen: int = 50,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.25,
    mutation_sigma: float = 0.35,
    elitism: int = 2,
    seed: Optional[int] = None,
) -> Dict:
    """Минимизирует функцию генетическим алгоритмом."""
    if bounds[0] >= bounds[1]:
        raise ValueError("Левая граница должна быть меньше правой.")
    if pop_size < 2:
        raise ValueError("Размер популяции должен быть не меньше 2.")
    if n_gen < 0:
        raise ValueError("Число поколений не может быть отрицательным.")
    if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1:
        raise ValueError("Вероятности скрещивания и мутации должны быть от 0 до 1.")
    if mutation_sigma < 0:
        raise ValueError("Разброс мутации не может быть отрицательным.")
    if not 0 <= elitism <= pop_size:
        raise ValueError("Число элитных особей должно быть от 0 до pop_size.")

    rng = np.random.default_rng(seed)
    low, high = bounds

    pop = rng.uniform(low, high, size=(pop_size, 2))
    init_pop = pop.copy()
    fitness = np.array([func(ind) for ind in pop], dtype=float)

    best_idx = int(np.argmin(fitness))
    best_x = pop[best_idx].copy()
    best_f = float(fitness[best_idx])
    best_history = [best_f]

    for _ in range(n_gen):
        elite_indices = np.argsort(fitness)[:elitism]
        next_pop = [pop[i].copy() for i in elite_indices]

        while len(next_pop) < pop_size:
            tournament_1 = rng.integers(0, pop_size, size=3)
            parent_1 = pop[tournament_1[int(np.argmin(fitness[tournament_1]))]]

            tournament_2 = rng.integers(0, pop_size, size=3)
            parent_2 = pop[tournament_2[int(np.argmin(fitness[tournament_2]))]]

            if rng.random() < crossover_rate:
                weight = rng.random()
                child = weight * parent_1 + (1.0 - weight) * parent_2
            else:
                child = parent_1.copy()

            if rng.random() < mutation_rate:
                child = child + rng.normal(0.0, mutation_sigma, size=2)

            next_pop.append(np.clip(child, low, high))

        pop = np.array(next_pop)
        fitness = np.array([func(ind) for ind in pop], dtype=float)

        generation_best_idx = int(np.argmin(fitness))
        if fitness[generation_best_idx] < best_f:
            best_f = float(fitness[generation_best_idx])
            best_x = pop[generation_best_idx].copy()

        best_history.append(best_f)

    return {
        "best_x": best_x,
        "best_f": float(best_f),
        "init_pop": init_pop,
        "final_pop": pop,
        "best_history": np.array(best_history),
    }
