from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple


@dataclass(frozen=True)
class Item:
    """Предмет для задачи о рюкзаке 0/1."""

    name: str
    value: int
    weight: int

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError("Вес предмета должен быть положительным.")

    @property
    def density(self) -> float:
        """Удельная ценность предмета: ценность / вес."""
        return self.value / self.weight


def _validate_capacity(max_weight: int) -> None:
    if max_weight < 0:
        raise ValueError("Максимальный вес не может быть отрицательным.")


def brute_force_knapsack(items: List[Item], max_weight: int) -> Tuple[int, List[Item]]:
    """Решает задачу о рюкзаке полным перебором."""
    _validate_capacity(max_weight)

    def _solve(idx: int, avail: int) -> Tuple[int, Tuple[Item, ...]]:
        if idx == len(items) or avail == 0:
            return 0, ()

        item = items[idx]
        if item.weight > avail:
            return _solve(idx + 1, avail)

        with_val, with_items = _solve(idx + 1, avail - item.weight)
        with_val += item.value
        without_val, without_items = _solve(idx + 1, avail)

        if with_val > without_val:
            return with_val, with_items + (item,)
        return without_val, without_items

    value, taken = _solve(0, max_weight)
    return value, list(reversed(taken))


def greedy_knapsack(
    items: List[Item],
    max_weight: int,
    key_fn: Callable[[Item], float],
) -> Tuple[int, List[Item]]:
    """Решает задачу жадным методом с заданным критерием сортировки."""
    _validate_capacity(max_weight)

    sorted_items = sorted(items, key=key_fn, reverse=True)
    taken: List[Item] = []
    total_value = 0
    total_weight = 0

    for item in sorted_items:
        if total_weight + item.weight <= max_weight:
            taken.append(item)
            total_weight += item.weight
            total_value += item.value

    return total_value, taken


def dp_memo_knapsack(items: List[Item], max_weight: int) -> Tuple[int, List[Item]]:
    """Решает задачу о рюкзаке динамическим программированием с мемоизацией."""
    _validate_capacity(max_weight)
    memo: Dict[Tuple[int, int], Tuple[int, Tuple[Item, ...]]] = {}

    def _fast_max_val(idx: int, avail: int) -> Tuple[int, Tuple[Item, ...]]:
        key = (idx, avail)
        if key in memo:
            return memo[key]

        if idx == len(items) or avail == 0:
            result = (0, ())
        elif items[idx].weight > avail:
            result = _fast_max_val(idx + 1, avail)
        else:
            item = items[idx]
            with_val, with_items = _fast_max_val(idx + 1, avail - item.weight)
            with_val += item.value
            without_val, without_items = _fast_max_val(idx + 1, avail)

            if with_val > without_val:
                result = (with_val, with_items + (item,))
            else:
                result = (without_val, without_items)

        memo[key] = result
        return result

    value, taken = _fast_max_val(0, max_weight)
    return value, list(reversed(taken))
