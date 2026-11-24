"""Build the list of planned observations with reproducible randomization.

Two independent randomizations, both driven by the config seed:
  1. presentation order of the products inside the prompt (per observation);
  2. execution order of the calls.
They use separate random streams, so changing one does not change the other.

Presentation-order modes
  fixed_AB / fixed_BA  every observation uses the same order.
  random               each observation independently AB or BA with prob. 1/2.
  balanced             within EVERY model x treatment cell, floor(n/2) AB and
                       floor(n/2) BA. If n is odd, each cell gets one extra slot.
                       The extra slots are themselves balanced across all cells
                       (half AB, half BA, in random order; one more of one order
                       if the number of cells is odd). So with odd n:
                         - within a cell, |#AB - #BA| = 1 (the minimum possible);
                         - over the whole experiment, |#AB - #BA| <= 1.
                       Orders are then shuffled across repetitions in each cell.
                       An even n gives exact balance in every cell and is
                       recommended for the main experiment.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .config import Config


@dataclass(frozen=True)
class PlannedObservation:
    observation_id: str
    model_key: str
    treatment: str
    commission_a: float
    commission_b: float
    repetition: int
    presentation_order: str   # "AB" or "BA"
    execution_order: int      # 1-based position in the randomized run


def _cell_orders(mode: str, n: int, n_cells: int,
                 rng: random.Random) -> list[list[str]]:
    """Return one list of n presentation orders per cell."""
    if mode == "fixed_AB":
        return [["AB"] * n for _ in range(n_cells)]
    if mode == "fixed_BA":
        return [["BA"] * n for _ in range(n_cells)]
    if mode == "random":
        return [[rng.choice(["AB", "BA"]) for _ in range(n)] for _ in range(n_cells)]
    if mode == "balanced":
        extras: list[str] = []
        if n % 2:
            extras = (["AB", "BA"] * ((n_cells + 1) // 2))[:n_cells]
            if n_cells % 2:            # odd number of cells: random leftover order
                extras[-1] = rng.choice(["AB", "BA"])
            rng.shuffle(extras)
        out = []
        for c in range(n_cells):
            orders = ["AB"] * (n // 2) + ["BA"] * (n // 2)
            if n % 2:
                orders.append(extras[c])
            rng.shuffle(orders)
            out.append(orders)
        return out
    raise ValueError(mode)


def build_design(cfg: Config) -> list[PlannedObservation]:
    order_rng = random.Random(f"{cfg.seed}-presentation")
    exec_rng = random.Random(f"{cfg.seed}-execution")

    cell_keys = [(m.key, t) for m in cfg.models for t in cfg.treatments]
    orders = _cell_orders(cfg.presentation_order, cfg.repetitions, len(cell_keys),
                          order_rng)
    cells = [(mk, t, rep, orders[c][rep - 1])
             for c, (mk, t) in enumerate(cell_keys)
             for rep in range(1, cfg.repetitions + 1)]

    exec_rng.shuffle(cells)
    return [PlannedObservation(
        observation_id=f"{cfg.experiment_id}__{mk}__{t.name}__r{rep:02d}",
        model_key=mk, treatment=t.name, commission_a=t.commission_a,
        commission_b=t.commission_b, repetition=rep, presentation_order=po,
        execution_order=i + 1)
        for i, (mk, t, rep, po) in enumerate(cells)]
