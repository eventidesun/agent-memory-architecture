# Base-level activation for Condition E

import math

from activation.params import D_BASE, MIN_ELAPSED


def decay_rate(
    salience: float,
    lam: float,
    d_base: float = D_BASE,
) -> float:
    # calculating the decay exponent for a memory
    return d_base * (1.0 - lam * salience)

def base_level(
    presentation_log: list[float],
    current_time: float,
    salience: float,
    lam: float,
    d_base: float = D_BASE,
) -> float:
    # calculate the base-level activation from a memory's presentation history
    if not presentation_log:
        return float("-inf")

    d = decay_rate(salience, lam, d_base)

    total = sum(
        max(current_time - t_j, MIN_ELAPSED) ** (-d)
        for t_j in presentation_log
    )

    return math.log(total)