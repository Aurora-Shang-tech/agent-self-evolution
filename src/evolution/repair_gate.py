"""Repair-aware paired validation gate."""

from math import ceil, comb
from statistics import mean


def mcnemar_exact(improved: int, regressed: int) -> float:
    if type(improved) is not int or type(regressed) is not int:
        raise TypeError("Counts must be integers")

    if improved < 0 or regressed < 0:
        raise ValueError("Counts must be nonnegative")

    total = improved + regressed

    if total == 0:
        return 1.0

    smaller = min(improved, regressed)
    tail = sum(
        comb(total, index)
        for index in range(smaller + 1)
    )

    return min(1.0, 2.0 * tail / (2 ** total))


def _validate_results(name, rows, expected_ids):
    if not rows:
        raise ValueError(f"{name} results are empty")

    if [row.get("game_id") for row in rows] != expected_ids:
        raise ValueError(f"{name} game IDs do not align")

    for row in rows:
        if type(row.get("success")) is not bool:
            raise ValueError(
                f"{name} success must be a bool"
            )

        steps = row.get("decision_steps")

        if type(steps) is not int or steps <= 0:
            raise ValueError(
                f"{name} decision_steps must be a positive int"
            )


def _validate_policy(
    stable_min_net_gain,
    stable_alpha,
    provisional_min_net_gain,
    provisional_alpha,
    max_regression_ratio,
    max_step_penalty,
):
    if type(stable_min_net_gain) is not int or stable_min_net_gain < 1:
        raise ValueError("Invalid stable_min_net_gain")

    if type(provisional_min_net_gain) is not int or provisional_min_net_gain < 1:
        raise ValueError("Invalid provisional_min_net_gain")

    if not 0.0 < stable_alpha < 1.0:
        raise ValueError("Invalid stable_alpha")

    if not 0.0 < provisional_alpha < 1.0:
        raise ValueError("Invalid provisional_alpha")

    if not 0.0 <= max_regression_ratio <= 1.0:
        raise ValueError("Invalid max_regression_ratio")

    if (
        not isinstance(max_step_penalty, (int, float))
        or max_step_penalty < 0
    ):
        raise ValueError("Invalid max_step_penalty")


def repair_gate(
    base_results,
    cand_results,
    *,
    stable_min_net_gain=5,
    stable_alpha=0.05,
    provisional_min_net_gain=4,
    provisional_alpha=0.10,
    max_regression_ratio=0.5,
    max_step_penalty=2.0,
):
    if not base_results or len(base_results) != len(cand_results):
        raise ValueError(
            "Paired results must be nonempty and aligned"
        )

    ids = [row.get("game_id") for row in base_results]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate game IDs")

    _validate_results("baseline", base_results, ids)
    _validate_results("candidate", cand_results, ids)
    _validate_policy(
        stable_min_net_gain,
        stable_alpha,
        provisional_min_net_gain,
        provisional_alpha,
        max_regression_ratio,
        max_step_penalty,
    )

    improved = sum(
        not base["success"] and cand["success"]
        for base, cand in zip(base_results, cand_results)
    )
    regressed = sum(
        base["success"] and not cand["success"]
        for base, cand in zip(base_results, cand_results)
    )

    baseline_successes = sum(
        row["success"] for row in base_results
    )
    candidate_successes = sum(
        row["success"] for row in cand_results
    )
    net_gain = candidate_successes - baseline_successes
    regression_limit = max(
        1,
        ceil(improved * max_regression_ratio),
    )
    p_value = mcnemar_exact(improved, regressed)
    delta = mean(
        cand["decision_steps"] - base["decision_steps"]
        for base, cand in zip(base_results, cand_results)
    )

    def passes(min_net_gain, alpha):
        return (
            net_gain >= min_net_gain
            and regressed <= regression_limit
            and delta <= max_step_penalty
            and p_value <= alpha
        )

    if passes(stable_min_net_gain, stable_alpha):
        status = "ACCEPTED_STABLE"
        reason = "stable_gain"
    elif passes(
        provisional_min_net_gain,
        provisional_alpha,
    ):
        status = "ACCEPTED_PROVISIONAL"
        reason = "provisional_gain"
    else:
        status = "REJECTED"

        if net_gain < provisional_min_net_gain:
            reason = "insufficient_net_gain"
        elif regressed > regression_limit:
            reason = "too_many_regressions"
        elif delta > max_step_penalty:
            reason = "step_penalty"
        elif p_value > provisional_alpha:
            reason = "not_significant"
        else:
            reason = "rejected"

    return {
        "status": status,
        "accept": status != "REJECTED",
        "reason": reason,
        "baseline_successes": baseline_successes,
        "candidate_successes": candidate_successes,
        "improved": improved,
        "regressed": regressed,
        "net_gain": net_gain,
        "regression_limit": regression_limit,
        "mcnemar_p": p_value,
        "average_baseline_steps": mean(
            row["decision_steps"] for row in base_results
        ),
        "average_candidate_steps": mean(
            row["decision_steps"] for row in cand_results
        ),
        "average_step_delta": delta,
        "policy": {
            "stable_min_net_gain": stable_min_net_gain,
            "stable_alpha": stable_alpha,
            "provisional_min_net_gain": provisional_min_net_gain,
            "provisional_alpha": provisional_alpha,
            "max_regression_ratio": max_regression_ratio,
            "max_step_penalty": max_step_penalty,
        },
    }
