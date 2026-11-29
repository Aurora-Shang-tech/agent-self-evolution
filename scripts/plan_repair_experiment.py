"""Freeze repair-dev tasks and the repair protocol."""

import argparse
import random
import shutil
from pathlib import Path

from scripts.run_unified_pilot import (
    AUDIT_PATH,
    TASK_TYPES,
    collect_train_ids,
    exclusion_sources,
    read_json,
    save_immutable,
    sha,
)
from src.data.alfworld_data import (
    default_data_root,
    discover_games,
)
from src.data.manifest import load_manifest, save_manifest


ROOT = Path(
    "outputs/continual_repair_corrupt32_qwen38_chat"
)
TEMPLATE = Path(
    "outputs/continual_formal_corrupt32_qwen38_chat"
)
PROTOCOL = ROOT / "protocol.json"
SEED = 20261129
PER_TYPE_OPTIONS = (20, 10)


def source_paths():
    paths = set(exclusion_sources())

    paths.update(
        Path("outputs").glob(
            "unified_evolution_v*/**/protocol.json"
        )
    )
    paths.update(
        Path("outputs").glob(
            "unified_evolution_v*/**/validation*.json"
        )
    )
    paths.update(
        Path("outputs").glob(
            "unified_evolution_v*/**/*audit*.json"
        )
    )
    paths.update(TEMPLATE.glob("*.json"))

    return sorted(
        path
        for path in paths
        if path.is_file()
        and not path.is_relative_to(ROOT)
    )


def collect_excluded():
    audit = read_json(AUDIT_PATH)
    excluded = {
        row["game_id"]
        for row in audit["records"]
    }
    source_hashes = {}

    for path in source_paths():
        source_hashes[str(path)] = sha(path)
        collect_train_ids(read_json(path), excluded)

    return excluded, source_hashes


def current_task_ids(template):
    ids = set()

    for index in range(1, template["rounds"] + 1):
        ids.update(
            game.id
            for game in load_manifest(
                TEMPLATE / f"learning_round_{index:02d}.json"
            )
        )

    for name in ("validation.json", "final_holdout.json"):
        ids.update(
            game.id
            for game in load_manifest(TEMPLATE / name)
        )

    return ids


def historical_overlap_count(dev_ids, all_excluded, current_ids):
    return len(
        set(dev_ids)
        & (set(all_excluded) - set(current_ids))
    )


def select_dev(games, excluded, per_type_options=PER_TYPE_OPTIONS):
    available = {
        task_type: []
        for task_type in TASK_TYPES
    }

    for game in games:
        if (
            game.id not in excluded
            and game.task_type in available
        ):
            available[game.task_type].append(game)

    for per_type in per_type_options:
        selected = []
        complete = True

        for index, task_type in enumerate(TASK_TYPES):
            candidates = sorted(
                available[task_type],
                key=lambda game: game.id,
            )
            random.Random(SEED + index).shuffle(candidates)

            if len(candidates) < per_type:
                complete = False
                break

            selected.extend(candidates[:per_type])

        if not complete:
            continue

        ids = [game.id for game in selected]

        if len(ids) != len(set(ids)):
            raise RuntimeError(
                "Selected repair-dev IDs are not unique"
            )

        return selected, per_type

    raise RuntimeError(
        "Insufficient unused Train games for repair-dev"
    )


def copy_assets(template):
    ROOT.mkdir(parents=True, exist_ok=True)

    names = [
        f"learning_round_{index:02d}.json"
        for index in range(1, template["rounds"] + 1)
    ]
    names.extend([
        "validation.json",
        "final_holdout.json",
        "initial_memory_corrupt32.json",
    ])

    for name in names:
        source = TEMPLATE / name

        if not source.is_file():
            raise FileNotFoundError(source)

        shutil.copyfile(source, ROOT / name)

    return names


def create():
    if PROTOCOL.exists():
        audit()
        return

    if ROOT.exists() and any(ROOT.iterdir()):
        raise RuntimeError(
            "Partially initialized repair directory"
        )

    template = read_json(TEMPLATE / "protocol.json")
    all_excluded, source_hashes = collect_excluded()
    current_ids = current_task_ids(template)

    selected, per_type = select_dev(
        discover_games(
            default_data_root(),
            "train",
        ),
        current_ids,
    )

    copied = copy_assets(template)
    save_manifest(
        selected,
        ROOT / "repair_dev.json",
        seed=SEED,
    )

    manifest_names = copied + ["repair_dev.json"]
    manifests = {
        name: sha(ROOT / name)
        for name in manifest_names
    }

    all_games = list(selected)

    for index in range(1, template["rounds"] + 1):
        all_games.extend(
            load_manifest(
                ROOT / f"learning_round_{index:02d}.json"
            )
        )

    all_games.extend(
        load_manifest(ROOT / "validation.json")
    )
    all_games.extend(
        load_manifest(ROOT / "final_holdout.json")
    )

    memory_path = ROOT / "initial_memory_corrupt32.json"

    protocol = {
        "schema": "continual_repair_v1",
        "status": "FROZEN",
        "seed": SEED,
        "model": template["model"],
        "max_steps": template["max_steps"],
        "top_k": template["top_k"],
        "rounds": template["rounds"],
        "learning_tasks_per_round": (
            template["learning_tasks_per_round"]
        ),
        "validation_tasks": template["validation_tasks"],
        "repair_dev_tasks": len(selected),
        "repair_dev_policy": "HISTORICAL_TRAIN_REUSE_ALLOWED",
        "dev_historical_overlap_count": (
            historical_overlap_count(
                {game.id for game in selected},
                all_excluded,
                current_ids,
            )
        ),
        "max_failures_per_round": (
            template["max_failures_per_round"]
        ),
        "max_counterfactual_actions_per_failure": (
            template[
                "max_counterfactual_actions_per_failure"
            ]
        ),
        "retrieval": template["retrieval"],
        "state_tracking": template["state_tracking"],
        "methods": template["methods"],
        "selection_policy": template["selection_policy"],
        "max_cluster_operations_per_round": 3,
        "max_plain_adds_per_round": 3,
        "min_attributed_failures": 3,
        "repair_target_successes": 105,
        "repair_target_alpha": 0.05,
        "repair_policy": {
            "stable_min_net_gain": 5,
            "stable_alpha": 0.05,
            "provisional_min_net_gain": 4,
            "provisional_alpha": 0.10,
            "max_regression_ratio": 0.5,
            "max_step_penalty": 2.0,
        },
        "initial_memory": str(memory_path),
        "initial_memory_sha256": sha(memory_path),
        "repair_dev": str(ROOT / "repair_dev.json"),
        "repair_dev_sha256": sha(
            ROOT / "repair_dev.json"
        ),
        "manifests": manifests,
        "game_asset_sha256": {
            str(game.game_file): sha(game.game_file)
            for game in all_games
        },
        "source_protocol_sha256": sha(
            TEMPLATE / "protocol.json"
        ),
        "source_exclusion_hashes": source_hashes,
        "historical_excluded_ids": len(
            all_excluded - current_ids
        ),
    }

    save_immutable(PROTOCOL, protocol)
    audit()


def audit():
    protocol = read_json(PROTOCOL)

    if (
        protocol.get("schema") != "continual_repair_v1"
        or protocol.get("status") != "FROZEN"
        or protocol.get("rounds") != 10
        or protocol.get("learning_tasks_per_round") != 72
        or protocol.get("validation_tasks") != 120
    ):
        raise RuntimeError("Invalid repair protocol")

    if sha(TEMPLATE / "protocol.json") != protocol[
        "source_protocol_sha256"
    ]:
        raise RuntimeError("Source protocol changed")

    for name, expected in protocol["manifests"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(
                f"Manifest changed: {name}"
            )

    if sha(ROOT / "initial_memory_corrupt32.json") != protocol[
        "initial_memory_sha256"
    ]:
        raise RuntimeError("Initial memory changed")

    if sha(ROOT / "repair_dev.json") != protocol[
        "repair_dev_sha256"
    ]:
        raise RuntimeError("Repair-dev manifest changed")

    for path, expected in protocol[
        "game_asset_sha256"
    ].items():
        if sha(path) != expected:
            raise RuntimeError(
                f"Game asset changed: {path}"
            )

    for path, expected in protocol[
        "source_exclusion_hashes"
    ].items():
        if sha(path) != expected:
            raise RuntimeError(
                f"Exclusion source changed: {path}"
            )

    learning = []

    for index in range(1, 11):
        games = load_manifest(
            ROOT / f"learning_round_{index:02d}.json"
        )

        if len(games) != 72:
            raise RuntimeError("Invalid learning round")

        learning.extend(games)

    validation = load_manifest(ROOT / "validation.json")
    final = load_manifest(ROOT / "final_holdout.json")
    dev = load_manifest(ROOT / "repair_dev.json")

    if (
        len(validation) != 120
        or len(final) != 274
        or len(dev) != protocol["repair_dev_tasks"]
    ):
        raise RuntimeError("Invalid manifest size")

    current_ids = {
        game.id
        for game in learning + validation + final
    }
    dev_ids = {game.id for game in dev}
    ids = [
        game.id
        for game in learning + validation + final + dev
    ]

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "Repair manifest overlap detected"
        )

    if current_ids & dev_ids:
        raise RuntimeError(
            "Repair-dev overlaps learning/validation/final"
        )

    if (
        protocol.get("repair_dev_policy")
        != "HISTORICAL_TRAIN_REUSE_ALLOWED"
    ):
        raise RuntimeError("Invalid repair-dev policy")

    all_excluded, _ = collect_excluded()
    overlap = historical_overlap_count(
        dev_ids,
        all_excluded,
        current_ids,
    )

    if overlap != protocol["dev_historical_overlap_count"]:
        raise RuntimeError(
            "Repair-dev historical overlap changed"
        )

    print("========== REPAIR EXPERIMENT PROTOCOL ==========")
    print("Model:", protocol["model"])
    print("Learning: 10 rounds x 72")
    print("Validation:", len(validation))
    print("Repair-dev:", len(dev))
    print("Final holdout:", len(final))
    print(
        "Historical excluded IDs:",
        len(all_excluded - current_ids),
    )
    print("Repair-dev policy:", protocol["repair_dev_policy"])
    print("Repair-dev historical overlap:", overlap)
    print("Repair target:", protocol["repair_target_successes"], "/120")
    print("Protocol:", PROTOCOL)
    print("AUDIT PASS | LLM calls: 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=("plan", "audit"),
    )
    args = parser.parse_args()

    if args.stage == "plan":
        create()
    else:
        audit()


if __name__ == "__main__":
    main()
