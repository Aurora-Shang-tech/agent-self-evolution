"""Evaluate fixed-corrupt control and the 274-task final holdout."""

import argparse
import hashlib
import os
from pathlib import Path

from scripts.evaluation.evaluate_memory_evolution import (
    build_record,
    build_summary,
    paired_comparison,
)
from src.agents.react_agent import ReActAgent
from src.core.trajectory import Trajectory
from src.data.manifest import load_manifest
from src.envs.environment import ALFWorldEnvironment
from src.evolution.review_consumer import write_immutable
from src.evolution.unified_controller import read_json
from src.evolution.version_store import load_memory_version
from src.llm.client import LLMClient


ROOT = Path(
    "outputs/continual_repair_corrupt32_qwen38_chat"
)
RUN_NAME = "dynamic_corrupt32_repair"
RUN = ROOT / "runs" / RUN_NAME
OUTPUT = ROOT / "final_eval"
PROTOCOL_PATH = ROOT / "protocol.json"
SPLITS = ("valid_seen", "valid_unseen")

CODE_PATHS = (
    "scripts/evaluate_repair_final.py",
    "scripts/evaluation/evaluate_memory_evolution.py",
    "src/agents/react_agent.py",
    "src/core/protocol.py",
    "src/core/trajectory.py",
    "src/data/manifest.py",
    "src/envs/environment.py",
    "src/evolution/review_consumer.py",
    "src/evolution/version_store.py",
    "src/llm/client.py",
    "src/memory/experience.py",
    "src/memory/store.py",
    "src/memory/state_tracker.py",
    "src/memory/updater.py",
)


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def select_split(games, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown evaluation split: {split}")

    return [
        game for game in games
        if game.split == split
    ]


def save_trajectory(path, trace):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    trace.save_json(str(temporary))
    os.replace(temporary, path)


def verify_frozen_run(config, protocol, sha_fn):
    if config.get("schema") != "continual_repair_v1":
        raise RuntimeError(
            "Repair run config schema mismatch"
        )

    if protocol.get("status") != "FROZEN":
        raise RuntimeError("Repair protocol is not frozen")

    if config.get("mode") != "dynamic":
        raise RuntimeError(
            "Repair run config mode mismatch"
        )

    if config.get("pilot") is not False:
        raise RuntimeError(
            "Repair run config pilot flag mismatch"
        )

    if config.get("protocol_sha256") != sha_fn(PROTOCOL_PATH):
        raise RuntimeError("Repair protocol changed")

    if (
        config.get("initial_memory_sha256")
        != protocol["initial_memory_sha256"]
    ):
        raise RuntimeError("Repair initial memory changed")

    code_hashes = config.get("code_sha256")

    if not isinstance(code_hashes, dict) or not code_hashes:
        raise RuntimeError(
            "Repair run config code hashes missing"
        )

    for path, expected in code_hashes.items():
        if sha_fn(path) != expected:
            raise RuntimeError(
                f"Repair code changed: {path}"
            )


def context():
    protocol = read_json(PROTOCOL_PATH)

    if protocol.get("schema") != "continual_repair_v1":
        raise RuntimeError("Repair protocol changed")

    state = read_json(RUN / "state.json")
    config = read_json(RUN / "run_config.json")
    verify_frozen_run(config, protocol, sha)

    if os.getenv("OPENAI_MODEL") != protocol["model"]:
        raise RuntimeError("OPENAI_MODEL mismatch")

    return protocol, state


def run_episode(game, store, protocol, llm, path):
    if path.exists():
        trace = Trajectory.load_json(str(path))
    else:
        env = ALFWorldEnvironment(
            str(game.game_file),
            max_steps=protocol["max_steps"],
        )
        agent = ReActAgent(
            llm,
            max_steps=protocol["max_steps"],
            experience_store=store,
            experience_top_k=protocol["top_k"],
            use_state_tracking=True,
        )

        try:
            trace = agent.run(env)
        finally:
            env.close()

        save_trajectory(path, trace)

    if Path(trace.gamefile).resolve() != Path(
        game.game_file
    ).resolve():
        raise RuntimeError(
            f"Cached trajectory game mismatch: {game.id}"
        )

    return trace


def evaluate_games(
    *,
    games,
    store,
    version,
    folder,
    protocol,
    manifest_path,
    memory_sha256,
    llm,
    execute,
):
    config = {
        "schema": "repair_final_eval_config_v1",
        "version": version,
        "model": protocol["model"],
        "max_steps": protocol["max_steps"],
        "top_k": protocol["top_k"],
        "manifest_sha256": sha(manifest_path),
        "protocol_sha256": sha(PROTOCOL_PATH),
        "memory_sha256": memory_sha256,
        "code_sha256": {
            path: sha(path)
            for path in CODE_PATHS
        },
    }
    config_path = folder / "config.json"

    if config_path.exists():
        if read_json(config_path) != config:
            raise RuntimeError(
                "Final evaluation config changed"
            )
    elif execute:
        write_immutable(config_path, config)

    records = []

    for index, game in enumerate(games):
        path = folder / f"episode_{index:03d}.json"

        if path.exists():
            trace = Trajectory.load_json(str(path))
        elif not execute:
            continue
        else:
            trace = run_episode(
                game,
                store,
                protocol,
                llm,
                path,
            )

        records.append(
            build_record(index, game, trace)
        )

        if execute and (index + 1) % 20 == 0:
            print(
                f"[{version}] {index + 1}/{len(games)}",
                flush=True,
            )

    summary = build_summary(records, len(games))

    if execute:
        write_immutable(folder / "summary.json", summary)

    print(
        f"{version:12} {summary['completed']}/{summary['total']} "
        f"success={summary['successes']}"
    )

    return summary


def run():
    protocol, state = context()
    stable = state["stable_version"]

    if stable == "v000":
        raise RuntimeError(
            "Stable version is still v000; nothing to evaluate"
        )

    llm = LLMClient()
    results = {
        "validation_fixed": {},
        "final": {},
    }

    validation_manifest = ROOT / "validation.json"

    if sha(validation_manifest) != protocol["manifests"][
        "validation.json"
    ]:
        raise RuntimeError("Validation manifest changed")

    validation_games = load_manifest(
        validation_manifest
    )

    for version in ("v000", stable):
        store, info = load_memory_version(
            RUN, version
        )
        results["validation_fixed"][version] = evaluate_games(
            games=validation_games,
            store=store,
            version=version,
            folder=RUN / "validation" / version,
            protocol=protocol,
            manifest_path=validation_manifest,
            memory_sha256=info.memory_hash,
            llm=llm,
            execute=True,
        )

    final_manifest = ROOT / "final_holdout.json"

    if sha(final_manifest) != protocol["manifests"][
        "final_holdout.json"
    ]:
        raise RuntimeError("Final holdout manifest changed")

    final_games = load_manifest(final_manifest)

    for split in SPLITS:
        results["final"][split] = {}

        for version in ("v000", stable):
            store, info = load_memory_version(
                RUN, version
            )
            results["final"][split][version] = evaluate_games(
                games=select_split(final_games, split),
                store=store,
                version=version,
                folder=OUTPUT / split / version,
                protocol=protocol,
                manifest_path=final_manifest,
                memory_sha256=info.memory_hash,
                llm=llm,
                execute=True,
            )

    comparisons = {}
    comparisons["validation_fixed"] = paired_comparison(
        "fixed_v000",
        results["validation_fixed"]["v000"],
        f"repair_{stable}",
        results["validation_fixed"][stable],
    )

    for split in SPLITS:
        comparisons[split] = paired_comparison(
            "fixed_v000",
            results["final"][split]["v000"],
            f"repair_{stable}",
            results["final"][split][stable],
        )

    write_immutable(
        OUTPUT / "comparisons.json",
        comparisons,
    )

    for name, row in comparisons.items():
        print(name, row)

    return comparisons


def report():
    path = OUTPUT / "comparisons.json"

    if not path.is_file():
        raise FileNotFoundError(path)

    comparisons = read_json(path)

    for name, row in comparisons.items():
        print(name, row)

    return comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=("run", "report"),
    )
    args = parser.parse_args()

    if args.stage == "run":
        run()
    else:
        report()


if __name__ == "__main__":
    main()
