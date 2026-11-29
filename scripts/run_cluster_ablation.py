"""Leave-one-cluster-out diagnostic on the frozen repair-dev split."""

import argparse
import os
from pathlib import Path

from src.agents.react_agent import ReActAgent
from src.core.trajectory import Trajectory
from src.data.manifest import load_manifest
from src.envs.environment import ALFWorldEnvironment
from src.evolution.controller import (
    experience_store,
    initial_memory,
)
from src.evolution.memory_clusters import (
    apply_cluster_removal,
    cluster_memories,
)
from src.evolution.review_consumer import write_immutable
from src.evolution.unified_controller import read_json
from src.llm.client import LLMClient


ROOT = Path(
    "outputs/continual_repair_corrupt32_qwen38_chat"
)
ABLATION = ROOT / "ablation"
PROTOCOL_PATH = ROOT / "protocol.json"

CODE_PATHS = (
    "scripts/run_cluster_ablation.py",
    "src/agents/react_agent.py",
    "src/core/protocol.py",
    "src/core/trajectory.py",
    "src/data/manifest.py",
    "src/envs/environment.py",
    "src/evolution/controller.py",
    "src/evolution/memory_clusters.py",
    "src/evolution/review_consumer.py",
    "src/llm/client.py",
    "src/memory/state_tracker.py",
    "src/memory/store.py",
    "src/memory/updater.py",
)


def sha(path):
    import hashlib

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def build_conditions(memory):
    conditions = [("baseline", list(memory), None)]

    for cluster in cluster_memories(memory):
        conditions.append((
            f"remove_{cluster.cluster_id}",
            apply_cluster_removal(memory, cluster),
            cluster,
        ))

    return conditions


def verify_frozen_inputs(protocol, sha_fn, manifest_loader):
    if protocol.get("schema") != "continual_repair_v1":
        raise RuntimeError("Invalid repair protocol")

    if protocol.get("status") != "FROZEN":
        raise RuntimeError("Repair protocol is not frozen")

    if (
        sha_fn(protocol["initial_memory"])
        != protocol["initial_memory_sha256"]
    ):
        raise RuntimeError("Initial memory changed")

    repair_dev = Path(protocol["repair_dev"])

    if sha_fn(repair_dev) != protocol["repair_dev_sha256"]:
        raise RuntimeError("Repair-dev manifest changed")

    if (
        len(manifest_loader(repair_dev))
        != protocol["repair_dev_tasks"]
    ):
        raise RuntimeError(
            "Repair-dev manifest size mismatch"
        )


def load_protocol():
    protocol = read_json(PROTOCOL_PATH)
    verify_frozen_inputs(protocol, sha, load_manifest)
    return protocol


def save_trace(path, trace):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    trace.save_json(str(temporary))
    os.replace(temporary, path)


def run_episode(game, memory, protocol, llm, path):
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
            experience_store=experience_store(memory),
            experience_top_k=protocol["top_k"],
            use_state_tracking=True,
        )

        try:
            trace = agent.run(env)
        finally:
            env.close()

        save_trace(path, trace)

    if Path(trace.gamefile).resolve() != Path(
        game.game_file
    ).resolve():
        raise RuntimeError(
            f"Cached trajectory game mismatch: {game.id}"
        )

    return trace


def run_condition(
    name,
    memory,
    cluster,
    games,
    protocol,
    llm,
    output_root,
):
    folder = output_root / name
    records = []

    for index, game in enumerate(games):
        path = folder / f"episode_{index:03d}.json"
        trace = run_episode(
            game,
            memory,
            protocol,
            llm,
            path,
        )
        records.append({
            "game_id": game.id,
            "task_type": game.task_type,
            "success": bool(trace.success),
            "decision_steps": len(trace.steps),
        })

        print(
            f"[{name}] {index + 1}/{len(games)} "
            f"success={trace.success}",
            flush=True,
        )

    summary = {
        "schema": "repair_cluster_ablation_v1",
        "condition": name,
        "memory_size": len(memory),
        "cluster": (
            None
            if cluster is None
            else {
                "cluster_id": cluster.cluster_id,
                "member_ids": list(cluster.member_ids),
                "task_types": list(cluster.task_types),
            }
        ),
        "successes": sum(
            row["success"] for row in records
        ),
        "average_decision_steps": sum(
            row["decision_steps"] for row in records
        ) / len(records),
        "episodes": records,
    }

    write_immutable(
        folder / "summary.json",
        summary,
    )

    return summary


def write_config(protocol, memory, output_root):
    memory_sha = sha(protocol["initial_memory"])
    repair_dev_sha = sha(protocol["repair_dev"])
    conditions = build_conditions(memory)

    if memory_sha != protocol["initial_memory_sha256"]:
        raise RuntimeError("Initial memory changed")

    if repair_dev_sha != protocol["repair_dev_sha256"]:
        raise RuntimeError("Repair-dev manifest changed")

    config = {
        "schema": "repair_ablation_config_v1",
        "protocol_sha256": sha(PROTOCOL_PATH),
        "memory_sha256": memory_sha,
        "repair_dev_sha256": repair_dev_sha,
        "memory_size": len(memory),
        "condition_count": len(conditions),
        "removal_count": len(conditions) - 1,
        "model": protocol["model"],
        "max_steps": protocol["max_steps"],
        "top_k": protocol["top_k"],
        "code_sha256": {
            path: sha(path)
            for path in CODE_PATHS
        },
    }
    path = output_root / "config.json"

    if path.exists():
        if read_json(path) != config:
            raise RuntimeError(
                "Ablation configuration changed"
            )
    else:
        write_immutable(path, config)


def report(output_root=ABLATION):
    conditions = []

    for folder in sorted(output_root.glob("remove_c*")):
        path = folder / "summary.json"

        if path.is_file():
            conditions.append(read_json(path))

    config = read_json(output_root / "config.json")
    expected = config["removal_count"]

    if len(conditions) != expected:
        raise RuntimeError(
            "Incomplete ablation conditions: "
            f"{len(conditions)}/{expected}"
        )

    baseline_path = output_root / "baseline/summary.json"

    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)

    baseline = read_json(baseline_path)
    baseline_by_id = {
        row["game_id"]: row
        for row in baseline["episodes"]
    }
    rows = []

    for summary in conditions:
        rows.append({
            "condition": summary["condition"],
            "successes": summary["successes"],
            "average_decision_steps": summary[
                "average_decision_steps"
            ],
            "improved": sum(
                not baseline_by_id[row["game_id"]]["success"]
                and row["success"]
                for row in summary["episodes"]
            ),
            "regressed": sum(
                baseline_by_id[row["game_id"]]["success"]
                and not row["success"]
                for row in summary["episodes"]
            ),
            "cluster": summary["cluster"],
        })

    output = {
        "schema": "repair_cluster_ablation_report_v1",
        "baseline": {
            "successes": baseline["successes"],
            "average_decision_steps": baseline[
                "average_decision_steps"
            ],
        },
        "conditions": rows,
    }

    write_immutable(output_root / "report.json", output)

    print("========== CLUSTER ABLATION ==========")
    print(
        "baseline:",
        baseline["successes"],
        "avg steps",
        f"{baseline['average_decision_steps']:.2f}",
    )

    for row in rows:
        print(
            row["condition"],
            "successes",
            row["successes"],
            f"improved={row['improved']}",
            f"regressed={row['regressed']}",
            "avg steps",
            f"{row['average_decision_steps']:.2f}",
        )

    return output


def run(limit=0):
    protocol = load_protocol()

    if os.getenv("OPENAI_MODEL") != protocol["model"]:
        raise RuntimeError("OPENAI_MODEL mismatch")

    memory = initial_memory(
        Path(protocol["initial_memory"])
    )
    games = load_manifest(ROOT / "repair_dev.json")

    if limit > 0:
        games = games[:limit]

    output_root = (
        ABLATION / "smoke" if limit > 0 else ABLATION
    )
    write_config(protocol, memory, output_root)

    llm = LLMClient()
    summaries = []

    for name, condition_memory, cluster in build_conditions(
        memory
    ):
        summaries.append(
            run_condition(
                name,
                condition_memory,
                cluster,
                games,
                protocol,
                llm,
                output_root,
            )
        )

    print("Conditions executed:", len(summaries))
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=("run", "report"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    if args.stage == "run":
        run(args.limit)
    else:
        report()


if __name__ == "__main__":
    main()
