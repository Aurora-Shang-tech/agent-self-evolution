"""Evaluate the final-holdout tail on the successor chat model.

The frozen protocol used qwen3.8-chat. That model group was blocked after
first 254 of 274 final-holdout episodes had been evaluated. This script
finishes only the missing valid_unseen tail with qwen3.8-flash-next and
thinking disabled, and writes to a separate directory so the original
qwen3.8-chat evidence is never rewritten.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from scripts.evaluation.evaluate_memory_evolution import (
    build_record,
    build_summary,
    paired_comparison,
)
from scripts.evaluate_repair_final import (
    CODE_PATHS,
    PROTOCOL_PATH,
    ROOT,
    RUN,
    run_episode,
    select_split,
)
from src.data.manifest import load_manifest
from src.evolution.review_consumer import write_immutable
from src.evolution.unified_controller import read_json
from src.evolution.version_store import load_memory_version
from src.llm.client import LLMClient


ENV_FILE = Path("/home/sxw/.config/agent-self-evolution/env")
SUCCESSOR_MODEL = "qwen3.8-flash-next"
TAIL_START = 114
TAIL_END = 134


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_env():
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ[key.strip()] = value


class SuccessorLLM(LLMClient):
    """qwen3.8-flash-next with thinking disabled to match chat behavior."""

    def chat(self, messages):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return response.choices[0].message.content


def run_one(version, store, protocol, llm, game, index, path):
    last_error = None
    for attempt in range(1, 4):
        try:
            return run_episode(game, store, protocol, llm, path)
        except Exception as exc:
            last_error = exc
            print(
                f"[{version}] episode {index} attempt {attempt} failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            time.sleep(15)
    raise last_error


def evaluate_version(
    version,
    games,
    protocol,
    llm,
    output_root,
    source_model,
    manifest_path,
):
    store, info = load_memory_version(RUN, version)
    folder = output_root / version
    config = {
        "schema": "repair_successor_extension_v1",
        "version": version,
        "source_split": "valid_unseen",
        "source_indices": [index for index, _ in games],
        "source_model": source_model,
        "model": protocol["model"],
        "thinking": False,
        "max_steps": protocol["max_steps"],
        "top_k": protocol["top_k"],
        "manifest_sha256": sha(manifest_path),
        "protocol_sha256": sha(PROTOCOL_PATH),
        "memory_sha256": info.memory_hash,
        "code_sha256": {path: sha(path) for path in CODE_PATHS},
    }
    config_path = folder / "config.json"
    if config_path.exists():
        if read_json(config_path) != config:
            raise RuntimeError(f"Successor config changed: {config_path}")
    else:
        write_immutable(config_path, config)

    records = []
    for offset, (index, game) in enumerate(games):
        path = folder / f"episode_{index:03d}.json"
        trace = run_one(
            version, store, protocol, llm, game, index, path
        )
        records.append(build_record(index, game, trace))
        print(
            f"[{version}] {offset + 1}/{len(games)} "
            f"index={index} success={trace.success}",
            flush=True,
        )

    summary = build_summary(records, len(games))
    write_immutable(folder / "summary.json", summary)
    print(
        f"{version:12} {summary['completed']}/{summary['total']} "
        f"success={summary['successes']}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=TAIL_END - TAIL_START)
    parser.add_argument("--output-subdir", default="flash_next_tail")
    args = parser.parse_args()

    load_env()
    for key in ("NO_PROXY", "no_proxy"):
        host = "api.llm.ustc.edu.cn"
        items = [
            item.strip()
            for item in os.environ.get(key, "").split(",")
            if item.strip()
        ]
        if host not in items:
            items.append(host)
        os.environ[key] = ",".join(items)
    os.environ["OPENAI_MODEL"] = SUCCESSOR_MODEL

    protocol = read_json(PROTOCOL_PATH)
    source_model = protocol["model"]
    state = read_json(RUN / "state.json")
    candidate = state["active_version"]
    if candidate == "v000":
        raise RuntimeError("Active version is v000; nothing to evaluate")

    manifest_path = ROOT / "final_holdout.json"
    games = select_split(load_manifest(manifest_path), "valid_unseen")
    indexed = list(enumerate(games))[TAIL_START:TAIL_END]
    if args.limit > 0:
        indexed = indexed[: args.limit]

    output_root = (
        ROOT / "final_eval" / "successor_extension" / args.output_subdir
    )
    protocol = dict(protocol)
    protocol["model"] = SUCCESSOR_MODEL
    llm = SuccessorLLM()

    summaries = {}
    for version in ("v000", candidate):
        summaries[version] = evaluate_version(
            version,
            indexed,
            protocol,
            llm,
            output_root,
            source_model,
            manifest_path,
        )

    comparison = paired_comparison(
        f"qwen_chat_v000_tail",
        summaries["v000"],
        f"flash_next_{candidate}_tail",
        summaries[candidate],
    )
    comparison["source_indices"] = [index for index, _ in indexed]
    comparison["source_model"] = source_model
    comparison["successor_model"] = SUCCESSOR_MODEL
    comparison["thinking"] = False
    write_immutable(output_root / "comparison.json", comparison)
    print(json.dumps(comparison, ensure_ascii=False, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
