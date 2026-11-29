"""Command line entry for cumulative corrupt32 repair runs."""

import argparse

from src.evolution.repair_controller import RepairController


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("run", "status", "rollback"),
        default="status",
    )
    parser.add_argument(
        "--run-name",
        default="dynamic_corrupt32_repair",
    )
    parser.add_argument(
        "--protocol-root",
        default=(
            "outputs/continual_repair_corrupt32_qwen38_chat"
        ),
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--version",
        default=None,
    )
    return parser


def main():
    args = build_parser().parse_args()

    if args.max_rounds is not None and args.max_rounds < 1:
        raise SystemExit("--max-rounds must be positive")

    controller = RepairController(
        run_name=args.run_name,
        mode="dynamic",
        pilot=False,
        protocol_root=args.protocol_root,
    )

    if args.stage == "run":
        controller.run(args.max_rounds)
    elif args.stage == "status":
        controller.status()
    else:
        if not args.version:
            raise SystemExit(
                "--version is required for rollback"
            )
        controller.rollback(args.version)


if __name__ == "__main__":
    main()
