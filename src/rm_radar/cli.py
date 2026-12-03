"""Command-line input/output boundary for the frozen perception baseline."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config
from .io.serialization import write_json


def run(args: argparse.Namespace) -> None:
    """Run real B0 on an NPZ stream and write causal detections and tracks."""
    from .io.stream import load_stream
    from .pipeline import _b0_pipeline, run_stream

    cfg = load_config(args.config)
    stream = load_stream(args.stream, require_keep_mask=False)
    incremental = not args.serial_b0
    frames = run_stream(stream, cfg, b0=_b0_pipeline(cfg),
                        serial_b0=args.serial_b0, incremental_b0=incremental,
                        max_windows=args.max_windows)
    write_json(args.out, {
        "config": cfg["config_path"], "config_sha256": cfg["config_sha256"],
        "stream": str(args.stream.resolve()), "serial_b0": args.serial_b0,
        "incremental_b0": incremental, "W_ms": cfg["window"]["W_ms"],
        "S_ms": cfg["window"]["S_ms"], "frames": frames,
    })
    print(f"{args.out} frames={len(frames)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RM2027 frozen simulation perception baseline")
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run", help="Process a timestamped NPZ ray stream")
    runner.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    runner.add_argument("--stream", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    mode = runner.add_mutually_exclusive_group()
    mode.add_argument("--incremental-b0", action="store_true", help="Default: evaluate each raw point once")
    mode.add_argument("--serial-b0", action="store_true", help="Evaluate B0 on every window")
    runner.add_argument("--max-windows", type=int)
    demo = sub.add_parser("demo", help="Generate and run a self-contained synthetic example")
    demo.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.command == "demo":
        from .demo import generate_demo
        config, stream = generate_demo(args.out)
        args.config, args.stream = config, stream
        args.out = args.out / "result.json"
        args.serial_b0, args.max_windows = False, None
    elif args.max_windows is not None and args.max_windows < 1:
        parser.error("--max-windows must be positive")
    run(args)


if __name__ == "__main__":
    main()
