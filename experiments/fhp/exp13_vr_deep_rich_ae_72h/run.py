"""Continue pinned Exp8 states or run an explicitly tiny restart smoke."""

import argparse

from . import config
from .aggregate import aggregate
from .train import run_worker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "worker", "aggregate"))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--task-index", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--threads", type=int, default=config.THREADS)
    parser.add_argument("--remote-uri")
    parser.add_argument("--resume-from")
    args = parser.parse_args(argv)
    if args.action != "worker" and args.resume_from:
        parser.error("--resume-from is only valid for production worker continuation")
    if args.action == "aggregate":
        result = aggregate(args.output_root)
    elif args.action == "smoke":
        run_worker(args.output_root, 0, smoke=True, threads=args.threads)
        result = aggregate(args.output_root, smoke=True)
    else:
        if not args.resume_from:
            parser.error("worker requires --resume-from")
        result = run_worker(args.output_root, args.task_index, threads=args.threads,
                            resume_from=args.resume_from, remote_uri=args.remote_uri)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
