"""Command-line entry point for indexing and running internal evaluations."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

from .evaluate import evaluate
from .inputs import build_index


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main():
    parser = argparse.ArgumentParser(prog="python -m rise_bm25", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Build or verify a local BM25 index")
    run = commands.add_parser("run", help="Answer questions using the prepared index")
    for sub in (index, run):
        sub.add_argument("--corpus", required=True, type=Path, help="Directory of UTF-8 .txt files")
        sub.add_argument("--index", required=True, type=Path, help="Document and chunk index directory")
    run.add_argument("--questions", required=True, type=Path, help="Question JSONL")
    run.add_argument("--output", required=True, type=Path, help="Run directory, reused for resume")
    run.add_argument("--concurrency", type=positive, default=3, help="Active questions (default: 3)")
    run.add_argument("--rg", help="ripgrep executable (default: rg on PATH)")
    run.add_argument("--judge", action="store_true", help="Score against gold_answers after QA")
    args = parser.parse_args()

    os.umask(0o077)
    try:
        if args.command == "index":
            manifest = build_index(args.corpus.resolve(), args.index.resolve())
            print(json.dumps({k: manifest[k] for k in ("documents", "chunk_count", "build_seconds")}, indent=2))
            return 0
        rg = shutil.which(args.rg or "rg")
        if rg is None:
            raise ValueError("ripgrep was not found. Install it or specify --rg /path/to/rg")
        summary = evaluate(args.corpus.resolve(), args.questions.resolve(), args.index.resolve(),
                           args.output.resolve(), Path(rg).resolve(), args.concurrency, args.judge)
        print(json.dumps(summary, indent=2))
        return 0 if (summary["successful_qa"] == summary["question_count"] and summary["qa_usage_complete"]
                     and (not args.judge or summary["accuracy_is_final"])) else 2
    except (OSError, ValueError, RuntimeError) as exc:
        message = str(exc)
        key = os.environ.get("RISE_API_KEY")
        if key:
            message = message.replace(key, "[REDACTED]")
        print(f"Error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
