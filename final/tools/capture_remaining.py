"""Run remaining planned batches, waiting for SPACE in each capture window."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
POSES = {"pinch", "open_palm", "fist", "victory", "background"}


def finished(folder):
    path = folder / "frames.jsonl"
    if not path.is_file():
        return False
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return (POSES.issubset({r["prompt"] for r in rows})
            and (folder / "capture_complete.json").is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="s02")
    args = parser.parse_args()
    with (ROOT / "data/collection_plan.csv").open(encoding="utf-8") as stream:
        plan = list(csv.DictReader(stream))
    names = [row["session"] for row in plan]
    if args.start not in names:
        parser.error("Unknown start session")
    for row in plan[names.index(args.start):]:
        folder = ROOT / "data/raw" / row["session"]
        images = list((folder / "images").glob("*.jpg")) if folder.exists() else []
        if images:
            if finished(folder):
                print(f"Skipping complete batch {row['session']} ({len(images)} images).", flush=True)
                continue
            print(f"STOP: {row['session']} already contains images without a completion marker. "
                  "Inspect that partial batch before resuming; no files were overwritten.", flush=True)
            return 1
        print(f"NEXT {row['session']} | {row['split']} | lighting={row['condition']}. "
              "Adjust light/position first; SPACE starts saving. Q stops the queue.", flush=True)
        command = [sys.executable, "-u", str(ROOT / "tools/capture_dataset.py"),
                   "--session", row["session"], "--person", row["person"],
                   "--split", row["split"], "--condition", row["condition"]]
        if folder.exists():
            command.append("--resume")
        process = subprocess.run(command, cwd=ROOT)
        if process.returncode or not finished(folder):
            print(f"Queue stopped at {row['session']}; captured files are preserved.", flush=True)
            return process.returncode or 1
        time.sleep(.7)  # Let the previous process/driver release the webcam.
    print("All queued batches captured. Human label review is still required.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
