"""Open planned batches with pending review; stop safely when the user quits."""
import csv
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import ROOT,review_progress


def main():
    with (ROOT/'data/collection_plan.csv').open(encoding='utf-8') as stream:
        plan=list(csv.DictReader(stream))
    for row in plan:
        folder=ROOT/'data/raw'/row['session']
        progress=review_progress(folder)
        if not progress['total']:
            print(f"Missing capture: {row['session']}. Review queue stopped.",flush=True)
            return 1
        if not progress['pending']: continue
        print(f"REVIEW {row['session']}: {len(progress['pending'])} pending, "
              f"{len(progress['approved'])} approved, {len(progress['excluded'])} excluded.",flush=True)
        result=subprocess.run([sys.executable,'-u',str(ROOT/'tools/review_dataset.py'),
                               '--session',row['session']],cwd=ROOT)
        if result.returncode or review_progress(folder)['pending']:
            print("Review queue paused. Decisions are saved; rerun to continue.",flush=True)
            return result.returncode or 1
    print("All planned images have approval or exclusion decisions. Ready for dataset export.",flush=True)
    return 0


if __name__=='__main__': raise SystemExit(main())
