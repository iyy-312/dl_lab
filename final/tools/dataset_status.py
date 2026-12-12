"""Show capture/review progress and the next concrete command; never records data."""
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import ROOT,review_progress


def main():
    with (ROOT/"data/collection_plan.csv").open(encoding="utf-8") as f: plan=list(csv.DictReader(f))
    next_command=None
    python=ROOT/".venv/Scripts/python.exe"
    for row in plan:
        session=row["session"];folder=ROOT/"data/raw"/session
        progress=review_progress(folder)
        print(f"{session:4} {row['split']:5} {row['condition']:6} images={progress['total']:4} "
              f"approved={len(progress['approved']):4} excluded={len(progress['excluded']):4} pending={len(progress['pending']):4}")
        if next_command is None:
            if not progress['total']:
                resume=" --resume" if folder.exists() else ""
                next_command=(f'& "{python}" "{ROOT / "tools/capture_dataset.py"}" --session {session} '
                              f'--person {row["person"]} --split {row["split"]} --condition {row["condition"]}{resume}')
            elif progress['pending']:
                next_command=f'& "{python}" "{ROOT / "tools/review_dataset.py"}" --session {session}'
    if next_command is None: next_command=f'& "{python}" "{ROOT / "tools/prepare_dataset.py"}"'
    print("\nNext step:\n"+next_command)


if __name__=="__main__": main()
