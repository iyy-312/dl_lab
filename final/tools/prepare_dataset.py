"""Export only reviewed samples, preserving fixed capture-session splits."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import ROOT, CLASSES, reviewed_samples, write_json, review_progress


def prepare(source, output, held_out_person=None):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a new version directory: {output}")
    decisions = {}
    for path in sorted(Path(source).glob('*/metadata.json')):
        progress=review_progress(path.parent)
        if progress['pending']:
            raise ValueError(f"Complete review/exclusion decisions first: {path.parent.name} has {len(progress['pending'])} pending images")
        decisions[path.parent.name]={k:len(progress[k]) for k in ('approved','excluded','pending')}
    samples = reviewed_samples(source)
    if held_out_person:
        people = {s["person"] for s in samples if s["split"]=="test"}
        if people != {held_out_person} or any(s["person"]==held_out_person and s["split"]!="test" for s in samples):
            raise ValueError("Held-out person must appear exclusively in test; all test images must belong to that person.")
    stats = {}
    for split in ("train","val","test"):
        rows = [s for s in samples if s["split"]==split]
        counts = Counter(CLASSES[b["cls"]] for s in rows for b in s["boxes"])
        if not rows or any(counts[c]==0 for c in CLASSES):
            raise ValueError(f"Each split needs all four classes; {split} has {dict(counts)}")
        stats[split] = {"images":len(rows),"boxes_by_class":dict(counts),
                        "negative_images":sum(not s["boxes"] for s in rows),
                        "sessions":sorted({s["session"] for s in rows}),
                        "people":sorted({s["person"] for s in rows}),
                        "conditions":dict(Counter(s["condition"] for s in rows))}
    # Validate completely before creating the destination. Never delete prior datasets.
    output.mkdir(parents=True)
    for s in samples:
        name = f"{s['session']}__{Path(s['image']).name}"
        s["name"] = name
        image = output/"images"/s["split"]/name
        label = output/"labels"/s["split"]/Path(name).with_suffix(".txt")
        image.parent.mkdir(parents=True,exist_ok=True); label.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(s["image"],image); shutil.copy2(s["label"],label)
    write_json(output/"dataset.yaml",{"path":output.as_posix(),"train":"images/train",
                                      "val":"images/val","test":"images/test","names":CLASSES})
    write_json(output/"manifest.json",{"classes":CLASSES,"split_policy":"fixed capture sessions; human-reviewed labels",
                "held_out_person":held_out_person,"review_decisions":decisions,"stats":stats,"samples":samples})
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"data/raw")
    p.add_argument("--output",type=Path,default=ROOT/"data/gesture_v1")
    p.add_argument("--held-out-person")
    a=p.parse_args()
    try: stats=prepare(a.source,a.output,a.held_out_person)
    except ValueError as e: p.exit(1,f"Dataset not exported: {e}\n")
    print(stats)
    print(f"Dataset ready: {a.output / 'dataset.yaml'}")


if __name__=="__main__": main()
