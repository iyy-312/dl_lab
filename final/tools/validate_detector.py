"""Evaluate a task checkpoint with Ultralytics detection mAP, separate from shared F1."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import ROOT,CLASSES,read_json,write_json,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--data",type=Path,default=ROOT/"data/gesture_v1/dataset.yaml")
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--device",default="0")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not a.weights.is_file() or not a.data.is_file(): p.error("Need a real task checkpoint and prepared dataset")
    if a.output.exists(): p.error("Evaluation output exists; choose a new directory")
    from ultralytics import YOLO
    model=YOLO(str(a.weights))
    if [model.names[i] for i in range(len(model.names))]!=CLASSES: p.error("Checkpoint is not the four-class task model")
    manifest=a.data.parent/"manifest.json"; dataset=read_json(manifest)
    config=read_json(a.data)
    if Path(config["path"]).resolve()!=a.data.parent.resolve() or config[a.split]!=f"images/{a.split}":
        p.error("Dataset config does not match the exported evaluation split")
    for sample in dataset["samples"]:
        if sample["split"]!=a.split: continue
        image=a.data.parent/"images"/a.split/sample["name"]
        label=a.data.parent/"labels"/a.split/Path(sample["name"]).with_suffix(".txt")
        if digest(image)!=sample["image_sha256"] or digest(label)!=sample["label_sha256"]:
            p.error("Evaluation data changed after export")
    metrics=model.val(data=str(a.data.resolve()),split=a.split,device=a.device,imgsz=640,batch=8,
                      workers=0,plots=True,project=str(a.output.parent),name=a.output.name,exist_ok=False)
    write_json(a.output/"evaluation.json",{"split":a.split,"dataset_manifest_sha256":digest(manifest),
        "weights_sha256":digest(a.weights),"device":a.device,
        "mAP50":float(metrics.box.map50),"mAP50_95":float(metrics.box.map),
        "precision":float(metrics.box.mp),"recall":float(metrics.box.mr),
        "metrics":{k:float(v) for k,v in metrics.results_dict.items()}})
    print(f"Detector metrics saved: {a.output}. Test results must not be used for tuning.")


if __name__=="__main__": main()
