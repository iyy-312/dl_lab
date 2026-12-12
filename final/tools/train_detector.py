"""Controlled YOLO11n fine-tuning: basic vs augmented; never trains on test data."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import ROOT,CLASSES,digest,read_json,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data/gesture_v1/dataset.yaml")
    p.add_argument("--experiment",choices=("basic","augmented"),default="basic")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--device",default="0")
    p.add_argument("--check",action="store_true",help="Check GPU + pretrained forward pass; no dataset or training")
    p.add_argument("--smoke",action="store_true",help="Synthetic-fixture plumbing check only; outputs go under tmp")
    a=p.parse_args()
    import torch,ultralytics
    from ultralytics import YOLO
    print(f"Python {platform.python_version()}, torch {torch.__version__}, Ultralytics {ultralytics.__version__}")
    if a.device!="cpu" and not torch.cuda.is_available(): p.error("CUDA unavailable; fix CUDA build or explicitly select --device cpu")
    if a.device!="cpu": print(f"GPU: {torch.cuda.get_device_name(0)}; CUDA runtime {torch.version.cuda}")
    if not a.check and not a.data.is_file(): p.error("Dataset not prepared. Capture, review and run prepare_dataset.py first.")
    if a.epochs<1 or a.batch<1 or a.imgsz<64: p.error("Invalid epochs/batch/imgsz")
    weights=ROOT/"models/yolo11n.pt"
    model=YOLO(str(weights))
    if a.check:
        import numpy as np
        model.predict(np.zeros((480,640,3),dtype=np.uint8),device=a.device,imgsz=a.imgsz,verbose=False)
        write_json(ROOT/"experiments/environment.json",{"python":sys.executable,"torch":torch.__version__,
            "ultralytics":ultralytics.__version__,"cuda_runtime":torch.version.cuda,
            "cuda_available":torch.cuda.is_available(),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "pretrained_sha256":digest(weights),"status":"forward check only; no fine-tuning performed"})
        print("PASS: pretrained model forward; no optimizer steps, no benchmark results.")
        return
    manifest=a.data.parent/"manifest.json"
    data=read_json(manifest)
    if a.smoke != (data.get("purpose")=="synthetic_smoke"):
        p.error("Synthetic smoke data must use --smoke; real datasets must not use --smoke")
    if data["classes"]!=CLASSES: p.error("Unexpected class schema")
    config=read_json(a.data)
    if (Path(config["path"]).resolve()!=a.data.parent.resolve()
            or config["train"]!="images/train" or config["val"]!="images/val"):
        p.error("Dataset config must use the reviewed train/val directories from prepare_dataset.py")
    for sample in data["samples"]:
        image=a.data.parent/"images"/sample["split"]/sample["name"]
        label=a.data.parent/"labels"/sample["split"]/Path(sample["name"]).with_suffix(".txt")
        if digest(image)!=sample["image_sha256"] or digest(label)!=sample["label_sha256"]:
            p.error("Exported dataset changed; create a new reviewed dataset version before training")
    if a.smoke:
        a.epochs,a.batch,a.imgsz=1,2,128
    name=f"yolo11n_{a.experiment}_seed{a.seed}"
    output_root=ROOT/"tmp/training_smoke"/str(time.time_ns()) if a.smoke else ROOT/"experiments"
    destination=output_root/"runs"/name
    if destination.exists(): p.error(f"Run exists, refusing overwrite: {destination}")
    # Both runs use the same initial weights, optimizer, schedule, split and seed.
    augmentation={"hsv_h":0.,"hsv_s":0.,"hsv_v":0.,"degrees":0.,"translate":0.,"scale":0.,
        "shear":0.,"perspective":0.,"flipud":0.,"fliplr":0.,"mosaic":0.,"mixup":0.,"copy_paste":0.,"bgr":0.}
    if a.experiment=="augmented":
        augmentation.update(hsv_h=.015,hsv_s=.4,hsv_v=.45,degrees=12.,translate=.08,scale=.25,shear=2.,fliplr=.5)
    options={"data":str(a.data.resolve()),"epochs":a.epochs,"batch":a.batch,"imgsz":a.imgsz,
        "device":a.device,"workers":0,"seed":a.seed,"deterministic":True,"optimizer":"AdamW",
        "lr0":.001,"lrf":.01,"patience":15,"amp":a.device!="cpu" and not a.smoke,"cache":False,
        "project":str(destination.parent),"name":name,"exist_ok":False,"plots":not a.smoke,
        "close_mosaic":0,**augmentation}
    record={"created_utc":datetime.now(timezone.utc).isoformat(),"experiment":a.experiment,
        "purpose":"synthetic smoke; not task evidence" if a.smoke else "task fine-tuning",
        "initial_weights":str(weights),"initial_sha256":digest(weights),"dataset_manifest_sha256":digest(manifest),
        "classes":CLASSES,"options":options,"torch":torch.__version__,"ultralytics":ultralytics.__version__,
        "gpu":torch.cuda.get_device_name(0) if a.device!="cpu" else "cpu",
        "source_sha256":{str(v.relative_to(ROOT)):digest(v) for v in [Path(__file__),ROOT/"research/common.py"]}}
    # Store separately: Ultralytics must create its own unique run directory.
    record_path=output_root/"protocols"/(name+".json")
    if record_path.exists(): p.error("Protocol already exists; inspect prior attempt before retrying")
    write_json(record_path,record)
    result=model.train(**options)
    record["completed_utc"]=datetime.now(timezone.utc).isoformat()
    record["validation_metrics"]={k:float(v) for k,v in result.results_dict.items()} if result else None
    record["test_used_for_training_or_selection"]=False
    write_json(record_path,record)
    print(f"{'SYNTHETIC SMOKE' if a.smoke else 'Training'} complete. Checkpoint: {destination/'weights/best.pt'}")
    print("Synthetic scores are not task results." if a.smoke else
          "Evaluate frozen final checkpoints on test using predict_dataset.py; do not tune on test results.")


if __name__=="__main__": main()
