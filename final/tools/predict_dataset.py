"""Produce comparable predictions on the same reviewed image split."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import ROOT,CLASSES,read_json,write_json,digest,landmark_box


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=("rules","yolo"),required=True)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/gesture_v1")
    p.add_argument("--split",choices=("val","test"),default="test")
    p.add_argument("--weights",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cpu",help="Use cpu for a shared CPU timing comparison")
    p.add_argument("--conf",type=float,default=.5)
    p.add_argument("--pinch-close",type=float,default=.35,help="Fixed rules threshold; choose on train/val only")
    a=p.parse_args()
    if a.output.exists(): p.error("Output exists; choose a new name to preserve experiment records")
    if not 0<a.conf<1: p.error("conf must lie between 0 and 1")
    manifest=a.dataset/"manifest.json"
    if not manifest.exists(): p.error("No reviewed dataset manifest. Capture/review/export first.")
    dataset=read_json(manifest)
    rows=[s for s in dataset["samples"] if s["split"]==a.split]
    if not rows: p.error("Requested split is empty")
    if dataset["classes"]!=CLASSES: p.error("Class schema differs")
    import cv2,numpy as np
    context=nullcontext()
    if a.backend=="rules":
        if a.device!="cpu": p.error("MediaPipe baseline uses CPU; use --device cpu")
        import mediapipe as mp
        from gesture_core import hand_features
        from gesture_control import MODEL
        context=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_hands=2,
            min_hand_detection_confidence=.6,min_hand_presence_confidence=.6))
    else:
        if not a.weights or not a.weights.is_file(): p.error("yolo backend requires a real fine-tuned --weights path")
        from ultralytics import YOLO
        model=YOLO(str(a.weights))
        if [model.names[i] for i in range(len(model.names))]!=CLASSES:
            p.error("Checkpoint classes are not the four task classes; COCO pretrained weights are not a fine-tuned detector")
    predictions=[]
    with context as landmarker:
        def infer(frame):
            h,w=frame.shape[:2]
            boxes=[]
            if a.backend=="rules":
                result=landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
                for hand in result.hand_landmarks:
                    _,ratio,gesture=hand_features(hand,w,h)
                    cls=0 if ratio<=a.pinch_close else {"ESC":1,"neutral":2,"E":3}.get(gesture)
                    bbox=landmark_box(hand)
                    if cls is not None and bbox:
                        boxes.append({"cls":cls,"xyxy":bbox,"conf":1.0})
            else:
                result=model.predict(frame,conf=a.conf,imgsz=640,device=a.device,verbose=False)[0]
                if result.boxes is not None:
                    for cls,conf,coords in zip(result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.xyxyn.cpu().tolist()):
                        boxes.append({"cls":int(cls),"conf":float(conf),"xyxy":coords})
            return boxes
        for _ in range(3): infer(np.zeros((480,640,3),np.uint8))
        for i,item in enumerate(rows):
            image=a.dataset/"images"/a.split/item["name"]
            label=a.dataset/"labels"/a.split/Path(item["name"]).with_suffix(".txt")
            if digest(image)!=item["image_sha256"] or digest(label)!=item["label_sha256"]:
                p.error("Dataset changed since export; do not evaluate against a stale manifest")
            frame=cv2.imread(str(image))
            if frame is None: p.error(f"Unreadable image: {image}")
            start=time.perf_counter(); boxes=infer(frame); elapsed=(time.perf_counter()-start)*1000
            predictions.append({"image":item["name"],"boxes":boxes,"pipeline_ms":elapsed})
            if (i+1)%25==0: print(f"{i+1}/{len(rows)}",flush=True)
    write_json(a.output,{"backend":a.backend,"split":a.split,"classes":CLASSES,
        "dataset_manifest_sha256":digest(manifest),"device":a.device,"conf":a.conf,
        "pinch_close":a.pinch_close if a.backend=="rules" else None,
        "weights_sha256":digest(a.weights) if a.weights else None,
        "timing_scope":"preprocess + inference + boxes; excludes model initialization, image disk I/O and game input",
        "rules_confidence":"constant 1.0; no learned gesture confidence" if a.backend=="rules" else None,
        "images":predictions})
    print(f"Wrote predictions from supplied dataset: {a.output}")


if __name__=="__main__": main()
