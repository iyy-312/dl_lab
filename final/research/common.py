import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["pinch", "open_palm", "fist", "victory"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_labels(text):
    result = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"YOLO label must have 5 fields: {line}")
        cls = int(fields[0])
        x, y, w, h = map(float, fields[1:])
        if not 0 <= cls < len(CLASSES) or not all(math.isfinite(v) for v in (x,y,w,h)):
            raise ValueError(f"Invalid class or non-finite box: {line}")
        if (w <= 0 or h <= 0 or x-w/2 < -1e-6 or y-h/2 < -1e-6
                or x+w/2 > 1+1e-6 or y+h/2 > 1+1e-6):
            raise ValueError(f"Box is empty or outside image: {line}")
        result.append({"cls":cls,"xyxy":[x-w/2,y-h/2,x+w/2,y+h/2]})
    return result


def format_labels(boxes):
    lines = []
    for box in boxes:
        x1,y1,x2,y2 = box["xyxy"]
        lines.append(f"{box['cls']} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}")
    text = "\n".join(lines) + ("\n" if lines else "")
    parse_labels(text)
    return text


def landmark_box(hand, padding=.025):
    x1 = max(0, min(p.x for p in hand)-padding)
    y1 = max(0, min(p.y for p in hand)-padding)
    x2 = min(1, max(p.x for p in hand)+padding)
    y2 = min(1, max(p.y for p in hand)+padding)
    return [x1,y1,x2,y2] if x2>x1 and y2>y1 else None


def review_progress(folder):
    folder = Path(folder)
    images = sorted((folder / "images").glob("*.jpg"))
    reviews = read_json(folder / "reviews.json") if (folder / "reviews.json").exists() else {}
    excluded = read_json(folder / "excluded.json") if (folder / "excluded.json").exists() else {}
    approved, rejected, pending = [], [], []
    for image in images:
        image_hash = digest(image)
        label = folder / "labels" / image.with_suffix(".txt").name
        record = reviews.get(image.name, {})
        valid = False
        if label.is_file() and record.get("image_sha256") == image_hash and record.get("label_sha256") == digest(label):
            try:
                boxes = parse_labels(label.read_text(encoding="utf-8"))
                valid = bool(boxes) != bool(record.get("negative", False))
            except ValueError:
                pass
        if valid:
            approved.append(image.name)
        elif excluded.get(image.name, {}).get("image_sha256") == image_hash:
            rejected.append(image.name)
        else:
            pending.append(image.name)
    return {"total": len(images), "approved": approved, "excluded": rejected, "pending": pending}


def reviewed_samples(source):
    """Ground truth must have explicit human review and unchanged image/label hashes."""
    samples = []
    hashes = {}
    for metadata in sorted(Path(source).glob("*/metadata.json")):
        session = metadata.parent
        meta = read_json(metadata)
        if meta.get("split") not in ("train","val","test"):
            raise ValueError(f"Missing/invalid fixed session split: {metadata}")
        if not meta.get("person") or not meta.get("condition"):
            raise ValueError(f"Missing person or condition: {metadata}")
        reviews_path = session / "reviews.json"
        if not reviews_path.exists():
            continue
        for name, review in read_json(reviews_path).items():
            if Path(name).name != name or not name.lower().endswith(".jpg"):
                raise ValueError(f"Invalid reviewed filename: {name}")
            image, label = session/"images"/name, session/"labels"/Path(name).with_suffix(".txt")
            if not image.is_file() or not label.is_file():
                raise ValueError(f"Reviewed sample is missing image/label: {image}")
            image_hash, label_hash = digest(image), digest(label)
            if review.get("image_sha256") != image_hash or review.get("label_sha256") != label_hash:
                raise ValueError(f"Sample changed after review; review again: {image}")
            boxes = parse_labels(label.read_text(encoding="utf-8"))
            if not boxes and review.get("negative") is not True:
                raise ValueError(f"Empty label requires explicit negative approval: {image}")
            if boxes and review.get("negative"):
                raise ValueError(f"Positive image marked negative: {image}")
            previous = hashes.get(image_hash)
            if previous and previous["split"] != meta["split"]:
                raise ValueError(f"Exact duplicate across splits: {previous['image']} and {image}")
            if previous:
                continue  # Deduplicate exact copies within the same split.
            item = {"image":str(image.resolve()),"label":str(label.resolve()),"session":session.name,
                    "person":meta["person"],"condition":meta["condition"],"split":meta["split"],
                    "image_sha256":image_hash,"label_sha256":label_hash,"boxes":boxes}
            hashes[image_hash] = item
            samples.append(item)
    if not samples:
        raise ValueError("No human-reviewed samples. Capture and review images first.")
    return samples


def iou(a,b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/area if area>0 else 0


def summarize_predictions(samples, predictions, threshold=.5):
    """Shared fixed-IoU evaluation. Wrong classes count as both FP and FN."""
    counts = [[0,0,0] for _ in CLASSES]  # TP FP FN
    confusion = [[0]*(len(CLASSES)+1) for _ in range(len(CLASSES)+1)]
    for item in samples:
        truth = item["boxes"]
        detections = predictions[item["name"]]["boxes"]
        # Class-aware greedy matching by descending prediction confidence.
        used = set()
        for pred in sorted(detections,key=lambda p:p.get("conf",1),reverse=True):
            cls = pred["cls"]
            options = [(iou(pred["xyxy"],gt["xyxy"]),j) for j,gt in enumerate(truth)
                       if j not in used and gt["cls"] == cls]
            overlap,j = max(options,default=(0,-1))
            if overlap>=threshold:
                used.add(j); counts[cls][0]+=1
            else:
                counts[cls][1]+=1
        for j,gt in enumerate(truth):
            if j not in used: counts[gt["cls"]][2]+=1
        # Separate localization-first matching for an explanatory confusion matrix.
        pairs = sorted([(iou(p["xyxy"],g["xyxy"]),i,j) for i,p in enumerate(detections)
                        for j,g in enumerate(truth)],reverse=True)
        used_p,used_g = set(),set()
        for overlap,i,j in pairs:
            if overlap>=threshold and i not in used_p and j not in used_g:
                confusion[truth[j]["cls"]][detections[i]["cls"]]+=1
                used_p.add(i); used_g.add(j)
        for i,p in enumerate(detections):
            if i not in used_p: confusion[-1][p["cls"]]+=1
        for j,g in enumerate(truth):
            if j not in used_g: confusion[g["cls"]][-1]+=1
    def metrics(tp,fp,fn):
        precision = tp/(tp+fp) if tp+fp else 0
        recall = tp/(tp+fn) if tp+fn else 0
        return {"tp":tp,"fp":fp,"fn":fn,"precision":precision,"recall":recall,
                "f1":2*precision*recall/(precision+recall) if precision+recall else 0}
    per_class = {name:metrics(*values) for name,values in zip(CLASSES,counts)}
    total = metrics(*(sum(c[i] for c in counts) for i in range(3)))
    return {"micro":total,"macro_f1":sum(v["f1"] for v in per_class.values())/len(CLASSES),
            "per_class":per_class,"confusion_true_rows_pred_columns":confusion,
            "confusion_labels":CLASSES+["background"],"iou_threshold":threshold}
