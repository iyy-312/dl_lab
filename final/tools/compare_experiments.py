"""Compare fixed-IoU precision/recall/F1 on identical reviewed images; no fabricated scores."""
import argparse
import csv
from pathlib import Path
import statistics
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import ROOT,CLASSES,read_json,write_json,digest,summarize_predictions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/gesture_v1")
    p.add_argument("--predictions",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,default=ROOT/"experiments/comparison_v1")
    a=p.parse_args()
    if a.output.exists(): p.error("Output exists; choose a new report version")
    dataset=read_json(a.dataset/"manifest.json"); fingerprint=digest(a.dataset/"manifest.json")
    reports={}; rows=[]; common_split=None
    for file in a.predictions:
        data=read_json(file)
        if data["dataset_manifest_sha256"]!=fingerprint or data["classes"]!=CLASSES:
            p.error(f"Different dataset/schema: {file}")
        if common_split is not None and data["split"]!=common_split: p.error("Cannot compare different splits")
        common_split=data["split"]
        samples=[s for s in dataset["samples"] if s["split"]==common_split]
        predictions={item["image"]:item for item in data["images"]}
        if len(predictions)!=len(data["images"]) or set(predictions)!={s["name"] for s in samples}:
            p.error(f"Missing, duplicate or extra prediction images: {file}")
        for item in data["images"]:
            for box in item["boxes"]:
                coords=box["xyxy"]
                if (not isinstance(box["cls"],int) or not 0<=box["cls"]<4 or len(coords)!=4
                        or not all(math.isfinite(v) for v in coords)
                        or not 0<=coords[0]<coords[2]<=1 or not 0<=coords[1]<coords[3]<=1
                        or not math.isfinite(box.get("conf",1))):
                    p.error("Invalid prediction schema")
        result=summarize_predictions(samples,predictions)
        conditions=sorted({s["condition"] for s in samples})
        result["by_condition"]={condition:summarize_predictions([s for s in samples if s["condition"]==condition],predictions)
                                 for condition in conditions}
        times=sorted(item["pipeline_ms"] for item in data["images"])
        result["pipeline_mean_ms"]=statistics.mean(times)
        result["pipeline_p95_ms"]=times[min(len(times)-1,int(.95*len(times)))]
        result["runtime_device"]=data["device"]
        result["source_predictions_sha256"]=digest(file)
        name=file.stem
        if name in reports: p.error("Prediction filenames need unique stems")
        reports[name]=result
        rows.append({"method":name,"precision":result["micro"]["precision"],"recall":result["micro"]["recall"],
                     "micro_f1":result["micro"]["f1"],"macro_f1":result["macro_f1"],
                     "pipeline_mean_ms":result["pipeline_mean_ms"],"device":data["device"]})
    write_json(a.output/"metrics.json",{"dataset_manifest_sha256":fingerprint,"split":common_split,"methods":reports})
    with (a.output/"comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(max(6,len(rows)*2),4))
    ax.bar([r["method"] for r in rows],[r["macro_f1"] for r in rows],color="#4c78a8")
    ax.set_ylim(0,1); ax.set_ylabel("Macro F1 (IoU >= 0.5)"); ax.tick_params(axis="x",labelrotation=15)
    fig.tight_layout(); fig.savefig(a.output/"macro_f1.png",dpi=180); plt.close(fig)
    for name,result in reports.items():
        fig,ax=plt.subplots(figsize=(6,5)); matrix=result["confusion_true_rows_pred_columns"]
        plot=ax.imshow(matrix,cmap="Blues"); fig.colorbar(plot,ax=ax)
        ax.set_xticks(range(5),CLASSES+["background"],rotation=35,ha="right")
        ax.set_yticks(range(5),CLASSES+["background"]); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(5):
            for j in range(5): ax.text(j,i,str(matrix[i][j]),ha="center",va="center")
        fig.tight_layout(); fig.savefig(a.output/(name+"_confusion.png"),dpi=180); plt.close(fig)
    print(f"Report written: {a.output}. Shared metrics are fixed-IoU F1, not mAP or game success rate.")


if __name__=="__main__": main()
