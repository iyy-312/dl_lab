"""Frozen test protocol: serial CPU predictions, shared F1, then detector mAP."""
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import ROOT,read_json,write_json,digest


def main():
    baseline=ROOT/'.venv/Scripts/python.exe'
    training=ROOT/'.venv-train/Scripts/python.exe'
    outputs=ROOT/'experiments/predictions'
    models={name:ROOT/f'experiments/runs/yolo11n_{name}_seed42/weights/best.pt'
            for name in ('basic','augmented')}
    protocol=ROOT/'experiments/test_protocol_v1.json'
    if protocol.exists():
        raise SystemExit('Test protocol exists. Inspect prior outputs rather than overwriting the test run.')
    for name,weights in models.items():
        meta=read_json(ROOT/f'experiments/protocols/yolo11n_{name}_seed42.json')
        if not meta.get('completed_utc') or not weights.is_file():
            raise SystemExit(f'Finished training checkpoint required: {name}')
    write_json(protocol,{'started_utc':datetime.now(timezone.utc).isoformat(),
        'dataset_manifest_sha256':digest(ROOT/'data/gesture_v1/manifest.json'),
        'weights_sha256':{k:digest(v) for k,v in models.items()},
        'rules_pinch_close':.35,'yolo_conf':.5,'shared_match_iou':.5,
        'prediction_device':'cpu','shared_metrics':'fixed-IoU detection P/R/F1; not game success rate',
        'rule_decoder_priority':['pinch distance','open_palm','fist','victory'],
        'selection':'training/validation only; no tuning after this test protocol'})
    commands=[[str(baseline),'tools/predict_dataset.py','--backend','rules','--output',str(outputs/'rules.json')]]
    commands += [[str(training),'tools/predict_dataset.py','--backend','yolo','--weights',str(weights),
                  '--output',str(outputs/f'{name}.json')] for name,weights in models.items()]
    commands.append([str(baseline),'tools/compare_experiments.py','--predictions',
                     *[str(outputs/f'{name}.json') for name in ('rules','basic','augmented')]])
    commands += [[str(training),'tools/validate_detector.py','--weights',str(weights),'--split','test',
                  '--output',str(ROOT/f'experiments/detector_eval/{name}_test')]
                 for name,weights in models.items()]
    for i,command in enumerate(commands):
        print(f'STAGE {i+1}/{len(commands)}: {Path(command[1]).name}',flush=True)
        subprocess.run(command,cwd=ROOT,check=True)
    data=read_json(protocol);data['completed_utc']=datetime.now(timezone.utc).isoformat()
    write_json(protocol,data)
    print('Frozen test comparison completed.',flush=True)


if __name__=='__main__': main()
