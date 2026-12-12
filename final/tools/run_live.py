"""Visible interactive preview, with logs persisted when launched without a console."""
import ctypes
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
(ROOT/'tmp').mkdir(exist_ok=True)
log=(ROOT/'tmp/live_test.log').open('w',encoding='utf-8',buffering=1)
os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
sys.stdout=sys.stderr=log
print(f'Live session elevated={bool(ctypes.windll.shell32.IsUserAnAdmin())}',flush=True)
try:
    from gesture_control import main
    main()
except Exception:
    traceback.print_exc()
    raise
