from pathlib import Path
import json,os,sys

def dispatch(script):
    root=Path(script).resolve().parents[1]
    active=(root/'active-preset.json')
    name=os.environ.get('ARC_9B_PRESET') or (json.loads(active.read_text())['name'] if active.is_file() else 'direct-action')
    if name not in {'trajectory-rules-v1','direct-action'}:raise ValueError('Unknown 9B preset: '+name)
    old=Path(script).resolve()
    routes={'smoke.py':'check_preset.py'}
    new=root/'presets'/name/'src'/routes.get(old.name,old.name)
    target=old if name=='direct-action' else new
    if sys.argv[1:]==['--show-preset']:
        print(json.dumps({'preset':name,'entry':str(target)},indent=2));raise SystemExit()
    if name=='direct-action':return
    if not target.is_file():raise FileNotFoundError(target)
    os.chdir(target.parents[1])
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.execv(sys.executable,[sys.executable,'-u',str(target),*sys.argv[1:]])
