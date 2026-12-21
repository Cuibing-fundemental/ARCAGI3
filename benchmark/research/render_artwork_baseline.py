"""Render source LS20 initial frames for an independent visual comparison."""
from pathlib import Path
from pipeline_new.common import load_module, write_json
from pipeline_new.visual_assets import PALETTE

root=Path.cwd()
out=root/'.local/artwork_preview'
out.mkdir(exist_ok=True)
module=load_module(root/'examples/ls20/source/ls20.py')
frames=[]
for index in range(len(module.levels)):
    game=module.Ls20()
    game.set_level(index)
    frame=game.camera.render(game.current_level.get_sprites())
    frames.append({'index':index,'name':game.current_level.name,'pixels':frame.tolist()})
write_json(out/'original_frames.json',{'frames':frames})
print({'frames':len(frames),'output':str(out)})

