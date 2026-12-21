"""Create source and adapter comparison images from palette-index frames."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
root=Path(r'\\wsl$\Ubuntu\home\cuibing\projects\ARCAGI3\pipeline-new')
out=root/'.local/artwork_preview'
palette=['#ffffff','#cccccc','#999999','#666666','#333333','#000000','#e53aa3','#ff4136','#ff851b','#0074d9','#33cccc','#2ecc40','#ffdc00','#800000','#8f42cc','#b28654']
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
def render(pixels):
    image=Image.new('RGB',(len(pixels[0]),len(pixels)))
    image.putdata([tuple(bytes.fromhex(palette[v][1:])) for row in pixels for v in row])
    return image.resize((512,512),Image.Resampling.NEAREST)
original=json.loads((out/'original_frames.json').read_text())['frames']
for i, frame in enumerate(original):
    render(frame['pixels']).save(out/f'original_{i+1}.png')
new_path=out/'adapter_frames.json'
if new_path.exists():
    adapted=json.loads(new_path.read_text())['frames']
    assert len(original)==len(adapted)
    sheet=Image.new('RGB',(1084,600*len(original)), '#f2f4f7')
    draw=ImageDraw.Draw(sheet)
    for i,(old,new) in enumerate(zip(original,adapted)):
        top=i*600
        draw.text((20,top+12),f'第 {i+1} 关 · 原版 LS20',font=font,fill='#111827')
        draw.text((552,top+12),f'第 {i+1} 关 · 新 adapter',font=font,fill='#111827')
        sheet.paste(render(old['pixels']),(20,top+58))
        sheet.paste(render(new['pixels']),(552,top+58))
        sheet.crop((0,top,1084,top+600)).save(out/f'comparison_{i+1}.png')
    sheet.save(out/'comparison_all.png')
print(str(out))
