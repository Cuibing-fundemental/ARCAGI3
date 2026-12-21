"""Render deterministic comparison panels from engine palette-index frames."""
from pathlib import Path
import json,sys
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
out=root/'artwork_preview'
palette=['#ffffff','#cccccc','#999999','#666666','#333333','#000000','#e53aa3','#ff4136','#ff851b','#0074d9','#33cccc','#2ecc40','#ffdc00','#800000','#8f42cc','#b28654']
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
original=json.loads((out/'original_frames.json').read_text())['frames']
adapted=json.loads((out/'adapter_frames.json').read_text())['frames']
metrics=json.loads((out/'comparison_metrics.json').read_text())['maps']
def render(pixels,size):
 image=Image.new('RGB',(64,64));image.putdata([tuple(bytes.fromhex(palette[v][1:])) for row in pixels for v in row]);return image.resize((size,size),Image.Resampling.NEAREST)
sheet=Image.new('RGB',(1092,1296),'#f0f3f7');draw=ImageDraw.Draw(sheet)
for index,(old,new,row) in enumerate(zip(original,adapted,metrics)):
 x=(index%2)*546;y=(index//2)*324
 draw.text((x+12,y+8),f'第 {index+1} 关：原版 / 第三步',font=font,fill='#111827')
 sheet.paste(render(old['pixels'],256),(x+12,y+40));sheet.paste(render(new['pixels'],256),(x+278,y+40))
 draw.text((x+12,y+300),f"差异像素：{row['changed_pixels']} / 4096",font=small,fill='#374151')
 panel=Image.new('RGB',(1084,610),'#f0f3f7');p=ImageDraw.Draw(panel)
 p.text((20,12),f'第 {index+1} 关 · 原版 LS20',font=font,fill='#111827');p.text((552,12),f'第 {index+1} 关 · 第三步 adapter',font=font,fill='#111827')
 panel.paste(render(old['pixels'],512),(20,52));panel.paste(render(new['pixels'],512),(552,52));p.text((20,578),f"差异像素：{row['changed_pixels']} / 4096（原始调色板索引比较）",font=small,fill='#374151');panel.save(out/f'comparison_{index+1}.png')
sheet.save(out/'comparison_overview.png')
print('Rendered seven comparison panels and overview.')
