"""Render reviewable original/adapter comparison panels from palette indices."""
from pathlib import Path
import json,sys
from PIL import Image,ImageDraw,ImageFont
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'reference_contract_run'
package=json.loads((out/'comparison_data.json').read_text());rows=package['maps']
label='重跑结果（未通过）' if package.get('status')=='in_progress' else '重跑结果'
palette=['ffffff','cccccc','999999','666666','333333','000000','e53aa3','ff4136','ff851b','0074d9','33cccc','2ecc40','ffdc00','800000','8f42cc','b28654']
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
def render(pixels,size):
 im=Image.new('RGB',(64,64));im.putdata([tuple(bytes.fromhex(palette[v])) for row in pixels for v in row]);return im.resize((size,size),Image.Resampling.NEAREST)
sheet=Image.new('RGB',(1092,324*((len(rows)+1)//2)),'#f0f3f7');d=ImageDraw.Draw(sheet)
for index,row in enumerate(rows):
 x=(index%2)*546;y=(index//2)*324;d.text((x+12,y+8),f'第 {index+1} 关：原版 / {label}',font=font,fill='#111827');sheet.paste(render(row['original'],256),(x+12,y+40));sheet.paste(render(row['adapter'],256),(x+278,y+40));d.text((x+12,y+300),f"差异像素：{row['pixels_different']} / 4096",font=small,fill='#374151')
 panel=Image.new('RGB',(1084,610),'#f0f3f7');p=ImageDraw.Draw(panel);p.text((20,12),f'第 {index+1} 关 · 原版',font=font,fill='#111827');p.text((552,12),f'第 {index+1} 关 · {label}',font=font,fill='#111827');panel.paste(render(row['original'],512),(20,52));panel.paste(render(row['adapter'],512),(552,52));p.text((20,578),f"差异像素：{row['pixels_different']} / 4096",font=small,fill='#374151');panel.save(out/f'comparison_{index+1}.png')
sheet.save(out/'comparison_overview.png');print('Rendered comparison panels.')
