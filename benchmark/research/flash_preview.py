import json,re,struct,zlib
from pathlib import Path
pixels=json.loads(Path('.local/flash_render_preview.json').read_text())
web=Path('web/app.ts').read_text(); colors=re.search(r'const palette = \[(.*?)\];',web).group(1)
palette=[bytes.fromhex(c[1:]) for c in re.findall(r'#[0-9a-fA-F]{6}',colors)]
raw=b''.join((b'\x00'+b''.join(palette[v]*8 for v in row))*8 for row in pixels)
def chunk(kind,data):return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',512,512,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
Path('.local/flash_render_preview.png').write_bytes(png)
print('Saved .local/flash_render_preview.png')
