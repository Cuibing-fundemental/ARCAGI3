"""Create a tiny, non-benchmark log for testing the JSON-to-LoRA path."""
import json
from pathlib import Path
import numpy as np


def main():
    actions=[4,4,2,2,3,3,1,1]*3
    x=y=20
    frames=[]
    for a in actions+[0]:
        grid=np.zeros((64,64),np.uint8)
        grid[y:y+3,x:x+3]=8
        frames.append(grid.tolist())
        x+={3:-4,4:4}.get(a,0)
        y+={1:-4,2:4}.get(a,0)
    Path("example.json").write_text(json.dumps({"episodes":[dict(actions=actions,frames=frames)]},separators=(",",":")))


if __name__=="__main__":
    main()
