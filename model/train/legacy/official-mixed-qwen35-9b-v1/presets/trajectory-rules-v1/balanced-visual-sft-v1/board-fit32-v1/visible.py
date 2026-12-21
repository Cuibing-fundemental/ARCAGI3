"""Single-screen movement witness for two-candidate corridor decisions."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
DELTA={1:(-1,0),2:(1,0),3:(0,-1),4:(0,1)}
def img(s):
    return np.frombuffer(bytes.fromhex(s),np.uint8).reshape(64,64)
def witness(row):
    family=row["key"].split("-")[0]
    if family not in ("ls20","g50t"):return None
    if family=="g50t":
        token=np.full((5,5),9);token[2,2]=5
        stride, floor,wall=6,5,0
    else:
        token=np.full((5,5),9);token[:2]=12
        stride, floor,wall=5,3,4
    def cell(board,y,x,action):
        dy,dx=DELTA[action]
        y+=dy*stride;x+=dx*stride
        return int(board[y,x]) if 0<=y<64 and 0<=x<64 else -1
    evidence={}
    for side in ("repeat","switch"):
        r=row[side];board=img(r["board"]);correct=img(r["correct"]["grid"]);wrong=img(r["other"]["grid"])
        if not np.array_equal(board[:60],wrong[:60]) or np.array_equal(board[:60],correct[:60]):return None
        positions=np.argwhere((sliding_window_view(board[:60],token.shape)==token).all(axis=(-1,-2)))
        if len(positions)!=1:return None
        y,x=map(int,positions[0]+2)
        a,b=row["a"],row["b"]
        tiles=[cell(board,y,x,k) for k in (a,b)]
        expected=[floor,wall] if side=="repeat" else [wall,floor]
        if tiles!=expected:return None
        action=a if side=="repeat" else b
        dy,dx=DELTA[action];top=y-2+stride*dy;left=x-2+stride*dx
        if not np.array_equal(correct[top:top+5,left:left+5],token):return None
        evidence[side]=dict(center=[y,x],candidate_center_colors=tiles,step=stride,
                             floor_color=floor,wall_color=wall)
    return evidence

