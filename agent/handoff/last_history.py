"""Build observable histories and natural-language rule requests for a grid-game agent."""
from functools import lru_cache
import hashlib
import numpy as np
from perception import build, action_text, prompt

HORIZON = 9
RULE_REQUEST = (
    "Infer one local rule from the observed grid game history below. "
    "U D L R are direction keys, S activates, Z undoes. (x,y) on cN means clicking color N. "
    "Each event gives color IDs, pixel counts and rounded centers before > after (cN:count@x,y). "
    "Right increases x, down increases y. Use a relationship supported by past events. "
    "Write exactly ONE short English sentence in this form: After ACTION, color NUMBER EFFECT. "
    "Use one observed key letter or 'clicking color NUMBER' as ACTION. "
    "Choose one EFFECT: moves left, moves right, moves up, moves down, gains pixels, loses pixels. "
    "Use color IDs 0 to 15 only. Use an action seen in history. If no action is observed, say 'No action observed yet.' "
    "Do not choose a move or give explanations.\n"
)


@lru_cache(maxsize=12000)
def frame_stats(pixels):
    frame = np.frombuffer(pixels, dtype=np.uint8)
    n = np.bincount(frame, minlength=16)
    pos = np.arange(frame.size)
    x = np.rint(np.bincount(frame, weights=pos % 64, minlength=16) / n.clip(1)).astype(int)
    y = np.rint(np.bincount(frame, weights=pos // 64, minlength=16) / n.clip(1)).astype(int)
    return tuple((int(a), int(b), int(c)) for a, b, c in zip(n,x,y))


def cell(t):
    return f"{t[0]}@{t[1]},{t[2]}" if t[0] else "absent"


def event(before, action, after):
    assert before.shape == after.shape == (64,64)
    label = action_text(action)
    if action >= 4096:
        label += f" on c{int(before[action//64%64,action%64])}"
    changed = before != after
    if not changed.any():
        return f"{label}: unchanged"
    left = frame_stats(before.tobytes())
    right = frame_stats(after.tobytes())
    impact = np.bincount(np.r_[before[changed],after[changed]],minlength=16)
    order = sorted(np.flatnonzero(impact),key=lambda j:(left[j]==right[j],max(left[j][0],right[j][0])>1100,-int(impact[j]),int(j)))
    terms = []
    for c in order[:3]:
        if left[c] != right[c]:
            terms.append(f"c{c}:{cell(left[c])}>{cell(right[c])}")
        else:
            terms.append(f"c{c} changed {impact[c]} pixels")
    return f"{label}: "+" ".join(terms)


def transcript(frames, history):
    assert len(frames) == len(history) + 1
    first = max(0, len(history)-HORIZON)
    return "\n".join(event(frames[t],history[t],frames[t+1]) for t in range(first,len(history))) or "No move observed yet."


def rule_prompt(frames, history):
    cells = frame_stats(frames[-1].tobytes())
    board = " ".join(f"c{j}:{cell(t)}" for j,t in enumerate(cells) if t[0])
    labels=[]
    for i in range(max(0,len(history)-HORIZON),len(history)):
        a=history[i]
        name=action_text(a) if a<4096 else "clicking color "+str(int(frames[i][a//64%64,a%64]))
        if name not in labels:
            labels.append(name)
    seen=" | ".join(labels) or "none"
    return RULE_REQUEST + transcript(frames,history) + "\nCurrent: " + board + "\nActions seen: " + seen + "\nRule:"


def action_prompt(row, rule):
    return prompt(row,rule).replace("Rules from demos:","Rule inferred from play history:")


def snapshot(e):
    row = build(e.key,e.frames,e.history,e.legal())
    question = rule_prompt(e.frames,e.history)
    return row,question


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()
