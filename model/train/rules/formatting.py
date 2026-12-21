"""Observation format and rule serialization. No engine or label access."""
LABELS = "ABC"
KINDS = ("effect", "object", "goal")
KEYS = "HJKMPRT"
TASK = {
    "effect": "For each channel, compare its signed change (before>after denotes after minus before).",
    "object": "Each entry counts pixels that entered or left that color mask. Compare these counts.",
    "goal": "Compare the two pre-action states within each level. Win means the next action clears that level. Live means it does not. Do not use the next screen.",
}


def prompt(kind, names, labels, rows):
    focus, control = labels
    lead = ("You infer reusable rules of an anonymous 64x64 grid game from recorded transitions. "
            "Measurements use the interior 56x56 pixels. Colors are numeric. Coordinates grow right and down. "+TASK[kind]+"\n"
            f"Find the single channel that most consistently separates {focus} from {control}. "
            f"For each pair, higher means greater for {focus}, lower means smaller for {focus}. "
            "Count wins minus losses, ties count zero. Choose the largest absolute margin. "
            "Start with the channel letter (A, B or C), a space, and higher or lower. "
            "Then write a short English rule with its evidence and scope.\n")
    lead += "Channels in order: " + " | ".join(l+" = "+n for l,n in zip(LABELS,names)) + "\n"
    return lead + ("\n".join(rows) if rows else "No trajectory observations available.") + "\nRule:"


def clause(kind, name, labels, direction):
    a,b=labels
    if kind == "effect":
        return f"The signed change in {name} tends to be {direction} for {a} than for {b}."
    if kind == "object":
        return f"{a} tends to affect {'more' if direction=='higher' else 'fewer'} pixels of {name} than {b}."
    return f"Just before a winning move, {name} tends to be {direction} than in the comparison state."


def target(kind, names, labels, col, sign, wins, total):
    word = "higher" if sign > 0 else "lower"
    return (f"{LABELS[col]} {word}\n" + clause(kind,names[col],labels,word)
            + f" Supported in {wins} of {total} pairs. Other levels may differ.")
