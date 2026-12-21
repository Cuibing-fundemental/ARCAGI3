"""Extract key visual asset info - reads stage1 visual_assets.json directly."""
import json
from pathlib import Path

# Stage1 visual_assets.json is accessible via stage1 area
# We'll just print what we know from rules

print("=== Key Asset IDs from rules ===")
print("Wall tag: ihdgageizm")
print("Player shape: sfqyzhzkij")
print("Target: rjlbuycveu")
print("Shape switch: mkjdaccuuf (tag ttfwljgohq)")
print("Color switch: soyhouuebz")
print("Rotation switch: rhsxkxzdjz")
print("Time bonus: npxgalaybz")
print("Conveyor belt: gbvqrjtaqo")
print("Shape indicator: kvynsvxbpi")
print("Completion indicator: hoswmpiqkw")
print("Background: vjotnebuqo")
print("HUD token: wgmbtyhvbc")
print("Ghost indicator: ghizzeqtoh")
print("HUD background: eqatonpohu")
print()

# Shape patterns from rules
print("=== Shape patterns (6 shapes) ===")
print("0: gngifvjddu (diagonal line)")
print("1: fywfjzkxlm (vertical line)")
print("2: mkfbgalsbe (vertical bar)")
print("3: nnjhdcanjk (diagonal pattern)")
print("4: grcpfuizfp (corner pattern)")
print("5: ubspnhafvq (L-shape)")
print()

print("=== Color palette ===")
print("0: white, 1: light gray, 2: gray, 3: dark gray, 4: green")
print("5: black, 6: pink, 7: red, 8: orange, 9: blue")
print("10: teal, 11: green2, 12: yellow, 13: maroon, 14: purple, 15: brown")
print()

print("=== Color switch cycle (4 colors) ===")
print("0 -> blue(9), 1 -> purple(14), 2 -> orange(8), 3 -> cyan(12)")
print()

print("=== Rotation switch cycle (4 rotations) ===")
print("0: 0deg, 1: 90deg, 2: 180deg, 3: 270deg")
print()

print("=== Action mapping ===")
print("1: up, 2: down, 3: left, 4: right")
print("5,6: unused")