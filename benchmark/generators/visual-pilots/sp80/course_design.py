"""Three original maps centered on splitting and placing streams."""
from run_sp80 import board, part


def make_levels():
    return [
        board("single-fork", baffles=[part("bar", 3, 7, 3, 1)],
              sources=[6], cups=[(4, 12), (8, 12)], moves=18),
        board("cascade", baffles=[part("bar", 4, 5, 3, 1), part("bar", 10, 9, 4, 1)],
              sources=[7], cups=[(5, 12), (8, 12), (13, 12)], moves=22),
        board("opposed-headwaters", baffles=[part("bar", 0, 6, 4, 1), part("bar", 16, 9, 4, 1)],
              sources=[4, 14], cups=[(1, 16), (6, 16), (12, 16), (17, 16)],
              size=20, turns=1, moves=26),
    ]
