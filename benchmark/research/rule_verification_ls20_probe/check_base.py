"""Check base class behavior."""
import sys
from pathlib import Path

work = Path(".")
sys.path.insert(0, str(work))

from pipeline_new.game_base import TracedGameBase, GameBase, LevelSpec, StateBase

# Check what attributes TracedGameBase has
print("TracedGameBase attributes:")
for attr in dir(TracedGameBase):
    if not attr.startswith('__'):
        print(f"  {attr}")

# Check GameBase
print("\nGameBase attributes:")
for attr in dir(GameBase):
    if not attr.startswith('__'):
        print(f"  {attr}")

# Check reset signature
import inspect
sig = inspect.signature(TracedGameBase.reset)
print(f"\nreset signature: {sig}")

# Look at the source
import pipeline_new.game_base as gb
src = inspect.getsource(gb.TracedGameBase.reset)
print(f"\nreset source:\n{src[:2000]}")