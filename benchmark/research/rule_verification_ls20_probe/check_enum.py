"""Check GameStatus enum values."""
import sys
from pipeline_new.game_base import GameStatus

print(f"GameStatus.RUNNING: {GameStatus.RUNNING}")
print(f"GameStatus.WON: {GameStatus.WON}")
print(f"GameStatus.LOST: {GameStatus.LOST}")
print(f"RUNNING.value: {GameStatus.RUNNING.value}")
print(f"WON.value: {GameStatus.WON.value}")
print(f"LOST.value: {GameStatus.LOST.value}")