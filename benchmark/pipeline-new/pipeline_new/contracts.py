"""Public nominal contracts; matching method names alone is insufficient."""
from .game_base import Action, GameBase, GameStatus, JSONValue, LevelSpec, StateBase

# game.py exports create_game() returning a GameBase subclass.
# adapter.py exports create_adapter(game, levels, seed) returning an AdapterBase subclass.
# AdapterBase inherits the real ARCBaseGame and owns an isolated game session.
# rule_cases.json defines expected states, statuses, and rule events without a source oracle.
