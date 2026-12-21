"""ARC adapter scaffold; keep all rule logic in the injected GameBase."""
from pipeline_new.adapter_base import AdapterBase, Frame
from pipeline_new.game_base import GameBase, LevelSpec, StateBase


class Adapter(AdapterBase):
    def render_state(self, state: StateBase, level: LevelSpec) -> Frame:
        raise NotImplementedError("Render a clear state-consistent 64x64 palette frame")


def create_adapter(game: GameBase, levels: list[LevelSpec], seed: int = 0) -> Adapter:
    return Adapter(game, levels, seed)
