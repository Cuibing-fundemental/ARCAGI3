"""Small explicit test fixtures, never real-game acceptance artifacts."""
from pathlib import Path

from pipeline_new.common import write_json
from pipeline_new.models import Budget
from pipeline_new.actions import write_actions

DOMAIN_CODE = '''from dataclasses import dataclass
from pipeline_new.game_base import GameBase, GameStatus, StateBase
@dataclass(frozen=True)
class State(StateBase):
    x: int
    goal: int
    width: int
    def to_json(self): return {"x":self.x,"goal":self.goal,"width":self.width}
class Domain(GameBase[State]):
    deterministic = True
    complete_finite_model = True
    def initial_game(self, level, seed):
        return State(level["initial"]["x"], level["goals"][0]["x"], level["width"])
    def get_actions(self, state):
        return () if self.is_terminal(state) else (3, 4)
    def transition(self, state, action):
        if self.is_terminal(state): return state
        return State(max(0,min(state.width-1,state.x+(-1 if action==3 else 1))),state.goal,state.width)
    def get_status(self, state): return GameStatus.WON if state.x==state.goal else GameStatus.RUNNING
    def validate_level(self, level): return [] if 0<=level["initial"]["x"]<level["width"] and 0<=level["goals"][0]["x"]<level["width"] else ["Outside map"]
    def exposed_rules(self, level): return ("move","goal")
    def triggered_rules(self, state, action, next_state):
        return (("move",) if state.x!=next_state.x else ())+(("goal",) if next_state.x==next_state.goal and state.x!=state.goal else ())
def create_game(): return Domain()
'''

ADAPTER_CODE = '''from arcengine import ActionInput,GameAction
from pipeline_new.adapter_base import AdapterBase
class Adapter(AdapterBase):
    def render_state(self, state, level):
        pixels=[[5]*64 for _ in range(64)]
        pixels[0][state.goal]=11
        pixels[0][state.x]=9
        return pixels
    def from_arc_action(self, arc_action): return arc_action.id.value
    def to_arc_action(self, action): return ActionInput(id=GameAction.from_id(action))
def create_adapter(game, levels, seed): return Adapter(game, levels, seed)
'''

SOURCE_CODE = '''from arcengine import ARCBaseGame,Camera,Level,Sprite
class OriginalGame(ARCBaseGame):
    def __init__(self,width=3,goal=2):
        self.width=width;self.goal=goal
        sprites=[Sprite([[9]],name="actor"),Sprite([[11]],name="goal",x=goal)]
        super().__init__("fixture",[Level(sprites,grid_size=(64,64))],Camera(background=5),available_actions=[3,4])
    def on_set_level(self,level): self.x=0
    def step(self):
        if self.action.id.value!=0: self.x=max(0,min(self.width-1,self.x+(-1 if self.action.id.value==3 else 1)))
        self.current_level.get_sprites_by_name("actor")[0].set_position(self.x,0)
        if self.x==self.goal: self.win()
        self.complete_action()
'''

def level(name="original", width=3):
    return {"id": name, "width": width, "height": 1,
            "entities": [{"id": "player", "type": "player", "position": [0, 0], "properties": {}, "rule_ids": ["move"]},
                         {"id": "goal", "type": "target", "position": [width-1, 0], "properties": {}, "rule_ids": ["goal"]}],
            "initial": {"x": 0}, "goals": [{"x": width-1}], "rule_ids": ["move", "goal"], "data": {}}


def prepare(root: Path, *, require_search_actions=False):
    source = root / "source"; source.mkdir()
    (source / "game.py").write_text(SOURCE_CODE)
    inputs = {}
    for stage in range(1, 8):
        path = root / f"stage{stage}"; path.mkdir(); inputs[str(stage)] = str(path)
    rules = []
    for rule_id in ["move", "goal"]:
        rules.append({"id": rule_id, "description": "Fixture rule",
                      "condition": "Fixture condition", "state_changes": ["Update state"], "execution_order": len(rules),
                      "dependencies": [], "boundary_cases": ["Map boundary"], "status": "supported", "reachable": True,
                      "exposure_entity_types": ["player" if rule_id == "move" else "target"]})
    for kind in ["core", "additional"]:
        write_json(Path(inputs["1"]) / (kind + "_rules.json"), {"schema_version": "pipeline-new/rules/v1", "game_id": "fixture", "kind": kind, "rules": rules if kind == "core" else []})
    write_json(Path(inputs["1"]) / "maps.json", {"schema_version": "pipeline-new/maps/v1", "game_id": "fixture",
               "entity_types": {"player": {}, "target": {}}, "assets": {}, "maps": [level()]})
    write_json(Path(inputs["2"]) / "map_protocol.json", {
        "schema_version": "pipeline-new/map-protocol/v1", "game_id": "fixture",
        "description": "A logical line puzzle, independent of the original engine.",
        "map_schema": {"type": "object", "properties": {
            "id": {"type": "string", "minLength": 1}, "width": {"type": "integer", "minimum": 1},
            "height": {"type": "integer", "minimum": 1}, "entities": {"type": "array", "items": {
                "type": "object", "properties": {"type": {"enum": ["player", "target"]}}, "required": ["type"]}},
            "initial": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
            "goals": {"type": "array", "minItems": 1, "items": {"type": "object", "properties": {
                "x": {"type": "integer"}}, "required": ["x"]}},
            "rule_ids": {"type": "array"}, "data": {"type": "object"}},
            "required": ["id", "width", "height", "entities", "initial", "goals"], "additionalProperties": False},
        "rule_bindings": {"move": {"description": "Movement is available for maps with a starting position.",
                "exposure_schema": {"required": ["initial"]}},
            "goal": {"description": "Targets expose the winning rule.", "exposure_schema": {"required": ["goals"],
                "properties": {"goals": {"type": "array", "minItems": 1}}}}},
        "variant_fields": ["/width", "/height", "/entities", "/initial", "/goals"],
        "unordered_fields": ["/entities"]})
    write_json(Path(inputs["2"]) / "example_maps.json", {"schema_version": "pipeline-new/example-maps/v1",
               "game_id": "fixture", "maps": [level()]})
    code = DOMAIN_CODE
    if require_search_actions:
        code = code.replace("    deterministic = True", """    deterministic = True
    search_actions_complete = True
    def search_actions(self, state):
        return self.get_actions(state)""")
    (Path(inputs["2"]) / "game.py").write_text(code)
    cases = []
    for rule_id in ["move", "goal"]:
        for kind in ["trigger", "non_trigger", "boundary"]:
            case_id = rule_id + "-" + kind
            path_name = "rule_paths/" + case_id + ".bin"
            actions = [3] if kind == "non_trigger" else [4, 4]
            write_actions(Path(inputs["2"]) / path_name, actions)
            positions = [0, 0] if kind == "non_trigger" else [0, 1, 2]
            expectations = []
            for index, x in enumerate(positions):
                events = [] if index == 0 or kind == "non_trigger" else (["move", "goal"] if x == 2 else ["move"])
                expectations.append({"state": {"x": x, "goal": 2, "width": 3},
                                     "status": "won" if x == 2 else "running", "triggered_rules": events})
            cases.append({"id": rule_id + "-" + kind, "description": "Movement respects the boundary and reaching the target wins.",
                          "map_id": "original", "kind": kind, "rule_ids": [rule_id],
                          "actions_file": path_name, "action_count": len(actions), "expectations": expectations})
    write_json(Path(inputs["2"]) / "rule_cases.json", {"schema_version": "pipeline-new/rule-cases/v1", "cases": cases})
    (Path(inputs["3"]) / "adapter.py").write_text(ADAPTER_CODE)
    write_json(Path(inputs["4"]) / "curriculum.json", {"schema_version": "pipeline-new/curriculum/v1", "game_id": "fixture", "stages": [
        {"id": "intro", "objectives": ["Reach target"], "prerequisites": [], "new_rules": [], "review_rules": [],
         "available_rules": ["move", "goal"], "map_constraints": ["Simple line"], "rationale": "Introduce movement"}]})
    write_json(Path(inputs["5"]) / "campaigns.json", {"schema_version": "pipeline-new/campaigns/v1", "game_id": "fixture", "seed": 0,
               "levels": [{"stage_id": "intro", "variant": variant, "required_rules": [], "map": level(variant, width)}
                          for variant, width in zip("ABC", [3, 4, 5])]})
    from pipeline_new.visual_assets import PALETTE
    write_json(Path(inputs["1"]) / "visual_assets.json", {
        "schema_version": "pipeline-new/visual-assets/v1", "game_id": "fixture",
        "summary": "Fixture visuals", "palette": PALETTE,
        "assets": {"player": {"description": "Player", "roles": ["player"], "usage": "Draw player", "pixels": [[9]]}},
        "bindings": [{"role": "player", "asset_ids": ["player"], "usage": "Draw current position"}]})
    ctx = {"game_id": "fixture", "source_root": str(source), "source_manifest": [], "inputs": inputs,
            "budget": Budget().model_dump(), "stage": 1, "work": inputs["1"],
            "require_search_actions": require_search_actions}

    if require_search_actions:
        from pipeline_new.course_visual import capture_probe
        write_json(Path(inputs["1"]) / "visual_probe.json", {
            "module": "game.py", "factory": "OriginalGame", "action": {"id": 4, "data": {}},
            "purpose": "The actor moves one cell right.", "region": [0, 0, 2, 1]})
        write_json(Path(inputs["2"]) / "visual_probe_map.json", level())
        capture_probe(ctx)

    from pipeline_new.runtime import search_all
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        search_all({**ctx, "stage": 5, "work": inputs["5"]})
    return ctx
