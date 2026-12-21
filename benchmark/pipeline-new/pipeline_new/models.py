from __future__ import annotations

from typing import Annotated, Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Rule(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    description: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    state_changes: list[str]
    execution_order: int = Field(ge=0)
    dependencies: list[str] = []
    boundary_cases: list[str] = Field(min_length=1)
    status: Literal["supported", "unknown", "conflict"]
    scope: Literal["logic", "presentation"] = "logic"
    reachable: bool
    exposure_entity_types: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def discard_legacy_source_refs(cls, value):
        # Older published rules remain usable without consulting their source.
        if isinstance(value, dict) and "source_refs" in value:
            return {key: item for key, item in value.items() if key != "source_refs"}
        return value


class RuleFile(Record):
    schema_version: Literal["pipeline-new/rules/v1"]
    game_id: str = Field(min_length=1)
    kind: Literal["core", "additional"]
    rules: list[Rule]


class Entity(Record):
    id: str
    type: str
    position: tuple[int, int]
    properties: dict[str, Any] = {}
    rule_ids: list[str] = []


class MapSpec(Record):
    id: str = Field(min_length=1)
    width: int = Field(ge=1, le=64)
    height: int = Field(ge=1, le=64)
    entities: list[Entity]
    initial: dict[str, Any]
    goals: list[dict[str, Any]] = Field(min_length=1)
    rule_ids: list[str]
    data: dict[str, Any] = {}


class MapsFile(Record):
    schema_version: Literal["pipeline-new/maps/v1"]
    game_id: str
    entity_types: dict[str, dict[str, Any]]
    assets: dict[str, Any]
    maps: list[MapSpec] = Field(min_length=1)


class RuleBinding(Record):
    description: str = Field(min_length=1)
    exposure_schema: dict[str, Any]


class MapProtocol(Record):
    schema_version: Literal["pipeline-new/map-protocol/v1"]
    game_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    map_schema: dict[str, Any]
    rule_bindings: dict[str, RuleBinding]
    variant_fields: list[str] = Field(min_length=1)
    unordered_fields: list[str] = []


class ExampleMaps(Record):
    schema_version: Literal["pipeline-new/example-maps/v1"]
    game_id: str = Field(min_length=1)
    maps: list[dict[str, Any]] = Field(min_length=1)


class LearningStage(Record):
    id: str
    objectives: list[str] = Field(min_length=1)
    prerequisites: list[str]
    new_rules: list[str]
    review_rules: list[str]
    available_rules: list[str]
    map_constraints: list[str] = Field(min_length=1)
    rationale: str = Field(min_length=1)


class Curriculum(Record):
    schema_version: Literal["pipeline-new/curriculum/v1"]
    game_id: str
    stages: list[LearningStage] = Field(min_length=1)


class GeneratedLevel(Record):
    stage_id: str
    variant: Literal["A", "B", "C"]
    required_rules: list[str]
    map: dict[str, Any]


class Campaigns(Record):
    schema_version: Literal["pipeline-new/campaigns/v1"]
    game_id: str
    seed: int
    levels: list[GeneratedLevel] = Field(min_length=3)


class RuleExpectation(Record):
    state: Any
    status: Literal["running", "won", "lost"]
    triggered_rules: list[str] = []
    available_actions: list[Annotated[int, Field(strict=True, ge=1, le=7)]] | None = None

    @model_validator(mode="before")
    @classmethod
    def strict_actions(cls, value):
        actions = value.get("available_actions") if isinstance(value, dict) else None
        if actions is not None and (not isinstance(actions, list)
                or any(type(action) is not int or not 1 <= action <= 7 for action in actions)
                or len(set(actions)) != len(actions)):
            raise ValueError("available_actions must contain unique ARC action IDs 1..7")
        return value


class RuleCase(Record):
    id: str
    description: str = Field(min_length=1)
    map_id: str | None = None
    level: dict[str, Any] | None = None
    seed: int = 0
    kind: Literal["trigger", "non_trigger", "boundary", "interaction", "invariant", "observation"]
    rule_ids: list[str] = Field(min_length=1)
    actions_file: str
    action_count: int = Field(ge=0)
    expectations: list[RuleExpectation] = Field(min_length=1)

    @model_validator(mode="after")
    def check_case(self):
        if (self.map_id is None) == (self.level is None):
            raise ValueError("Provide exactly one of map_id or level")
        if len(self.expectations) != self.action_count + 1:
            raise ValueError("expectations must include the initial state and every action result")
        if self.action_count == 0 and self.kind not in {"invariant", "observation"}:
            raise ValueError("Event cases require at least one action")
        if self.expectations[0].triggered_rules:
            raise ValueError("The initial expectation cannot report triggered rules")
        if any(isinstance(item.state, dict) and not item.state for item in self.expectations):
            raise ValueError("State assertions must not be empty objects")
        return self


class RuleVerification(Record):
    mode: Literal["transition", "invariant", "observation"]
    rationale: str = Field(min_length=1)
    state_paths: list[str] = []
    check_actions: bool = False

    @model_validator(mode="after")
    def check_subjects(self):
        if len(set(self.state_paths)) != len(self.state_paths) or any(
                not path.startswith("/") or "~" in path.replace("~0", "").replace("~1", "")
                for path in self.state_paths):
            raise ValueError("state_paths must be unique nonempty JSON Pointers")
        if self.mode == "transition" and (self.state_paths or self.check_actions):
            raise ValueError("Transition verification uses event and state assertions directly")
        if self.mode == "observation" and (not self.state_paths or self.check_actions):
            raise ValueError("Observation verification requires state_paths for visible information")
        if self.mode == "invariant" and not (self.state_paths or self.check_actions):
            raise ValueError("Invariant verification requires state_paths or check_actions")
        return self


class RuleCases(Record):
    schema_version: Literal["pipeline-new/rule-cases/v1", "pipeline-new/rule-cases/v2"]
    assumptions: list[str] = []
    verification: dict[str, RuleVerification] = {}
    cases: list[RuleCase] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def check_version(self):
        if self.schema_version.endswith("/v2") and not self.verification:
            raise ValueError("Rule cases v2 requires a verification plan for every supported reachable rule")
        return self


class Budget(Record):
    teaching_stages: int = Field(default=0, ge=0, le=30)
    max_repair_rounds: int = Field(default=6, ge=0, le=20)
    total_seconds: int = Field(default=18000, ge=5, le=172800)
    max_requests: int = Field(default=50, ge=1, le=1000)
    max_tokens: int = Field(default=1_000_000_000, ge=100, le=1_000_000_000)
    max_output_tokens: int = Field(default=65_536, strict=True, ge=1, le=1_000_000)
    max_seconds: int = Field(default=1800, ge=5, le=86400)
    max_expansions: int = Field(default=250_000, ge=1, le=5_000_000)
    search_seconds: int = Field(default=600, ge=1, le=86400)
    check_seconds: int = Field(default=120, ge=1, le=1800)
    memory_mb: int = Field(default=2048, ge=256, le=16384)


SCHEMAS = {"rules": RuleFile, "maps": MapsFile, "curriculum": Curriculum,
           "campaigns": Campaigns, "rule-cases": RuleCases,
           "map-protocol": MapProtocol, "example-maps": ExampleMaps}
