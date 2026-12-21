"""State dominance for S5I5's unit-cost native clicks."""

from pipeline_new.game_base import checked_search_actions

REPRESENTATIVES = {}


def key(state):
    """The earliest visit to a geometry can afford every later continuation."""
    # Targets, attachments and available controls are constant within a map.
    # The remaining budget alters only whether the state allows further actions.
    return state.beams, state.payloads


def actions(domain, state):
    """Keep all native click effects while sharing immutable control geometry."""
    if state.static_key not in REPRESENTATIVES:
        REPRESENTATIVES[state.static_key] = checked_search_actions(domain, state)
    return REPRESENTATIVES[state.static_key]
