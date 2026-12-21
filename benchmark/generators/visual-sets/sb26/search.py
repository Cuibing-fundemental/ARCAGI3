"""Shortest-path search specialization for the immutable SB26 logic."""


def key(state):
    # For a single map these fields determine all moves once undo is excluded.
    # Retaining energy preserves the distinction between identical cards reached
    # with different remaining budgets. Undo history then has no causal use.
    return state.cards, state.selected, state.energy, state.status


def actions(domain, state):
    # An undo restores the board before its last edit and clears selection.
    # Any clicks between that edit and its undo only change the selection, and
    # a failed execute only spends energy. Replace the edit, intervening
    # actions and undo with a selection cancel on the unchanged earlier board.
    # The resulting prefix is shorter with at least as much energy, so a
    # shortest winning path needs no undo.
    return [action for action in domain.search_actions(state) if action != 7]
