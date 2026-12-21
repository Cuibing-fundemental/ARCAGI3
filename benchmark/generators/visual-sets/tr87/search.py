"""Collapse visits to the same editable values and selected symbol."""


def key(state):
    # BFS reaches each selection and text first with the largest remaining budget.
    # Larger budgets never forbid an input or prevent a successful edit.
    return state.selected, state.values
