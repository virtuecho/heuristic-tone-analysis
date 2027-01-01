"""Shared search schedule. Status remains usable without training dependencies."""

REFIT_VERSION = 2
INITIAL = (("bigram", 383, False), ("char3", 509, True), ("letter", 97, False),
           ("word", 251, True), ("trigram", 769, False), ("byte", 53, False),
           ("char4", 383, True), ("word-sum", 149, False))


def refit_index(state):
    """Zero-based next conditional round, unless this run has already tried it."""
    if state.get("refit_version", 0) >= REFIT_VERSION:
        return None
    first = len(INITIAL) + 5
    start = max(first, state["rounds"])
    return start + (first - start) % 6


def round_plan(index, parents):
    """Select the family and the ordered subset of parents this round may read."""
    block, slot = divmod(index - len(INITIAL), 6)
    if block >= 0:
        if slot == 5:
            return "style", block, []
        if slot in (1, 4):
            step = 2 * block + (slot == 4)
            if step < 4 or step % 8 in (4, 6, 7):
                return "vector", step, []
            return "vector", step, [p for p in parents if "axes" in p]
    family = "combined" if block >= 0 and slot == 3 else "scalar"
    return family, block, [p for p in parents if "axes" not in p]
