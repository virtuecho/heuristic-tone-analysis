"""Translate the original input manifest after relocating the three archived baselines.

Only the four specific import and path edits below are allowed. The predictor
bytes, development predictions and original result files remain unchanged.
"""

RELOCATED = {
    "benchmarks/evaluate.py": (
        "d3274c86a1934da41ca87faf3cac512349563b27229a4d7b5871f0b5f46475a6",
        "34575961862bcacf20c306798bb6a049b1a1f08e630925a39be7a6b4d6b899cd",
    ),
    "benchmarks/threeway.py": (
        "9044cf771592bb0c74c6ce4bc702387861eaca1fc7ac0ff09f1967fcdfb04f8e",
        "34bfb900a8a4269bbba06ad4c2029e0426fa5d9be86aead2d1733531d489de23",
    ),
    "research/rules.py": (
        "f829b8c4a5c19b9b7af3f107cc53837eeb09979e2460185e1f6fec05b567e36b",
        "dc346b1142004df28a5fb97324e1505dbbf07dc012277758ad9efbcfb29c52ac",
    ),
    "research/study.py": (
        "bb9cf497b800e95ba2d0d81f44b944e3f379b96df5ceb2e44463f3a1b190a4d6",
        "929a384e572219c88201c007db6c0f699c4e8f224ae346a6916d496e8b59e9a1",
    ),
}


def archived_inputs(original):
    if "src/tone.py" not in original:
        return original
    updated = {name.replace("src/", "benchmarks/legacy/", 1): value for name, value in original.items()}
    for name, (before, after) in RELOCATED.items():
        if updated.get(name) != before:
            raise ValueError(f"Unknown historical input_sha256 for {name}")
        updated[name] = after
    return updated
