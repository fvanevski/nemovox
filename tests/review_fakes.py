"""Synthetic native assessment payloads; never imported by production code."""


def assessment(choice, reason):
    assert choice in ("original", "proposal")
    return {"reason": reason, "findings": [{
        "dimension": "meaning", "criterion": "Fixture source meaning",
        "source_basis": reason, "materiality": "consequential",
        "original": "deficient" if choice == "proposal" else "supported",
        "proposal": "supported" if choice == "proposal" else "deficient"}]}
