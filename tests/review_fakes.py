"""Synthetic native assessment payloads; never imported by production code."""


def assessment(choice, reason):
    assert choice in ("original", "proposal")
    return {"reason": reason, "findings": [{
        "dimension": "meaning", "criterion": "Fixture source meaning",
        "source_basis": reason, "materiality": "consequential",
        "original": "deficient" if choice == "proposal" else "supported",
        "proposal": "supported" if choice == "proposal" else "deficient"}]}


def owned_assessment(payload, choice, reason):
    """Author coherent fixture judgments for the actual requested schema."""
    value=assessment(choice,reason)
    if "candidate_admission_policy" in payload:
        value["owned_meaning"]={role:{"status":"supported" if role==choice else "deficient",
                                     "basis":reason} for role in ("original","proposal")}
    return value
