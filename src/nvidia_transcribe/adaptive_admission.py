"""Shared request/admission vocabulary for guarded, inference-free mechanisms.

None = application-managed automatic evaluation; True = explicit request
when admissible; False = explicit opt-out. A request never supplies authority.
Versioned output diagnostics are deliberately outside inference signatures.
"""
POLICY_VERSION = 1


def requested(value: bool | None) -> bool:
    if value is not None and type(value) is not bool:
        raise ValueError("Mechanism override must be boolean or null")
    return value is not False


def decision(value: bool | None, state: str, **facts):
    requested(value)
    return {"policy_version": POLICY_VERSION,
            "mode": "auto" if value is None else "request" if value else "off",
            "state": state, **facts}


def override_args(flag: str, value: bool | None) -> list[str]:
    requested(value)
    if value is None:
        return []
    return [flag if value else "--no-" + flag.removeprefix("--")]
