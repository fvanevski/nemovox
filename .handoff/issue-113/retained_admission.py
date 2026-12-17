"""#113 fixed retained-media preflight: no model execution, no private text output."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from nvidia_transcribe import embedded_source as route
from nvidia_transcribe.embedded_text import EmbeddedTextError

POSITIVE = json.loads("[{\"family\":\"retained-family-03\",\"media_sha256\":\"40405e22a6ec5227f5ae0fe03bd53daa6319ce24dd6d542e16c0e77c3cd857c8\",\"stream\":2,\"audio\":0,\"packet_count\":211,\"packet_identity_sha256\":\"6933064b18f5a9e0f7f3544f8284e170eebd35fc1e3bcf605ae5106aa41db3a0\",\"receipt_sha256\":\"f2c77a5b9f343717a462284715302612aeb6acf05d99dcd6e914b7df3c75c243\"},{\"family\":\"retained-family-29\",\"media_sha256\":\"ff34f364516c28637cbd5a26b33ab0e8a7d814925c8095bd390052101626bbcd\",\"stream\":4,\"audio\":0,\"packet_count\":322,\"packet_identity_sha256\":\"685da23300d465765d28581c2ad011c307b77b070ef6203c78b6b3dce635814b\",\"receipt_sha256\":\"c6aba7094b0621d5cc70cda9cc0c5ed0052c1a0b52fb07d718881268d10a965c\"}]")
NEGATIVE = json.loads("[{\"family\":\"retained-family-05\",\"media_sha256\":\"5a21d721d43401355c824ae3aff2d0ff681d7586589218ca4bcc76d18dfcff7a\",\"stream\":2,\"audio\":0,\"language\":\"zh\",\"reason\":\"subtitle_language_mismatch_or_unknown\"},{\"family\":\"retained-family-10\",\"media_sha256\":\"954cbeb0f59d0cad438e43f41c5faed8764b51a4b377b99db7b04c47a1f6cfdf\",\"stream\":2,\"audio\":0,\"language\":\"fr\",\"reason\":\"probe_failed\"},{\"family\":\"retained-family-29\",\"media_sha256\":\"ff34f364516c28637cbd5a26b33ab0e8a7d814925c8095bd390052101626bbcd\",\"stream\":2,\"audio\":0,\"language\":\"zh\",\"reason\":\"subtitle_language_mismatch_or_unknown\"}]")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(inputs, output):
    permitted = {f["family"] for f in POSITIVE + NEGATIVE}
    if not isinstance(inputs, dict) or set(inputs) - permitted:
        raise ValueError("unregistered family")
    results = []
    for expected in POSITIVE + NEGATIVE:
        family = expected["family"]
        result = {"family": family, "stream": expected["stream"],
                  "media_sha256": expected["media_sha256"]}
        results.append(result)
        if not inputs.get(family):
            result["status"] = "BLOCKED_MEDIA_UNAVAILABLE"
            continue
        path = Path(inputs[family]).resolve(strict=True)
        if not path.is_file() or sha(path) != expected["media_sha256"]:
            result["status"] = "FAIL_MEDIA_IDENTITY"
            continue
        start = time.monotonic()
        try:
            receipt, source = route.acquire(path, route="subtitle",
                stream=expected["stream"], audio=expected["audio"],
                language=expected.get("language", "zh"))
            doc = route.build_editorial(receipt, source)
            route.validate_contract(doc)
            if "reason" in expected:
                result["status"] = "FAIL_UNEXPECTED_ADMISSION"
            else:
                cues = receipt["record"]["observation"]["cues"]
                packet_digest = route.digest([[c["id"], c["pts"], c["duration_ticks"],
                                                c["packet_sha256"]] for c in cues])
                result.update(packet_count=len(cues), packet_identity_sha256=packet_digest,
                              receipt_sha256=receipt["sha256"], owners=len(doc["utterances"]),
                              unknown_speaker_rows=sum(u["speaker_id"] is None
                                                       for u in doc["utterances"]))
                result["status"] = ("PASS" if packet_digest == expected["packet_identity_sha256"]
                    and len(cues) == expected["packet_count"]
                    and receipt["sha256"] == expected["receipt_sha256"]
                    and result["owners"] == result["unknown_speaker_rows"] == len(cues)
                    else "FAIL_RETAINED_BINDING")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            reason = str(exc) if isinstance(exc, EmbeddedTextError) and re.fullmatch(
                r"[a-z0-9_]{1,100}", str(exc)) else type(exc).__name__
            result.update(reason=reason, status="PASS" if expected.get("reason") == reason
                          else "FAIL_ADMISSION")
        result["elapsed_s"] = round(time.monotonic() - start, 3)
        result["media_unchanged"] = sha(path) == expected["media_sha256"]
        if not result["media_unchanged"]:
            result["status"] = "FAIL_MEDIA_CHANGED"
    report = {"schema": "nemovox-113-retained-admission/v1",
              "application_model_calls": 0, "asr_acquisitions": 0, "results": results}
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return 0 if all(r["status"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.inputs.read_text(encoding="utf-8")), args.output))
