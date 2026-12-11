"""Authenticate retained issue-81 decision evidence without any model execution.

This is an offline source-input inventory, NOT a scored cohort or a model
qualification. Selected bytes are copied unchanged into a private output root.
Only aggregate counts and public commitments belong in screened-summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile

# Accepted public archive and manifest commitments; producer heads are
# provenance, never the identity of the current application.
SPECS = {
    "paired": ("de5742707f60e728b89739dc918b79bde0a3b6807f7f339c2595f96145202a62",
               "b82a0c8336a533950981045c804469ed001ad44e566db1db98838b423741c9e9", 11, None),
    "slice1": ("483ffa26fcba679d99af1be669dc0c9252162bd664b1bcbd76245768f8eebc7b",
               "5150d7cbf9f5af17e670663e6638015864791ae94ee97de0671b9e365694efa2", 39,
               "142e0c26a0397157b0964ebd18f361f448c8df87"),
    "slice2": ("c067bfede17ab9a3ed0cf469fad709e9edc646801426e5a3cad06939d682bf72",
               "2053cb35f4ed4f23f50a93f13e90c96e739aa82713f850e924368905e41dc318", 522,
               "7b65818183ab5a91922b5b457cf62bfd21b6eb6f"),
    "slice3": ("ebcd50d5f41e575816e2586a83523361a29ad97229c163177de7b314b2eecddc",
               "0f979744394d728613bb3f3f244761b40d4b9a934f04e2f9cdd9d7fe225ce1ee", 517,
               "fa569c82aa1286ee27dd5cc4300f829cf84211cf"),
    "slice4": ("114b18d7d7f9becb5fb3cd35e278a44741748856abf53de4bccfed50cc154d5d",
               "8bfa298cf89e2226e370c1c2b694f7b50042597df419b66b6b588b54f85096d8", 469,
               "9f6662d3ce27f9e223867cefdca2a3a18bc1afad"),
    "continuation": ("f192e12b1f80687cdfc225ac3a3e0378d370f06d8e09cae4864f19d89ec8a288",
                     "207fbf92b660271fa5a2d4534648c78de9d2d1e63e2c8e7436c2377328ed5eef", 107,
                     "f3c167a6043d29a9077bd27ac4d0f34d91edcc06"),
}
MAX_ARCHIVE = 64 * 1024**2
MAX_MEMBER = 64 * 1024**2
MAX_PAYLOAD = 128 * 1024**2
SELECTED_NAMES = frozenset({
    "translated.contract.json", "canonical-source.contract.json", "recording.contract.json",
    "translation.checkpoint.json", "translation-review.checkpoint.json",
    "paired-assessment.json", "arm-key.json", "result.json", "frozen.json", "cohort.json",
    "native-binding.json", "source-quality.json", "presentation.observations.json",
    "oracle-visual.json", "oracle-projection-native.json", "test-only-lexical-input.json",
    "oracle-mt.json", "test-only-lexical-mt.json", "test-only-lexical-unavailable.json",
    "diagnostic-status.json", "observations.json", "continuation-result.json",
    "continuation-plan.json", "reference.json", "exposed-reprojection.json",
    "slice1-reprojection.json", "inventory.json", "offline-summary.json",
    "retained-visual-binding.json", "status.json", "meter.json",
})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_stream(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_manifest_key")
        result[key] = value
    return result


def canonical_name(name):
    path = PurePosixPath(name)
    require(bool(path.parts) and not path.is_absolute() and ".." not in path.parts
            and str(path) == name and "\\" not in name and "\x00" not in name,
            "unsafe_archive_member")
    return path


def selected(role, name):
    path = canonical_name(name)
    if role == "paired":
        # The small accepted paired audit predates the caption campaign.
        # Retain textual audit artifacts, never media, raw traces or credentials.
        return path.suffix in (".json", ".jsonl", ".md", ".txt") and not any(
            part.lower() in {"secrets", "credentials", ".env", "raw-logs"}
            for part in path.parts)
    return (path.name in SELECTED_NAMES or
            (role == "slice1" and path.name.startswith("exposed-diagnostic-window-")
             and path.suffix == ".json"))


def authenticate(path, role, spec):
    expected_archive, expected_manifest, expected_count, producer = spec
    chosen = {}
    with Path(path).open("rb") as handle:
        require(os.fstat(handle.fileno()).st_size <= MAX_ARCHIVE, "archive_size_bound")
        require(sha_stream(handle) == expected_archive, "archive_identity")
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r:gz") as stream:
            members = stream.getmembers()
            names = [m.name for m in members]
            require(len(names) == len(set(names)) == expected_count + 1
                    and all(m.isfile() for m in members), "member_inventory")
            for member in members:
                canonical_name(member.name)
                require(0 <= member.size <= MAX_MEMBER, "member_size_bound")
            require(sum(m.size for m in members) <= MAX_PAYLOAD, "payload_size_bound")
            require("manifest.json" in names, "manifest_missing")
            raw = stream.extractfile("manifest.json").read()
            require(sha_bytes(raw) == expected_manifest, "manifest_identity")
            manifest = json.loads(raw, object_pairs_hook=unique_object)
            require(isinstance(manifest, dict), "manifest_shape")
            # The accepted paired audit has a path-keyed payloads object;
            # the #81 archives retain their original list contract. Normalize
            # only the inventory representation, AFTER exact archive and
            # manifest identity have been established. Neither format can
            # bypass exact membership or per-member byte/digest validation.
            keys = [k for k in ("members", "files", "payloads") if k in manifest]
            require(len(keys) == 1, "manifest_inventory_shape")
            key = keys[0]
            if key == "payloads":
                require(role == "paired" and isinstance(manifest[key], dict),
                        "manifest_inventory_shape")
                records = []
                for name, value in manifest[key].items():
                    require(isinstance(value, dict) and set(value) == {"bytes", "sha256"},
                            "manifest_record_shape")
                    records.append({"path": name, **value})
            else:
                require(isinstance(manifest[key], list), "manifest_inventory_shape")
                records = manifest[key]
            index = {}
            for row in records:
                require(isinstance(row, dict) and {"path", "bytes", "sha256"} <= set(row),
                        "manifest_record_shape")
                name = row["path"]
                require(isinstance(name, str), "manifest_path_shape")
                canonical_name(name)
                require(name not in index and name != "manifest.json"
                        and type(row["bytes"]) is int and row["bytes"] >= 0
                        and isinstance(row["sha256"], str) and len(row["sha256"]) == 64,
                        "manifest_record_identity")
                index[name] = row
            require(len(index) == expected_count and set(index) | {"manifest.json"} == set(names),
                    "manifest_membership")
            for member in members:
                if member.name == "manifest.json":
                    continue
                data = stream.extractfile(member).read()
                entry = index[member.name]
                require(len(data) == member.size == entry["bytes"]
                        and sha_bytes(data) == entry["sha256"], "payload_identity")
                if selected(role, member.name):
                    chosen[member.name] = data
        handle.seek(0)
        require(sha_stream(handle) == expected_archive, "archive_changed")
    return chosen, {"state": "AUTHENTICATED", "archive_sha256": expected_archive,
                    "manifest_sha256": expected_manifest, "verified_members": expected_count,
                    "producer_head": producer, "selected_members": len(chosen),
                    "selected_bytes": sum(map(len, chosen.values()))}


def write_json(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, sort_keys=True, indent=2)
        out.write("\n")


def prepare(archives, root, specs=SPECS):
    root.mkdir(mode=0o700, exist_ok=False)
    retained = root / "retained"
    retained.mkdir(mode=0o700)
    statuses = {}
    index = []
    for role, spec in specs.items():
        if role not in archives:
            statuses[role] = {"state": "MISSING", "expected_archive_sha256": spec[0]}
            continue
        try:
            files, receipt = authenticate(archives[role], role, spec)
        except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError) as exc:
            statuses[role] = {"state": "BLOCKED", "error_type": type(exc).__name__,
                              "expected_archive_sha256": spec[0]}
            continue
        for name, data in sorted(files.items()):
            relative = PurePosixPath("retained", role, name)
            target = root.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out:
                out.write(data)
            index.append({"path": relative.as_posix(), "original_member": name,
                          "archive_role": role, "archive_sha256": spec[0],
                          "producer_head": spec[3], "bytes": len(data), "sha256": sha_bytes(data)})
        statuses[role] = receipt
    write_json(root / "private-index.json", {"schema": "nemovox-82-retained-inputs/v1",
                 "archives": statuses, "members": index,
                 "scope": "original_bytes_only_no_scored_cohort_or_semantic_admission"})
    # Only this projection is eligible for public screening. No member names.
    summary = {"schema": "nemovox-82-retained-screen/v1", "archives": statuses,
               "selected_members": len(index),
               "private_index_sha256": sha_bytes((root / "private-index.json").read_bytes()),
               "new_model_attempts": 0, "scored_execution": False,
               "cohort_frozen": False}
    write_json(root / "screened-summary.json", summary)
    return all(s["state"] == "AUTHENTICATED" for s in statuses.values())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archives = {}
    for value in args.archive:
        role, sep, path = value.partition("=")
        if not sep or not path or role not in SPECS or role in archives:
            parser.error("expected one distinct ROLE=PATH for each supplied known archive")
        archives[role] = Path(path)
    return 0 if prepare(archives, args.output) else 2


if __name__ == "__main__":
    raise SystemExit(main())
