#!/usr/bin/env python3
"""One predeclared synthetic Hy-MT3 graph-mode acquisition (issue #60).

Run from a detached candidate using its admitted private resource config.
No natural source/reference media, production outputs or settings are changed.
A new output directory is required; no implicit restart or retry.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

from nvidia_transcribe._specialist_mt_worker import write_private
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.selected_models import digest, require
from nvidia_transcribe.specialist_profiles import GRAPH_MODES, execution_identity, execution_settings
from nvidia_transcribe.specialist_runtime import run_mt
from nvidia_transcribe.specialist_translation import make_request


# Authored public text: 7 distinct utterances per language, each with
# 3 deterministic discourse shapes. Different shapes vary input/output
# length while keeping the batch identical across the six intended trials.
CORPUS = {
    "fr": (
        ("", "Il m'a dit : « ", "Après notre discussion, elle a ajouté : « "),
        ("Le train part dans cinq minutes.",
         "Ne ferme pas la porte avant que les enfants soient rentrés.",
         "Même si la pluie cesse, nous devrons attendre le prochain bus.",
         "Je pensais que Paul avait déjà rendu les clés à sa sœur.",
         "Tu n'as pas besoin de t'excuser pour quelque chose que tu n'as pas fait.",
         "Nous avons pris le mauvais chemin, mais le village est tout près.",
         "Quand le téléphone a sonné, personne n'a voulu répondre."),
        ("", " »", " »"),
    ),
    "ja": (
        ("", "彼はこう言った。「", "話し合いが終わると、彼女はこう付け加えた。「"),
        ("電車は五分後に出発します。",
         "子供たちが帰ってくるまでドアを閉めないでください。",
         "雨がやんでも、次のバスを待たなければならない。",
         "健太はもう妹に鍵を返したと思っていた。",
         "自分がしていないことについて謝る必要はないよ。",
         "道を間違えたけれど、村はすぐ近くにある。",
         "電話が鳴ったとき、誰も出ようとしなかった。"),
        ("", "」", "」"),
    ),
    "zh": (
        ("", "他对我说：“", "讨论结束后，她又补充道：“"),
        ("火车五分钟后出发。",
         "孩子们回来之前，请不要把门关上。",
         "即使雨停了，我们也得等下一班公共汽车。",
         "我还以为小明已经把钥匙还给妹妹了。",
         "你没有必要为自己没做过的事道歉。",
         "我们走错了路，不过村子就在附近。",
         "电话响起来的时候，谁也不愿意接。"),
        ("", "”", "”"),
    ),
}


def fixed_batch():
    items = []
    for lang, (prefixes, sentences, suffixes) in CORPUS.items():
        for shape, (prefix, suffix) in enumerate(zip(prefixes, suffixes, strict=True)):
            for index, sentence in enumerate(sentences):
                uid = f"issue60-graph-{lang}-{shape}-{index}"
                items.append({"id": uid, "request": make_request(
                    uid, prefix + sentence + suffix, lang + "-en", [])})
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument("--lifecycle", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=GRAPH_MODES)
    parser.add_argument("--trial", required=True, choices=("first", "second"))
    args = parser.parse_args()

    os.umask(0o077)
    # No changes to original owner checkout/config; caller supplies the
    # pre-admitted private candidate derivatives and original lease.
    registry = load_model_resources(args.resources)
    resource = registry.resolve("primary_translation", require_local_paths=True)
    require(resource.adapter == "hy_mt3_worker", "issue60_graph_primary")
    lifecycle = ModelLifecycle(config_path=args.lifecycle)
    out = args.output_dir.absolute()
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    require(out.resolve() == out, "issue60_graph_output_path")
    items = fixed_batch()
    plan = {"schema": "nemovox-issue60-graph-probe/v1",
            "mode": args.mode, "trial": args.trial,
            "identity": execution_identity(resource.adapter, args.mode),
            "settings": execution_settings(resource.adapter, args.mode),
            "batch_sha256": digest(items), "count": len(items)}
    write_private(out / "attempt.json", plan)
    started = time.monotonic()
    try:
        rows, batch = run_mt(resource, items, lifecycle,
                             diagnostic_graph_mode=args.mode, diagnostic_dir=out)
    except Exception as exc:
        write_private(out / "failure.json",
                      {"plan": plan, "failure_type": type(exc).__name__,
                       "elapsed_s": time.monotonic() - started})
        raise
    valid = sum(r["state"] == "succeeded" for r in rows)
    result = {"schema": "nemovox-issue60-graph-result/v1", "plan": plan,
              "batch": batch, "rows": rows, "valid": valid,
              "wall_s": time.monotonic() - started}
    write_private(out / "result-private.json", result)
    print(f"{args.mode}/{args.trial}: {valid}/{len(items)} valid; "
          f"init={batch['batch_load_s']:.3f}s gen={batch['batch_infer_s']:.3f}s "
          f"wall={result['wall_s']:.3f}s")
    return 0 if valid == len(items) else 2


if __name__ == "__main__":
    raise SystemExit(main())
