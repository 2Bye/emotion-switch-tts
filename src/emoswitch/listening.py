"""Blind listening set of homework 3: which released clips were listened to, and the sheet for it.

    python -m emoswitch.listening --config configs/diagnostics.yaml --out ../hw3_listening

Draws a fixed-seed sample of clips of the analysis set: clips of the chosen system by the type of their
miss (results/<name>/clips.csv), clips without a switch, stitched clips the detector did not count, and
pairs of a counted clip with the no-switch clip of its second emotion. `--out` receives the clips under
neutral names, sheet.md with the texts and key.csv; it is not tracked. The answers are entered by hand
next to the key in the file named by `listening.answers` of the config and are read by emoswitch.diagnose.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

from emoswitch.config import ROOT, load_config
from emoswitch.evaluate import read_jsonl
from emoswitch.experiments import write_csv

NULL = "swap_null"
# type of the clip in clips.csv, direction of the switch, clips drawn
SAMPLE = [("invalid", None, 2), ("late_change", None, 3), ("early_change", None, 2), ("edge_split", "down", 2),
          ("edge_split", "up", 2), ("detected", "down", 2), ("detected", "up", 1)]  # fmt: skip
NO_SWITCH, STITCH_MISSED, PAIRS_BEYOND, PAIRS_AT_LEVEL = 2, 2, 2, 1
KEY_FIELDS = ["file", "shown", "group", "run", "id"]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select(cfg: dict) -> list[dict]:
    """The key of the listening set: one line per file, in the order the files are named."""
    s, thr = cfg["analysis_set"], cfg["detector"]["min_abs_delta"]
    rng = random.Random(cfg["listening"]["seed"])
    clips = [r for r in read_csv(ROOT / "results" / cfg["name"] / "clips.csv") if r["set"] == s]
    preds = [r for r in read_csv(ROOT / cfg["source"] / "predictions.csv") if r["set"] == s]

    def take(rows: list[dict], n: int) -> list[dict]:
        return rng.sample(sorted(rows, key=lambda r: (r["run"], r["id"])), n)

    singles = []
    for kind, direction, n in SAMPLE:
        rows = [r for r in clips if r["type"] == kind and direction in (None, r["direction"])]
        singles += [{"group": kind, "run": r["run"], "id": r["id"]} for r in take(rows, n)]
    nulls = [p for p in preds if p["condition"] == NULL]
    singles += [{"group": "no_switch", "run": r["run"], "id": r["id"]} for r in take(nulls, NO_SWITCH)]
    missed = [p for p in preds if p["condition"] == cfg["reference"] and p["decision"] == "False"
              and p["valid"] == "True" and p["expect_sign"].startswith("-")]  # fmt: skip
    singles += [{"group": "stitch_missed", "run": r["run"], "id": r["id"]} for r in take(missed, STITCH_MISSED)]
    rng.shuffle(singles)
    key = [{"file": f"{i:02d}.flac", "shown": "single", **c} for i, c in enumerate(singles, 1)]

    used = {(c["run"], c["id"]) for c in singles}
    counted = [r for r in clips if r["type"] == "detected" and (r["run"], r["id"]) not in used]
    pairs = take([r for r in counted if float(r["beyond_plain"]) >= thr], PAIRS_BEYOND)
    pairs += take([r for r in counted if abs(float(r["beyond_plain"])) < 0.05], PAIRS_AT_LEVEL)
    rng.shuffle(pairs)
    for i, r in enumerate(pairs, 1):
        null = next(p for p in nulls if (p["run"], p["phrase_id"], p["emotion"]) == (r["run"], r["phrase_id"],
                                                                                    r["emotion2"]))  # fmt: skip
        sides = [("detected", r["id"]), ("no_switch", null["id"])]
        rng.shuffle(sides)
        key += [{"file": f"P{i}_{letter}.flac", "shown": "pair", "group": group, "run": r["run"], "id": clip_id}
                for letter, (group, clip_id) in zip("AB", sides, strict=True)]  # fmt: skip
    return key


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/diagnostics.yaml")
    ap.add_argument("--out", required=True, help="directory for the clips, the sheet and the key")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text = {}
    for manifest in ("data/manifest.jsonl", "data/manifest_inpass.jsonl"):
        text.update({(r["run"], r["id"]): r["text"] for r in read_jsonl(ROOT / manifest)})
    key = select(cfg)
    for c in key:
        shutil.copy(ROOT / "data" / "audio" / c["run"] / f"{c['id']}.flac", out / c["file"])
    write_csv(out / "key.csv", key, KEY_FIELDS)
    lines = ["| file | text |", "|---|---|"]
    lines += [f"| {c['file']} | {text[(c['run'], c['id'])]} |" for c in key]
    (out / "sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[listening] {len(key)} clips -> {out}")


if __name__ == "__main__":
    main()
