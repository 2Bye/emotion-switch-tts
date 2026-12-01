"""Copy generated tables into a report so that its numbers cannot drift from the results.

    python scripts/sync_readme.py           # rewrite the marked blocks of README.md
    python scripts/sync_readme.py --check   # exit 1 if a block differs from its source
    python scripts/sync_readme.py --file HW2.md --config configs/inpass.yaml
    python scripts/sync_readme.py --file REPORT.md --config configs/diagnostics.yaml

A block in the report looks like

    <!-- table: summary.md#Main result -->
    ...copied section body...
    <!-- /table -->

and is replaced by the body of the section "## Main result" of summary.md in the results directory of
the config (results/baseline/ by default). A reference with a directory, `inpass/experiments.md#Systems`,
reads the file from that directory of results/ instead, so that one report can copy tables of several runs.
"""

from __future__ import annotations

import argparse
import re
import sys

from emoswitch.config import ROOT, load_config

BLOCK = re.compile(
    r"(<!-- table: (?P<file>(?:\w+/)?[\w.]+)#(?P<title>[^>]+?) -->\n)(?P<body>.*?)(<!-- /table -->)", re.S
)


def section(results_dir, file: str, title: str) -> str:
    # "inpass/experiments.md" names a sibling results directory; a bare name stays in the one of the config
    text = (results_dir.parent / file if "/" in file else results_dir / file).read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.M)
    for part in parts[1:]:
        head, _, body = part.partition("\n")
        if head.strip() == title:
            # links in the generated files are relative to results/<name>/; the README sits at the root
            return body.strip().replace("](../../", "](") + "\n"
    raise SystemExit(f"[sync] no section {title!r} in {file}")


def render(readme: str, results_dir) -> str:
    return BLOCK.sub(lambda m: m.group(1) + section(results_dir, m["file"], m["title"]) + m.group(5), readme)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--file", default="README.md")
    ap.add_argument("--config", default="configs/baseline.yaml")
    args = ap.parse_args()
    results_dir = ROOT / "results" / load_config(args.config)["name"]
    path = ROOT / args.file
    readme = path.read_text(encoding="utf-8")
    synced = render(readme, results_dir)
    if args.check:
        sys.exit(0 if synced == readme else f"[sync] {args.file} is out of date: run python scripts/sync_readme.py")
    path.write_text(synced, encoding="utf-8")
    print(f"[sync] {len(BLOCK.findall(readme))} blocks written")


if __name__ == "__main__":
    main()
