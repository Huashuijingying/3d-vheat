"""Validate the experiment manifest: every claim maps to existing files."""
import argparse
import json
import os
from typing import Dict, List


def validate_manifest(path: str, root: str = ".") -> Dict:
    with open(path) as f:
        manifest = json.load(f)
    missing: List[str] = []
    entries = manifest.get("entries", [])
    for entry in entries:
        if entry.get("status") == "pending":
            continue
        for key in ("script",):
            target = os.path.join(root, entry.get(key, ""))
            if not os.path.exists(target):
                missing.append(f"{entry.get('id')}:{key}={entry.get(key)}")
        for out in entry.get("outputs", []):
            target = os.path.join(root, out)
            if not os.path.exists(target):
                missing.append(f"{entry.get('id')}:output={out}")
    return {"n_entries": len(entries), "missing": missing}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="experiments/manifest.json")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()
    report = validate_manifest(args.manifest, args.root)
    print(f"entries: {report['n_entries']}, missing: {len(report['missing'])}")
    for m in report["missing"]:
        print("  MISSING:", m)
    raise SystemExit(1 if report["missing"] else 0)


if __name__ == "__main__":
    main()
