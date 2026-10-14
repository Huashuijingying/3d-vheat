from experiments.check_manifest import validate_manifest


def test_manifest_entries_valid():
    report = validate_manifest("experiments/manifest.json", root=".")
    assert report["n_entries"] >= 3
    assert report["missing"] == []


def test_validate_flags_missing(tmp_path):
    import json
    m = {"entries": [{"id": "x", "script": "nope.py", "command": "python nope.py",
                     "outputs": ["also_nope.json"], "status": "done"}]}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    report = validate_manifest(str(p), root=".")
    assert report["missing"]
