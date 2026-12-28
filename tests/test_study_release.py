"""The versioned reports must replay the original decision and agree on their date counts."""
import json

from study_data import DOCS, fingerprint
from study_stats import deployment, select, trial_names


def test_frozen_decision_and_paired_sample_counts():
    manifest = DOCS / "study-manifest.json"
    selection = DOCS / "study-selection.json"
    chosen = json.loads(selection.read_text(encoding="utf8"))
    report = json.loads((DOCS / "study-validation.json").read_text(encoding="utf8"))
    assert chosen["manifest_sha256"] == fingerprint(manifest)
    assert report["selection_sha256"] == fingerprint(selection)
    assert select(chosen["metrics"]) == chosen["candidate"]
    pools = {k: v["metrics"] for k, v in report["pools"].items()}
    assert deployment(chosen["metrics"], pools) == report["decision"]
    for pool in report["pools"].values():
        assert set(pool["metrics"]) == set(trial_names())
        count = pool["metrics"]["legacy"]["count"]
        assert all(m["count"] == count == 8 * m["dates"] for m in pool["metrics"].values())
        assert all(sum(a["count"] for a in group.values()) == count
                   for group in pool["groups"].values())
        assert chosen["last_outcome"] < pool["first_outcome"]
