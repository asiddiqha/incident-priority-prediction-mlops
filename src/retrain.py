"""Multi-signal retraining decision with an auditable record.

Triggers: prediction PSI > 0.20, or more than 30% of monitored features drifted, or the share
of flagged tickets moving by more than 50% relative. When triggered, the training pipeline is
re-run (tuned parameters reused), the new version is registered, and the promotion gate decides
whether it replaces production. Every decision, including "no action", is written to
artifacts/retraining_decision.json.
"""
import json
from datetime import datetime, timezone

import config as cfg
from src.train import train_and_log

PSI_THRESHOLD = 0.20
DRIFT_SHARE_THRESHOLD = 0.30
FLAG_RATE_REL_CHANGE = 0.50


def decide(summary):
    reasons = []
    if summary["prediction_psi"] > PSI_THRESHOLD:
        reasons.append(f"prediction PSI {summary['prediction_psi']:.3f} > {PSI_THRESHOLD}")
    if summary["share_drifted"] > DRIFT_SHARE_THRESHOLD:
        reasons.append(f"{summary['share_drifted']:.0%} of features drifted > {DRIFT_SHARE_THRESHOLD:.0%}")
    ref, cur = summary["flag_rate_reference"], summary["flag_rate_current"]
    if ref > 0 and abs(cur - ref) / ref > FLAG_RATE_REL_CHANGE:
        reasons.append(f"flag rate moved from {ref:.3f} to {cur:.3f}")
    return reasons


def run_retraining_workflow(execute=True):
    summary = json.loads((cfg.ARTIFACT_DIR / "drift_summary.json").read_text())
    reasons = decide(summary)
    decision = {"timestamp": datetime.now(timezone.utc).isoformat(), "batch": summary["batch"],
                "triggered": bool(reasons), "reasons": reasons, "drift_summary": summary}
    if reasons and execute:
        name, test = train_and_log()
        m = json.loads((cfg.ARTIFACT_DIR / "metrics.json").read_text())
        decision.update({"action": "retrained_and_registered", "selected_model": name, "test_metrics": test,
                         "new_version": m["registered_version"], "promoted_to_production": m["promoted_to_production"],
                         "production_version": m["production_alias_version"],
                         "note": "Labels for the shifted batch are not available yet, so the retrain refreshes the "
                                 "model on all labelled history; the gate only promotes if validation PR-AUC holds."})
    else:
        decision["action"] = "no_retraining" if not reasons else "retraining_recommended"
    (cfg.ARTIFACT_DIR / "retraining_decision.json").write_text(json.dumps(decision, indent=2, default=str))
    return decision


if __name__ == "__main__":
    print(json.dumps(run_retraining_workflow(), indent=2, default=str))
