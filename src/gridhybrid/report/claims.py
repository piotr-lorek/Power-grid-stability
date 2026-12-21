"""Claim checks: fail loudly if a qualitative sentence of the report is no longer true."""

from __future__ import annotations

from gridhybrid.report.artefacts import Artefacts

LEVEL_TOLERANCE = 0.002  # "level" means within this accuracy gap


def check_claims(a: Artefacts) -> None:
    r = a.results
    acc, missed = r["accuracy_decided"].astype(float), r["pos_missed"].astype(int)
    for hyb, mlp in (("baseline_hybrid", "baseline_mlp"), ("tuned_hybrid", "tuned_mlp")):
        assert acc[hyb] > max(acc[mlp], acc["expert"]), f"{hyb} is not the most accurate on decided cases"
        assert missed[hyb] < min(missed[mlp], missed["expert"]), f"{hyb} does not miss the fewest unstable grids"
    decided = r["decided"].astype(int)
    for hyb, mlp in (("baseline_hybrid", "baseline_mlp"), ("tuned_hybrid", "tuned_mlp")):
        assert decided["expert"] < decided[hyb] < decided[mlp], f"{hyb} does not decide between expert and MLP"
    assert r.loc["tuned_hybrid", "reviews"] < r.loc["baseline_hybrid", "reviews"], "tuning did not cut reviews"
    assert int(r.loc["tuned_hybrid", "incorrect"]) < int(r.loc["baseline_hybrid", "incorrect"])
    assert acc["tuned_mlp"] == acc[["baseline_mlp", "tuned_mlp"]].max(), "tuned MLP is not the best single classifier"
    assert a.loss_base["val_loss"].idxmin() == len(a.loss_base) - 1, "baseline val loss is not still falling"
    assert a.loss_tuned["val_loss"].idxmin() == len(a.loss_tuned) - 1, "tuned MLP val loss is not still falling"
    _check_rules_claims(a)


def _check_rules_claims(a: Artefacts) -> None:
    """The rules do not raise accuracy: abstaining does."""
    r = a.results
    for name, mlp in (("Baseline", "baseline_mlp"), ("Tuned", "tuned_mlp")):
        plain = a.no_rules_row("test", name)
        hyb = a.hybrid_row("test", name)
        # On the test set the MLP with the same review band and no rules is the more accurate one.
        assert plain["accuracy_decided"] > hyb["accuracy_decided"], f"{name}: rules improve test accuracy"
        assert plain["incorrect"] < hyb["incorrect"], f"{name}: rules reduce test errors"
        assert plain["pos_missed"] <= hyb["pos_missed"], f"{name}: rules reduce missed unstable grids"
        # Abstention alone lifts accuracy on decided cases well above the MLP's own.
        assert plain["accuracy_decided"] > float(r.loc[mlp, "accuracy_decided"]), f"{name}: abstention does not help"
        assert plain["decided"] + plain["reviews"] == hyb["decided"] + hyb["reviews"] == int(r.loc[mlp, "n"])
    # Fairness: on validation the tuned systems are level, and the baseline gap is still against the rules.
    val = {s: (a.hybrid_row("validation", s)["accuracy_decided"], a.no_rules_row("validation", s)["accuracy_decided"])
           for s in ("Baseline", "Tuned")}
    assert abs(val["Tuned"][0] - val["Tuned"][1]) < LEVEL_TOLERANCE, "tuned systems are not level on validation"
    assert val["Baseline"][1] > val["Baseline"][0], "baseline hybrid is not behind its no-rules twin on validation"
    # Disagreement reviews: the MLP is the one that is right more often.
    dis = a.th[a.th["reason"] == "disagree"]
    assert (dis["mlp_pred"] == dis["y_true"]).sum() * 2 > len(dis), "the rules are right more often than the MLP"
