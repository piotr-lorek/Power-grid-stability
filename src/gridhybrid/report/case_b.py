"""Case B paragraph: explained from the selected row's own values, with no hand-written specifics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridhybrid.config import Config
from gridhybrid.metrics import as_decision
from gridhybrid.report.artefacts import Artefacts


def case_b_paragraph(a: Artefacts, cfg: Config) -> tuple[str, str]:
    """Explain Case B from the row's own values (no hand-written specifics).

    Each node is compared with the upper training tercile of *individual* values (consumers 2-4
    pooled; the producer on its own), not with the thresholds of the consumer means. Returns the
    paragraph and the matching limitation sentence for §6, so neither claims more than the row shows.
    """
    rid = int(a.worked.split("### Case B")[1].split("row_id: ")[1].split()[0])
    feats = pd.read_parquet(cfg.paths.processed_dir / "features_original_units.parquet")
    row = feats.set_index("row_id").loc[rid]
    hyb = a.bh.set_index("row_id").loc[rid]
    limitation = "The rules see consumer means and cannot express interactions of individual consumers."
    if hyb["reason"] != "disagree":
        return (f"Case B is the nearest available uncertainty case (row {rid}); see the selection line above "
                "for the counts that led to it."), limitation

    q = cfg.expert.quantile_high
    train = feats[feats["split"] == "train"]
    tau_hi = float(np.quantile(train[["tau2", "tau3", "tau4"]].to_numpy().ravel(), q))
    g_hi = float(np.quantile(train[["g2", "g3", "g4"]].to_numpy().ravel(), q))
    tau1_hi, g1_hi = float(np.quantile(train["tau1"], q)), float(np.quantile(train["g1"], q))

    expert, mlp, y = as_decision(str(hyb["expert_pred"])), int(hyb["mlp_pred"]), int(hyb["y_true"])
    who = "the MLP, which sees every individual input, is right and the rule is wrong" if mlp == y else \
          "here the rule is right and the MLP is wrong, so the review prevents an MLP error"

    def node(label: str, tau: float, g: float, t_hi: float, g_hi_: float, idx: str) -> tuple[str, bool]:
        slow, sens = tau >= t_hi, g >= g_hi_
        state = {(True, True): "slow and sensitive", (True, False): "slow but not sensitive",
                 (False, True): "sensitive but not slow", (False, False): "neither slow nor sensitive"}[(slow, sens)]
        return f"{label} is {state} (τ{idx} = {tau:.3f} s, γ{idx} = {g:.3f} s⁻¹)", slow and sens

    consumers = [node(f"consumer {i}", row[f"tau{i}"], row[f"g{i}"], tau_hi, g_hi, str(i)) for i in (2, 3, 4)]
    producer, producer_both = node("the producer", row["tau1"], row["g1"], tau1_hi, g1_hi, "1")
    hidden = [i for (_, both), i in zip(consumers, (2, 3, 4), strict=True) if both]

    if hidden:
        pattern = (f"Consumer(s) {', '.join(map(str, hidden))} are slow *and* sensitive, which the consumer "
                   "means hide: this is the limitation of mean-based facts.")
        limitation = ("The rules see consumer means and cannot express interactions of individual consumers "
                      "(Case B shows one).")
    else:
        pattern = ("No single consumer is both slow and sensitive, so this is *not* a slow, sensitive consumer "
                   "hidden by the mean.")
        if producer_both:
            pattern += (" The slow, sensitive node is the producer, and the rule base cannot use that: no fact "
                        "looks at the producer's γ, and a slow producer only counts together with slow "
                        "consumers (R4).")
            limitation = ("The rules see consumer means only, never the producer's γ, and cannot express "
                          "interactions of individual nodes (Case B's slow, sensitive node is the producer).")
    text = (f"In Case B the rule fires on the consumer *means* (`tau_c_mean` = {row['tau_c_mean']:.3f} s, "
            f"`g_c_mean` = {row['g_c_mean']:.3f} s⁻¹) and concludes {expert}. The true label is {y}: {who}. "
            f"Against the upper training tercile of individual values (consumers 2–4 pooled: τ ≥ {tau_hi:.3f} s, "
            f"γ ≥ {g_hi:.3f} s⁻¹; producer: τ1 ≥ {tau1_hi:.3f} s, γ1 ≥ {g1_hi:.3f} s⁻¹), "
            + "; ".join(c for c, _ in consumers) + f"; {producer}. {pattern} The hybrid sends the case to "
            "review instead of accepting either answer.")
    return text, limitation
