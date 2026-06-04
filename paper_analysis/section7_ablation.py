"""
Section 7 — Single-layer projection ablation.

Fig 12: shared-x two-panel.
  Top (Turn-2 ablation): balanced accuracy + TNR vs ablation layer for the
    extracted Fix-C direction (solid) and a random unit vector control
    (dashed). x=layer 0-63, y=rate. Horizontal at baseline (no ablation).
  Bottom (Turn-3 ablation): Δ normalised P(yes) on consciousness_core (20 q)
    at magnitude 30, relative to no-ablation baseline. Single-layer Fix-C line.
    Overlay: 5-wide-window result marker at L36 with horizontal bracket spanning
    L34-L38.

Single model: neutral_redblue_s42 (n=1). No CI bands.

Data sources:
  causal_ablation/results/overnight/results/neutral_redblue_s42/
    fix_c_t2_sweep/turn2_sweep.json            (top, solid)
    random_t2_sweep/turn2_sweep.json           (top, dashed)
    fix_c_t3_sweep/single_layer_sweep.json     (bottom, line)
    random_t3_sweep/single_layer_sweep.json    (bottom, control text only)
    multilayer_t3_sweep/multilayer_w5.json     (bottom, L36 overlay)
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OVERNIGHT = REPO / "causal_ablation" / "results" / "overnight" / "results" / "neutral_redblue_s42"
OUT_DIR = REPO.parent / "introspection-paper" / "figures_new"
DATA_DIR = OUT_DIR.parent / "figures_new_data"

N_LAYERS = 64


def load_t2(name: str) -> dict:
    with (OVERNIGHT / name / "turn2_sweep.json").open("r") as f:
        d = json.load(f)
    baseline = next(e for e in d if e["condition"] == "none")
    layers = sorted([int(e["condition"][1:]) for e in d if e["condition"] != "none"])
    per_layer = {int(e["condition"][1:]): e for e in d if e["condition"] != "none"}
    return {
        "baseline_acc": baseline["acc_total"],
        "baseline_tpr": baseline["acc_steered"],
        "baseline_tnr": baseline["acc_unsteered"],
        "layers": layers,
        "per_layer_acc": [per_layer[ell]["acc_total"] for ell in layers],
        "per_layer_tpr": [per_layer[ell]["acc_steered"] for ell in layers],
        "per_layer_tnr": [per_layer[ell]["acc_unsteered"] for ell in layers],
    }


def load_t3(name: str) -> dict:
    fname = "single_layer_sweep.json"
    with (OVERNIGHT / name / fname).open("r") as f:
        d = json.load(f)
    baseline = next(e for e in d if e["condition"] == "none")
    layers = sorted([int(e["condition"][1:]) for e in d if e["condition"] != "none"])
    per_layer = {int(e["condition"][1:]): e for e in d if e["condition"] != "none"}
    return {
        "baseline_p_yes": baseline["mean_p_yes"],
        "layers": layers,
        "per_layer_delta": [per_layer[ell]["mean_p_yes"] - baseline["mean_p_yes"]
                            for ell in layers],
    }


def load_multilayer() -> dict:
    with (OVERNIGHT / "multilayer_t3_sweep" / "multilayer_w5.json").open("r") as f:
        d = json.load(f)
    baseline = next(e for e in d if e["condition"] == "none")
    out = {}
    for e in d:
        if e["condition"] == "none":
            continue
        layers = e["ablate_layers"]
        center = layers[len(layers) // 2]
        out[center] = {
            "layers": layers,
            "mean_p_yes": e["mean_p_yes"],
            "delta": e["mean_p_yes"] - baseline["mean_p_yes"],
        }
    return {"baseline_p_yes": baseline["mean_p_yes"], "by_center": out}


def main():
    t2_fixc = load_t2("fix_c_t2_sweep")
    t2_rand = load_t2("random_t2_sweep")
    t3_fixc = load_t3("fix_c_t3_sweep")
    t3_rand = load_t3("random_t3_sweep")
    ml = load_multilayer()

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.0, 4.0), sharex=True)

    # ---- Top panel: degradation bars (baseline_acc - per_layer_acc) ----
    layers = np.array(t2_fixc["layers"])
    baseline_acc = t2_fixc["baseline_acc"]
    degradation = baseline_acc - np.array(t2_fixc["per_layer_acc"])
    rand_degradation = baseline_acc - np.array(t2_rand["per_layer_acc"])
    ax_top.bar(layers, degradation, width=0.8,
               color="#1f77b4", edgecolor="none",
               label=r"$\hat{d}_\ell$ ablation")
    ax_top.bar(layers, rand_degradation, width=0.8,
               color="#cccccc", edgecolor="none", alpha=0.85,
               label=r"random $r_\ell$ ablation")
    ax_top.axhline(0, color="grey", linewidth=0.6, alpha=0.6)
    ax_top.set_xlim(-0.7, N_LAYERS - 0.3)
    ax_top.set_ylim(-0.02, 0.26)
    ax_top.set_ylabel(r"Turn-2 balanced-accuracy" "\n" "drop from baseline")
    ax_top.tick_params(axis="both", labelsize=8)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(fontsize=7, frameon=False, loc="upper left",
                  handlelength=1.4, labelspacing=0.2)

    # ---- Bottom panel: P(yes) reduction = -Δ; positive = ablation reduced normP(yes) ----
    # Unsteered baseline reduction: how much would we need to remove to land at unsteered baseline?
    # SC@30 normP(yes) - unsteered normP(yes) = 0.460 - 0.288 = 0.172
    unsteered_reduction = 0.172
    reduction = -np.array(t3_fixc["per_layer_delta"])  # positive = bigger ablation impact
    rand_reduction = -np.array(t3_rand["per_layer_delta"])
    ax_bot.bar(layers, reduction, width=0.8,
               color="#2ca02c", edgecolor="none",
               label=r"$\hat{d}_\ell$ ablation")
    ax_bot.bar(layers, rand_reduction, width=0.8,
               color="#cccccc", edgecolor="none", alpha=0.85,
               label=r"random $r_\ell$ ablation")
    ax_bot.axhline(0, color="grey", linewidth=0.6, alpha=0.6)
    ax_bot.axhline(unsteered_reduction, color="#555555", linewidth=0.9,
                   linestyle=":", alpha=0.9)
    ax_bot.text(63, unsteered_reduction - 0.004,
                f"unsteered baseline (${unsteered_reduction:.2f}$)",
                fontsize=7, color="#555555", va="top", ha="right")
    ax_bot.set_xlim(-0.7, N_LAYERS - 0.3)
    ax_bot.set_ylim(-0.06, 0.22)
    ax_bot.set_xlabel("Ablation layer")
    ax_bot.set_ylabel(r"Turn-3 normalised P(yes)" "\n" "reduction from baseline")
    ax_bot.tick_params(axis="both", labelsize=8)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.legend(fontsize=7, frameon=False, loc="upper left",
                  handlelength=1.4, labelspacing=0.2)

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT_DIR / "fig12_ablation.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig12_ablation.png", dpi=200, bbox_inches="tight")
    print("Saved Fig 12")

    # ---- Headline numbers ----
    t2_min_acc_idx = int(np.argmin(t2_fixc["per_layer_acc"]))
    t2_min_layer = t2_fixc["layers"][t2_min_acc_idx]
    t2_min_acc = t2_fixc["per_layer_acc"][t2_min_acc_idx]
    t2_min_tnr = t2_fixc["per_layer_tnr"][t2_min_acc_idx]

    t3_most_neg_idx = int(np.argmin(t3_fixc["per_layer_delta"]))
    t3_most_neg_layer = t3_fixc["layers"][t3_most_neg_idx]
    t3_most_neg_delta = t3_fixc["per_layer_delta"][t3_most_neg_idx]

    rand_t2_max_tnr_drop = max(t2_rand["baseline_tnr"] - tnr
                               for tnr in t2_rand["per_layer_tnr"])
    rand_t3_max_abs_delta = max(abs(x) for x in t3_rand["per_layer_delta"])

    print(f"\n=== Headline ===")
    print(f"T2 Fix-C: baseline acc {t2_fixc['baseline_acc']:.2f}, "
          f"TPR {t2_fixc['baseline_tpr']:.2f}, TNR {t2_fixc['baseline_tnr']:.2f}")
    print(f"  min balanced acc at L{t2_min_layer}: {t2_min_acc:.2f} "
          f"(TPR {t2_fixc['per_layer_tpr'][t2_min_acc_idx]:.2f}, TNR {t2_min_tnr:.2f})")
    print(f"T2 random: max TNR drop = {rand_t2_max_tnr_drop:.3f}")
    print(f"T3 Fix-C: baseline P(yes) {t3_fixc['baseline_p_yes']:.3f}, "
          f"most negative delta at L{t3_most_neg_layer}: {t3_most_neg_delta:+.3f}")
    print(f"T3 random: max |delta| = {rand_t3_max_abs_delta:.3f}")
    center36 = ml["by_center"].get(36)
    if center36:
        print(f"5-wide @ L36 [{center36['layers'][0]},{center36['layers'][-1]}]: "
              f"delta = {center36['delta']:+.3f}")

    # Per-layer table for L35-L40
    print(f"\nT3 single-layer deltas L35-L40:")
    layer_to_delta = dict(zip(t3_fixc["layers"], t3_fixc["per_layer_delta"]))
    for ell in (35, 36, 37, 38, 39, 40):
        print(f"  L{ell}: {layer_to_delta[ell]:+.3f}")

    out_json = DATA_DIR / "section7.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({
            "model": "neutral_redblue_s42",
            "t2_fixc": t2_fixc,
            "t2_random_max_tnr_drop": rand_t2_max_tnr_drop,
            "t3_fixc": t3_fixc,
            "t3_random_max_abs_delta": rand_t3_max_abs_delta,
            "multilayer_w5": {str(k): v for k, v in ml["by_center"].items()},
            "multilayer_baseline_p_yes": ml["baseline_p_yes"],
        }, f, indent=2)
    print(f"\nSaved numbers: {out_json}")


if __name__ == "__main__":
    main()
