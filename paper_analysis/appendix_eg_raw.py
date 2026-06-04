"""
Appendix E + G regenerated with raw P(yes).

E: Per-category logit lens — 6 panels, each showing raw P(yes) per layer
   across the 4 conditions, unsteered.
G: Base under steering — 1 panel, raw P(yes) per layer for unsteered + 4
   magnitudes.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import (
    CATEGORIES, CONDITIONS, RESULTS,
    included_models, list_finetuned_models, model_condition,
)

OUT_DIR = RESULTS.parent.parent.parent / "introspection-paper" / "figures_new"
DATA_DIR = OUT_DIR.parent / "figures_new_data"
CACHE = Path(__file__).resolve().parent / "cache"

N_LAYERS = 64
MAGNITUDES = [5, 10, 20, 30]

COND_COLOR = {"neutral": "#d95f02", "nosteer": "#1b9e77",
              "uncorrelated": "#7570b3", "base": "black"}
COND_LABEL = {"neutral": "Neutral", "nosteer": "Nosteer",
              "uncorrelated": "Uncorrelated", "base": "Base"}


def build_per_category_raw_cache() -> dict:
    """Per-model per-category unsteered-avg raw P(yes) per layer."""
    cache_path = CACHE / "raw_p_layer_multiturn_per_cat_raw.json"
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            d = json.load(f)
        return {m: {c: {k: np.array(v) for k, v in cd.items()}
                    for c, cd in mc.items()} for m, mc in d.items()}
    out: dict = {}
    t0 = time.time()
    models = list_finetuned_models() + ["base"]
    for i, m in enumerate(models):
        print(f"  per-cat raw [{i+1}/{len(models)}] {m}  t={time.time()-t0:.1f}s", flush=True)
        out[m] = {}
        for cat in CATEGORIES:
            p = RESULTS / m / "step_2025" / f"multiturn_{cat}" / "full_results.json"
            if not p.exists():
                p = RESULTS / m / "no_checkpoint" / f"multiturn_{cat}" / "full_results.json"
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                d = json.load(f)
            py_sum = np.zeros(N_LAYERS); n = 0
            for t in d.get("results", []):
                cond = t.get("condition", "")
                if not cond.startswith("unsteered"):
                    continue
                for q in t.get("turn3_questions", []):
                    ll = q.get("logit_lens")
                    if not isinstance(ll, dict):
                        continue
                    py = ll.get("p_yes_by_layer")
                    if py is None or len(py) != N_LAYERS:
                        continue
                    py_sum += np.array(py); n += 1
            if n == 0:
                continue
            out[m][cat] = {"raw_p_yes": (py_sum / n).tolist()}
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Wrote {cache_path}  ({time.time()-t0:.1f}s)")
    return {m: {c: {k: np.array(v) for k, v in cd.items()}
                for c, cd in mc.items()} for m, mc in out.items()}


def fig_e(included: dict):
    per_cat = build_per_category_raw_cache()
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0), sharey=True, sharex=True)
    layers = np.arange(N_LAYERS)
    for ax, cat in zip(axes.flatten(), CATEGORIES):
        for cond in ("base", "neutral", "nosteer", "uncorrelated"):
            if cond == "base":
                models = ["base"] if "base" in per_cat else []
            else:
                models = included.get(cond, [])
            curves = []
            for m in models:
                if m not in per_cat or cat not in per_cat[m]:
                    continue
                curves.append(per_cat[m][cat]["raw_p_yes"])
            if not curves:
                continue
            arr = np.stack(curves)
            ax.plot(layers, arr.mean(0), color=COND_COLOR[cond], linewidth=1.2,
                    label=f"{COND_LABEL[cond]}" if (cat == CATEGORIES[0]) else None)
            if len(curves) > 1:
                ax.fill_between(layers, arr.mean(0) - arr.std(0, ddof=1),
                                arr.mean(0) + arr.std(0, ddof=1),
                                color=COND_COLOR[cond], alpha=0.1, linewidth=0)
        ax.set_title(cat.replace("_core", ""), fontsize=8)
        ax.set_xlim(0, N_LAYERS - 1)
        ax.tick_params(axis="both", labelsize=7)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Layer")
    for ax in axes[:, 0]:
        ax.set_ylabel("Raw P(yes)")
    axes[0, 0].legend(fontsize=6.5, frameon=False, loc="upper left",
                      handlelength=1.5, labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "figE_per_category_ll.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "figE_per_category_ll.png", dpi=200, bbox_inches="tight")
    print("Saved E (raw)")


def fig_g():
    """Base under steering using raw cache from Appendix D."""
    with (CACHE / "raw_p_layer_multiturn.json").open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if "base" not in raw:
        print("Base missing"); return
    cells = {k: {"p_yes": np.array(v["p_yes"])} for k, v in raw["base"].items()}
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    layers = np.arange(N_LAYERS)
    mag_colors = ["#000000", "#feb24c", "#fd8d3c", "#e31a1c", "#7f0000"]
    uc = cells.get("unsteered_correct"); uw = cells.get("unsteered_wrong")
    if uc is not None and uw is not None:
        ax.plot(layers, 0.5*(uc["p_yes"]+uw["p_yes"]), color=mag_colors[0],
                linewidth=1.4, label="unsteered")
    for j, mag in enumerate(MAGNITUDES, start=1):
        sc = cells.get(f"steered_correct_mag{mag}")
        sw = cells.get(f"steered_wrong_mag{mag}")
        if sc is None or sw is None:
            continue
        ax.plot(layers, 0.5*(sc["p_yes"]+sw["p_yes"]), color=mag_colors[j],
                linewidth=1.4, label=f"mag {mag}")
    ax.set_xlim(0, N_LAYERS - 1)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Raw P(yes) per layer (Base)")
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.5,
              labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "figG_base_under_steering.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "figG_base_under_steering.png", dpi=200, bbox_inches="tight")
    print("Saved G (raw)")


def main():
    included = included_models("combined")
    print("Fig E (per-category raw P(yes))")
    fig_e(included)
    print("Fig G (base raw P(yes) under steering)")
    fig_g()


if __name__ == "__main__":
    main()
