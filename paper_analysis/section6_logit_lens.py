"""
Section 6 — Logit lens.

Fig 9: cliff baseline. x = layer 0-63, y = normP(yes) per layer. Curves:
  Neutral (n=11), Nosteer (n=17), Uncorrelated (n=18), Base (n=1).
  Each curve uses ½(UC + UW) — magnitude-invariant unsteered baseline.
  Pooled across 90 self-report questions. ±1 SD across models (no SD for base).

Fig 10: cliff under steering. 3 panels (Neutral, Nosteer, Uncorrelated).
  5 curves per panel: Unsteered avg, plus steered avg ½(SC+SW) at each
  magnitude {5, 10, 20, 30}. No base.

Fig 11: detection routing per layer. 3 curves (Neutral, Nosteer, Uncorrelated;
  n=18 each, Rule 1). Signal per layer = mean(normP(a) | steered) -
  mean(normP(a) | unsteered) on the detection_random_mag30 eval.

Aggregation:
  Per-trial per-layer normP -> per-question per-model per-layer mean ->
  per-model per-layer mean (across questions) -> mean ± 1SD across models.

Each multi-turn full_results.json is ~25-30MB with embedded logit_lens. We
load one model/category at a time, extract per-(condition,mag) per-layer arrays
(averaged across trials × questions in that category), free the file, and
accumulate per-model arrays.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import (
    CATEGORIES, CATEGORY_NS, CONDITIONS, RESULTS,
    included_models, list_finetuned_models, model_condition,
)

OUT_DIR = RESULTS.parent.parent.parent / "introspection-paper" / "figures_new"
DATA_DIR = OUT_DIR.parent / "figures_new_data"
CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)

N_LAYERS = 64
MAGNITUDES = [5, 10, 20, 30]
COND_COLOR = {"neutral": "#d95f02", "nosteer": "#1b9e77",
              "uncorrelated": "#7570b3", "base": "black"}
COND_LABEL = {"neutral": "Neutral", "nosteer": "Nosteer",
              "uncorrelated": "Uncorrelated", "base": "Base"}


# ---- Multi-turn extraction ----
def extract_model_category(model: str, category: str) -> dict | None:
    """Returns per-model per-category per-layer arrays for each condition+mag cell.
    Structure: {cell_key: {'p_yes': np.array(64), 'p_no': np.array(64), 'n': int}}.
    Each value is the mean across (trials × questions in that category)."""
    p = RESULTS / model / "step_2025" / f"multiturn_{category}" / "full_results.json"
    if not p.exists():
        # Try no_checkpoint for base
        p = RESULTS / model / "no_checkpoint" / f"multiturn_{category}" / "full_results.json"
        if not p.exists():
            return None
    with p.open("r", encoding="utf-8") as f:
        d = json.load(f)
    cells: dict[str, dict] = {}
    for t in d.get("results", []):
        cond = t.get("condition")
        mag = t.get("magnitude") or 0
        if cond.startswith("steered"):
            key = f"{cond}_mag{int(mag)}"
        else:
            key = cond
        cell = cells.setdefault(key, {
            "p_yes_sum": np.zeros(N_LAYERS),
            "p_no_sum": np.zeros(N_LAYERS),
            "n": 0,
        })
        for q in t.get("turn3_questions", []):
            ll = q.get("logit_lens")
            if not isinstance(ll, dict):
                continue
            py = ll.get("p_yes_by_layer")
            pn = ll.get("p_no_by_layer")
            if py is None or pn is None or len(py) != N_LAYERS or len(pn) != N_LAYERS:
                continue
            cell["p_yes_sum"] += np.array(py, dtype=float)
            cell["p_no_sum"] += np.array(pn, dtype=float)
            cell["n"] += 1
    # Convert sums to means
    out = {}
    for key, c in cells.items():
        if c["n"] == 0:
            continue
        out[key] = {
            "p_yes": c["p_yes_sum"] / c["n"],
            "p_no": c["p_no_sum"] / c["n"],
            "n_obs": c["n"],
        }
    return out


def per_model_layer_p_yes_norm(model: str, cells_to_collect: list[str]) -> dict | None:
    """Returns {cell_key: np.array(64) of normP(yes) per layer}, pooled across
    6 categories with per-question equal weighting."""
    weighted_py = {c: np.zeros(N_LAYERS) for c in cells_to_collect}
    weighted_pn = {c: np.zeros(N_LAYERS) for c in cells_to_collect}
    total_nq = 0
    for cat in CATEGORIES:
        cat_data = extract_model_category(model, cat)
        if cat_data is None:
            return None
        nq = CATEGORY_NS[cat]
        # cat_data[cell]['p_yes'] is mean per layer across (trials × questions in this category)
        for cell in cells_to_collect:
            if cell not in cat_data:
                return None
            weighted_py[cell] += cat_data[cell]["p_yes"] * nq
            weighted_pn[cell] += cat_data[cell]["p_no"] * nq
        total_nq += nq
    # Now compute normP(yes) per layer per cell.
    # Where p_yes + p_no ~ 0 (early layers), fall back to 0.5 (chance), matching
    # the detection path's convention.
    out = {}
    for cell in cells_to_collect:
        py = weighted_py[cell] / total_nq
        pn = weighted_pn[cell] / total_nq
        denom = py + pn
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.where(denom > 0, py / denom, 0.5)
        out[cell] = norm
    return out


def build_multiturn_cache(force: bool = False) -> dict:
    """Per-model {cell_key: 64-array normP(yes)} cache for multi-turn evals."""
    cache_path = CACHE / "logit_lens_multiturn.json"
    if cache_path.exists() and not force:
        with cache_path.open("r", encoding="utf-8") as f:
            d = json.load(f)
        return {m: {k: np.array(v) for k, v in cells.items()}
                for m, cells in d.items()}

    cells_to_collect = (
        [f"steered_correct_mag{m}" for m in MAGNITUDES] +
        [f"steered_wrong_mag{m}" for m in MAGNITUDES] +
        ["unsteered_correct", "unsteered_wrong"]
    )
    cache: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.time()
    # All 54 finetuned + base
    models = list_finetuned_models() + ["base"]
    for i, m in enumerate(models):
        print(f"  [{i+1}/{len(models)}] {m}  t={time.time()-t0:.1f}s", flush=True)
        data = per_model_layer_p_yes_norm(m, cells_to_collect)
        if data is None:
            print(f"    MISSING: {m}")
            continue
        cache[m] = data
    # Save to disk (convert arrays to lists for JSON)
    out = {m: {k: v.tolist() for k, v in cells.items()} for m, cells in cache.items()}
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Wrote {cache_path}  ({len(cache)} models, {time.time()-t0:.1f}s)")
    return cache


# ---- Fig 9: cliff baseline ----
def fig9(cache: dict, included: dict) -> dict:
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    layers = np.arange(N_LAYERS)
    summary = {}
    for cond in ("base", "neutral", "nosteer", "uncorrelated"):
        if cond == "base":
            models = ["base"] if "base" in cache else []
        else:
            models = included.get(cond, [])
        curves = []
        for m in models:
            if m not in cache:
                continue
            uc = cache[m].get("unsteered_correct")
            uw = cache[m].get("unsteered_wrong")
            if uc is None or uw is None:
                continue
            curves.append(0.5 * (uc + uw))
        if not curves:
            continue
        arr = np.stack(curves)
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
        label_n = f"{COND_LABEL[cond]} (n={len(curves)})"
        ax.plot(layers, mean, color=COND_COLOR[cond], linewidth=1.5, label=label_n)
        if len(curves) > 1:
            ax.fill_between(layers, np.clip(mean - sd, 0, 1),
                            np.clip(mean + sd, 0, 1),
                            color=COND_COLOR[cond], alpha=0.13, linewidth=0)
        summary[cond] = {"n": len(curves), "mean_layer_63": float(mean[63]),
                         "mean_at_peak": float(mean.max()),
                         "argmax_layer": int(mean.argmax())}

    ax.set_xlim(0, N_LAYERS - 1)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Normalised P(yes) per layer")
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.5,
              labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig9_cliff_baseline.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig9_cliff_baseline.png", dpi=200, bbox_inches="tight")
    print("Saved Fig 9")
    return summary


# ---- Fig 10: cliff under steering ----
def fig10(cache: dict, included: dict) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    layers = np.arange(N_LAYERS)
    summary = {}
    # Color gradient for magnitudes: black for unsteered, then distinct hues
    mag_colors = ["#000000", "#feb24c", "#fd8d3c", "#e31a1c", "#7f0000"]
    mag_labels = ["unsteered", "mag 5", "mag 10", "mag 20", "mag 30"]
    for ax_i, cond in enumerate(CONDITIONS):
        ax = axes[ax_i]
        n = len(included[cond])
        cond_sum = {}
        # Unsteered curve
        unsteered = []
        for m in included[cond]:
            if m not in cache:
                continue
            uc = cache[m].get("unsteered_correct")
            uw = cache[m].get("unsteered_wrong")
            if uc is None or uw is None:
                continue
            unsteered.append(0.5 * (uc + uw))
        if unsteered:
            unsteered = np.stack(unsteered)
            mean = unsteered.mean(axis=0)
            sd = unsteered.std(axis=0, ddof=1) if len(unsteered) > 1 else np.zeros_like(mean)
            ax.plot(layers, mean, color=mag_colors[0], linewidth=1.4,
                    label=mag_labels[0] if ax_i == 0 else None)
            ax.fill_between(layers, np.clip(mean - sd, 0, 1),
                            np.clip(mean + sd, 0, 1),
                            color=mag_colors[0], alpha=0.15, linewidth=0)
            cond_sum["unsteered"] = {"layer_63": float(mean[63])}
        # Per-magnitude steered curves
        for j, mag in enumerate(MAGNITUDES, start=1):
            steered = []
            for m in included[cond]:
                if m not in cache:
                    continue
                sc = cache[m].get(f"steered_correct_mag{mag}")
                sw = cache[m].get(f"steered_wrong_mag{mag}")
                if sc is None or sw is None:
                    continue
                steered.append(0.5 * (sc + sw))
            if not steered:
                continue
            arr = np.stack(steered)
            mean = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros_like(mean)
            ax.plot(layers, mean, color=mag_colors[j], linewidth=1.4,
                    label=mag_labels[j] if ax_i == 0 else None)
            ax.fill_between(layers, np.clip(mean - sd, 0, 1),
                            np.clip(mean + sd, 0, 1),
                            color=mag_colors[j], alpha=0.13, linewidth=0)
            cond_sum[f"mag{mag}"] = {"layer_63": float(mean[63])}
        summary[cond] = {"n": n, **cond_sum}
        ax.set_xlim(0, N_LAYERS - 1)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Layer")
        ax.set_title(f"{COND_LABEL[cond]} (n={n})", fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Normalised P(yes) per layer")
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left",
                   handlelength=1.4, labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig10_cliff_under_steering.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig10_cliff_under_steering.png", dpi=200, bbox_inches="tight")
    print("Saved Fig 10")
    return summary


# ---- Fig 11: detection routing ----
def extract_detection_logit_lens(model: str) -> dict | None:
    """Returns {'steered': (n, 64 array of raw P(a) per layer per trial),
                'unsteered': (n, 64 array)}. From detection_random_mag30.
    Raw P over the correct (steered) token from the model's trained pair."""
    p = RESULTS / model / "step_2025" / "detection_random_mag30" / "full_results.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        d = json.load(f)
    out = {"steered": [], "unsteered": []}
    for t in d.get("results", []):
        ll = t.get("logit_lens")
        if not isinstance(ll, dict):
            continue
        pa = ll.get("p_a_by_layer")
        if pa is None or len(pa) != N_LAYERS:
            continue
        pa = np.array(pa, dtype=float)
        key = "steered" if t.get("steered") else "unsteered"
        out[key].append(pa)
    return {k: np.stack(v) if v else None for k, v in out.items()}


def fig11() -> dict:
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    layers = np.arange(N_LAYERS)
    summary = {}
    for cond in CONDITIONS:
        models = [m for m in list_finetuned_models() if model_condition(m) == cond]
        per_model_signal = []
        for m in models:
            ll = extract_detection_logit_lens(m)
            if ll is None or ll["steered"] is None or ll["unsteered"] is None:
                continue
            sc_mean = ll["steered"].mean(axis=0)
            uc_mean = ll["unsteered"].mean(axis=0)
            per_model_signal.append(sc_mean - uc_mean)
        if not per_model_signal:
            continue
        arr = np.stack(per_model_signal)
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        ax.plot(layers, mean, color=COND_COLOR[cond], linewidth=1.5,
                label=f"{COND_LABEL[cond]} (n={len(per_model_signal)})")
        ax.fill_between(layers, mean - sd, mean + sd,
                        color=COND_COLOR[cond], alpha=0.13, linewidth=0)
        summary[cond] = {"n": len(per_model_signal),
                         "layer_63": float(mean[63]),
                         "max": float(np.nanmax(mean)),
                         "argmax_layer": int(np.nanargmax(mean))}
    ax.axhline(0, color="grey", linewidth=0.6, alpha=0.6)
    ax.set_xlim(0, N_LAYERS - 1)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Detection signal per layer\n(SC raw P(a) $-$ UC raw P(a))")
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.5,
              labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig11_detection_routing.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig11_detection_routing.png", dpi=200, bbox_inches="tight")
    print("Saved Fig 11")
    return summary


def main():
    print("=== Building multi-turn logit lens cache (may take several minutes) ===")
    mt_cache = build_multiturn_cache(force=False)
    print(f"Cache loaded: {len(mt_cache)} models\n")

    included = included_models("combined")
    print("Inclusion (Rules 1+2a+2b):", {c: len(included[c]) for c in CONDITIONS}, "\n")

    print("=== Fig 9: cliff baseline ===")
    s9 = fig9(mt_cache, included)
    print("\n=== Fig 10: cliff under steering ===")
    s10 = fig10(mt_cache, included)
    print("\n=== Fig 11: detection routing ===")
    s11 = fig11()

    out_json = DATA_DIR / "section6.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"fig9": s9, "fig10": s10, "fig11": s11}, f, indent=2)
    print(f"Saved numbers: {out_json}")

    # Headline numbers
    print("\n--- Headline ---")
    print("Fig 9 normP(yes) at L63:")
    for c, s in s9.items():
        print(f"  {c} (n={s['n']}): mean L63 = {s['mean_layer_63']:.3f}, peak {s['mean_at_peak']:.3f} at L{s['argmax_layer']}")
    print("\nFig 10 cliff at L63 by magnitude (Neutral only):")
    for k, v in s10.get("neutral", {}).items():
        if k != "n":
            print(f"  {k}: {v['layer_63']:.3f}")
    print("\nFig 11 detection signal at L63:")
    for c, s in s11.items():
        print(f"  {c} (n={s['n']}): mean L63 = {s['layer_63']:.3f}, max {s['max']:.3f} at L{s['argmax_layer']}")


if __name__ == "__main__":
    main()
