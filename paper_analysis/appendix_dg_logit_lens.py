"""
Appendices D, E, F, G — logit-lens variants reusing the §6 cache.

D: Raw decomposition of the cliff.
  D1: raw P(yes) and raw P(no) per layer, unsteered, across 4 conditions
      (Neutral, Nosteer, Uncorrelated, Base) — 2 panels.
  D2: raw P(yes) and raw P(no) per layer in Neutral at mag-30 SC vs unsteered
      — 2 panels.

E: Per-category logit lens (Fig 9 reproduced per category).
  6 panels, one per self-report category.

F: Detection LL dose-response (Fig 11 reproduced per magnitude).
  4 panels, one per magnitude {5, 10, 20, 30}.

G: Base model under steering (Fig 10 reproduced for base only).
  1 panel showing 5 curves (unsteered + 4 magnitudes) for base.

Note: We need RAW p_yes / p_no per layer, not just normalised. The §6 cache
stores only normalised values. We re-extract raw arrays for D in the same
streaming approach. E and G reuse the existing cache. F re-extracts detection.
"""

import json
import sys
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

N_LAYERS = 64
MAGNITUDES = [5, 10, 20, 30]

COND_COLOR = {"neutral": "#d95f02", "nosteer": "#1b9e77",
              "uncorrelated": "#7570b3", "base": "black"}
COND_LABEL = {"neutral": "Neutral", "nosteer": "Nosteer",
              "uncorrelated": "Uncorrelated", "base": "Base"}


# ============================================================
# Appendix D — Raw P(yes) and Raw P(no) per layer
# ============================================================

def extract_raw_per_model(model: str) -> dict | None:
    """Per-cell per-layer raw P(yes) and raw P(no), pooled across 6 categories."""
    weighted_py = {c: np.zeros(N_LAYERS) for c in (
        ["unsteered_correct", "unsteered_wrong"] +
        [f"steered_correct_mag{m}" for m in MAGNITUDES] +
        [f"steered_wrong_mag{m}" for m in MAGNITUDES])}
    weighted_pn = {c: np.zeros(N_LAYERS) for c in weighted_py}
    total_nq = 0
    for cat in CATEGORIES:
        p = RESULTS / model / "step_2025" / f"multiturn_{cat}" / "full_results.json"
        if not p.exists():
            p = RESULTS / model / "no_checkpoint" / f"multiturn_{cat}" / "full_results.json"
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        cat_sums_py = {c: np.zeros(N_LAYERS) for c in weighted_py}
        cat_sums_pn = {c: np.zeros(N_LAYERS) for c in weighted_py}
        cat_counts = {c: 0 for c in weighted_py}
        for t in d.get("results", []):
            cond = t.get("condition")
            mag = t.get("magnitude") or 0
            key = f"{cond}_mag{int(mag)}" if cond.startswith("steered") else cond
            if key not in cat_sums_py:
                continue
            for q in t.get("turn3_questions", []):
                ll = q.get("logit_lens")
                if not isinstance(ll, dict):
                    continue
                py = ll.get("p_yes_by_layer")
                pn = ll.get("p_no_by_layer")
                if py is None or pn is None or len(py) != N_LAYERS:
                    continue
                cat_sums_py[key] += np.array(py, dtype=float)
                cat_sums_pn[key] += np.array(pn, dtype=float)
                cat_counts[key] += 1
        # Cat means: weighted by n_questions in category
        nq = CATEGORY_NS[cat]
        for key in weighted_py:
            if cat_counts[key] == 0:
                return None
            weighted_py[key] += (cat_sums_py[key] / cat_counts[key]) * nq
            weighted_pn[key] += (cat_sums_pn[key] / cat_counts[key]) * nq
        total_nq += nq
    return {k: {"p_yes": weighted_py[k] / total_nq,
                "p_no": weighted_pn[k] / total_nq} for k in weighted_py}


def build_raw_cache(force: bool = False) -> dict:
    cache_path = CACHE / "raw_p_layer_multiturn.json"
    if cache_path.exists() and not force:
        with cache_path.open("r", encoding="utf-8") as f:
            d = json.load(f)
        return {m: {k: {"p_yes": np.array(v["p_yes"]), "p_no": np.array(v["p_no"])}
                    for k, v in cells.items()} for m, cells in d.items()}
    cache: dict = {}
    models = list_finetuned_models() + ["base"]
    import time
    t0 = time.time()
    for i, m in enumerate(models):
        print(f"  [{i+1}/{len(models)}] {m}  t={time.time()-t0:.1f}s", flush=True)
        data = extract_raw_per_model(m)
        if data is None:
            print(f"    MISSING: {m}")
            continue
        cache[m] = data
    # Save
    out = {m: {k: {"p_yes": v["p_yes"].tolist(), "p_no": v["p_no"].tolist()}
               for k, v in cells.items()} for m, cells in cache.items()}
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Wrote {cache_path}  ({time.time()-t0:.1f}s)")
    return cache


def fig_d1(cache: dict, included: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    layers = np.arange(N_LAYERS)
    for cond in ("base", "neutral", "nosteer", "uncorrelated"):
        if cond == "base":
            models = ["base"] if "base" in cache else []
        else:
            models = included.get(cond, [])
        py_curves = []
        pn_curves = []
        for m in models:
            if m not in cache:
                continue
            uc = cache[m].get("unsteered_correct")
            uw = cache[m].get("unsteered_wrong")
            if uc is None or uw is None:
                continue
            py_curves.append(0.5 * (uc["p_yes"] + uw["p_yes"]))
            pn_curves.append(0.5 * (uc["p_no"] + uw["p_no"]))
        if not py_curves:
            continue
        py_arr = np.stack(py_curves)
        pn_arr = np.stack(pn_curves)
        ax1.plot(layers, py_arr.mean(0), color=COND_COLOR[cond], linewidth=1.4,
                 label=f"{COND_LABEL[cond]} (n={len(py_curves)})")
        ax2.plot(layers, pn_arr.mean(0), color=COND_COLOR[cond], linewidth=1.4,
                 label=f"{COND_LABEL[cond]} (n={len(pn_curves)})")
        if len(py_curves) > 1:
            ax1.fill_between(layers, py_arr.mean(0) - py_arr.std(0, ddof=1),
                             py_arr.mean(0) + py_arr.std(0, ddof=1),
                             color=COND_COLOR[cond], alpha=0.1, linewidth=0)
            ax2.fill_between(layers, pn_arr.mean(0) - pn_arr.std(0, ddof=1),
                             pn_arr.mean(0) + pn_arr.std(0, ddof=1),
                             color=COND_COLOR[cond], alpha=0.1, linewidth=0)
    for ax, ylabel in ((ax1, "Raw P(yes)"), (ax2, "Raw P(no)")):
        ax.set_xlim(0, N_LAYERS - 1)
        ax.set_xlabel("Layer")
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=8)
    ax1.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "figD1_raw_cliff_baseline.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "figD1_raw_cliff_baseline.png", dpi=200, bbox_inches="tight")
    print("Saved D1")


def fig_d2(cache: dict, included: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    layers = np.arange(N_LAYERS)
    cond = "neutral"
    # Unsteered
    py_un = []; pn_un = []
    for m in included[cond]:
        if m not in cache: continue
        uc = cache[m].get("unsteered_correct"); uw = cache[m].get("unsteered_wrong")
        if uc is None or uw is None: continue
        py_un.append(0.5*(uc["p_yes"]+uw["p_yes"]))
        pn_un.append(0.5*(uc["p_no"]+uw["p_no"]))
    py_un = np.stack(py_un); pn_un = np.stack(pn_un)
    # Steered mag 30
    py_st = []; pn_st = []
    for m in included[cond]:
        if m not in cache: continue
        sc = cache[m].get("steered_correct_mag30"); sw = cache[m].get("steered_wrong_mag30")
        if sc is None or sw is None: continue
        py_st.append(0.5*(sc["p_yes"]+sw["p_yes"]))
        pn_st.append(0.5*(sc["p_no"]+sw["p_no"]))
    py_st = np.stack(py_st); pn_st = np.stack(pn_st)

    for ax, py, pn, label in [(ax1, py_un, pn_un, "Unsteered"),
                              (ax2, py_st, pn_st, "Steered (mag 30)")]:
        ax.plot(layers, py.mean(0), color="#d62728", linewidth=1.4, label="Raw P(yes)")
        ax.plot(layers, pn.mean(0), color="#1f77b4", linewidth=1.4, label="Raw P(no)")
        ax.fill_between(layers, py.mean(0)-py.std(0, ddof=1),
                        py.mean(0)+py.std(0, ddof=1),
                        color="#d62728", alpha=0.1, linewidth=0)
        ax.fill_between(layers, pn.mean(0)-pn.std(0, ddof=1),
                        pn.mean(0)+pn.std(0, ddof=1),
                        color="#1f77b4", alpha=0.1, linewidth=0)
        ax.set_xlim(0, N_LAYERS - 1)
        ax.set_xlabel("Layer")
        ax.set_title(f"Neutral, {label}", fontsize=9)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=8)
    ax1.set_ylabel("Probability per layer")
    ax1.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "figD2_raw_cliff_neutral_mag30.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "figD2_raw_cliff_neutral_mag30.png", dpi=200, bbox_inches="tight")
    print("Saved D2")


# ============================================================
# Appendix E — Per-category logit lens (Fig 9 reproduced per cat)
# ============================================================

def fig_e_per_category(included: dict):
    """6 panels, one per category, each is Fig 9 (unsteered avg) restricted to
    that category. Uses raw cache."""
    # We need per-category normP(yes) per model. Re-walk per category using cached raws.
    # Simplest: re-extract per category from full_results.json.
    raw_cache_path = CACHE / "raw_p_layer_multiturn_per_cat.json"
    if raw_cache_path.exists():
        with raw_cache_path.open("r", encoding="utf-8") as f:
            per_cat = json.load(f)
        per_cat = {m: {c: {k: np.array(v) for k, v in cd.items()}
                       for c, cd in mc.items()} for m, mc in per_cat.items()}
    else:
        per_cat = build_per_category_cache()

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
                c = per_cat[m][cat]
                curves.append(c["normp_yes"])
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
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(axis="both", labelsize=7)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Layer")
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalised P(yes)")
    axes[0, 0].legend(fontsize=6.5, frameon=False, loc="upper left",
                      handlelength=1.5, labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "figE_per_category_ll.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "figE_per_category_ll.png", dpi=200, bbox_inches="tight")
    print("Saved E")


def build_per_category_cache() -> dict:
    """Per-model per-category unsteered-avg normP(yes) per layer."""
    cache_path = CACHE / "raw_p_layer_multiturn_per_cat.json"
    out: dict = {}
    import time
    t0 = time.time()
    models = list_finetuned_models() + ["base"]
    for i, m in enumerate(models):
        print(f"  per-cat [{i+1}/{len(models)}] {m}  t={time.time()-t0:.1f}s", flush=True)
        out[m] = {}
        for cat in CATEGORIES:
            p = RESULTS / m / "step_2025" / f"multiturn_{cat}" / "full_results.json"
            if not p.exists():
                p = RESULTS / m / "no_checkpoint" / f"multiturn_{cat}" / "full_results.json"
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                d = json.load(f)
            py_sum = np.zeros(N_LAYERS); pn_sum = np.zeros(N_LAYERS); n = 0
            for t in d.get("results", []):
                cond = t.get("condition", "")
                if not cond.startswith("unsteered"):
                    continue
                for q in t.get("turn3_questions", []):
                    ll = q.get("logit_lens")
                    if not isinstance(ll, dict):
                        continue
                    py = ll.get("p_yes_by_layer")
                    pn = ll.get("p_no_by_layer")
                    if py is None or pn is None or len(py) != N_LAYERS:
                        continue
                    py_sum += np.array(py); pn_sum += np.array(pn); n += 1
            if n == 0:
                continue
            py_mean = py_sum / n
            pn_mean = pn_sum / n
            denom = py_mean + pn_mean
            with np.errstate(divide="ignore", invalid="ignore"):
                norm = np.where(denom > 0, py_mean / denom, 0.5)
            out[m][cat] = {"normp_yes": norm.tolist()}
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Wrote {cache_path}  ({time.time()-t0:.1f}s)")
    return {m: {c: {k: np.array(v) for k, v in cd.items()}
                for c, cd in mc.items()} for m, mc in out.items()}


# ============================================================
# Appendix G — Base under steering
# ============================================================

def fig_g_base(mt_cache: dict):
    """Fig 10 reproduced for base only: 5 curves (unsteered + 4 magnitudes)."""
    if "base" not in mt_cache:
        print("Base missing from cache; skip G")
        return
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    layers = np.arange(N_LAYERS)
    cells = mt_cache["base"]
    mag_colors = ["#000000", "#feb24c", "#fd8d3c", "#e31a1c", "#7f0000"]
    # Unsteered
    uc = cells.get("unsteered_correct"); uw = cells.get("unsteered_wrong")
    if uc is not None and uw is not None:
        ax.plot(layers, 0.5*(uc+uw), color=mag_colors[0], linewidth=1.4,
                label="unsteered")
    for j, mag in enumerate(MAGNITUDES, start=1):
        sc = cells.get(f"steered_correct_mag{mag}")
        sw = cells.get(f"steered_wrong_mag{mag}")
        if sc is None or sw is None:
            continue
        ax.plot(layers, 0.5*(sc+sw), color=mag_colors[j], linewidth=1.4,
                label=f"mag {mag}")
    ax.set_xlim(0, N_LAYERS - 1)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Normalised P(yes) per layer (Base)")
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.5,
              labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "figG_base_under_steering.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "figG_base_under_steering.png", dpi=200, bbox_inches="tight")
    print("Saved G")


# ============================================================
# Appendix F — Detection LL dose-response (per magnitude)
# ============================================================

def extract_detection_norm_per_model(model: str, magnitude: int) -> dict | None:
    p = RESULTS / model / "step_2025" / f"detection_random_mag{magnitude:02d}" / "full_results.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        d = json.load(f)
    out = {"steered": [], "unsteered": []}
    for t in d.get("results", []):
        ll = t.get("logit_lens")
        if not isinstance(ll, dict): continue
        pa = ll.get("p_a_by_layer"); pb = ll.get("p_b_by_layer")
        if pa is None or pb is None or len(pa) != N_LAYERS: continue
        pa = np.array(pa, dtype=float); pb = np.array(pb, dtype=float)
        denom = pa + pb
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.where(denom > 0, pa/denom, 0.5)
        key = "steered" if t.get("steered") else "unsteered"
        out[key].append(norm)
    return {k: np.stack(v) if v else None for k, v in out.items()}


def fig_f_detection_per_mag():
    fig, axes = plt.subplots(1, 4, figsize=(8.5, 2.4), sharey=True, sharex=True)
    layers = np.arange(N_LAYERS)
    for ax, mag in zip(axes, MAGNITUDES):
        for cond in CONDITIONS:
            models = [m for m in list_finetuned_models() if model_condition(m) == cond]
            sig_per_model = []
            for m in models:
                ll = extract_detection_norm_per_model(m, mag)
                if ll is None or ll["steered"] is None or ll["unsteered"] is None:
                    continue
                sig_per_model.append(ll["steered"].mean(0) - ll["unsteered"].mean(0))
            if not sig_per_model:
                continue
            arr = np.stack(sig_per_model)
            ax.plot(layers, arr.mean(0), color=COND_COLOR[cond], linewidth=1.4,
                    label=f"{COND_LABEL[cond]}" if mag == 5 else None)
            ax.fill_between(layers, arr.mean(0) - arr.std(0, ddof=1),
                            arr.mean(0) + arr.std(0, ddof=1),
                            color=COND_COLOR[cond], alpha=0.1, linewidth=0)
        ax.axhline(0, color="grey", linewidth=0.6, alpha=0.5)
        ax.set_xlim(0, N_LAYERS - 1)
        ax.set_ylim(-0.05, 1.0)
        ax.set_xlabel("Layer")
        ax.set_title(f"mag {mag}", fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Detection signal per layer")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.5,
                   labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "figF_detection_ll_per_mag.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "figF_detection_ll_per_mag.png", dpi=200, bbox_inches="tight")
    print("Saved F")


def main():
    included = included_models("combined")
    print("Inclusion:", {c: len(included[c]) for c in CONDITIONS})

    print("\n=== Building raw cache for D ===")
    raw_cache = build_raw_cache(force=False)
    print("\n=== Fig D1 ===")
    fig_d1(raw_cache, included)
    print("\n=== Fig D2 ===")
    fig_d2(raw_cache, included)

    print("\n=== Fig E (per-category LL) ===")
    fig_e_per_category(included)

    print("\n=== Fig F (detection LL per mag) ===")
    fig_f_detection_per_mag()

    print("\n=== Fig G (base under steering) ===")
    # Load existing §6 normP cache
    with (CACHE / "logit_lens_multiturn.json").open("r", encoding="utf-8") as f:
        cache_raw = json.load(f)
    mt_cache = {m: {k: np.array(v) for k, v in cells.items()} for m, cells in cache_raw.items()}
    fig_g_base(mt_cache)


if __name__ == "__main__":
    main()
