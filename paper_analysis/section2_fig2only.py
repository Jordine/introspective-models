"""Fast regen of Fig 2 only (skips Fig 3 waterfall which needs full_results.json load)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from section2_multiturn import aggregate_fig2, plot_fig2
from inclusion import CONDITIONS, included_models


def main():
    included = included_models("combined")
    print("Inclusion:", {c: len(included[c]) for c in CONDITIONS})
    fig2_data = aggregate_fig2(included)
    plot_fig2(fig2_data, included)
    print("Done")


if __name__ == "__main__":
    main()
