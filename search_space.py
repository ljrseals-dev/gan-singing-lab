"""Brute Genius search definition. Adjust keys to the schema returned by the
define_search prompt. Run the plan FIRST and respect the cost ceiling."""
import itertools, json, math, sys

SPACE = {
    "generator":     ["hifigan_v1", "bigvgan", "sifigan", "vocos", "snakegan"],
    "discriminator": ["mpd+msd", "mpd+ms_stft", "mpd+cqt", "mpd+ms_stft+cqt"],
    "f0_control":    ["none", "source_filter", "harmonic_plus_noise"],
    "conditioning":  ["none", "singer", "technique_tags", "singer+technique_tags"],
    "extra_loss":    ["none", "f0_contour_cents", "microtiming", "f0_contour_cents+microtiming"],
    "data_regime":   ["licensed_only", "licensed+augmented"],
}

# Combinations that make no sense; pruned before costing.
def is_valid(c):
    # source-filter / harmonic+noise control is a generator property, only sifigan/snakegan/vocos-style hosts it here
    if c["f0_control"] == "source_filter" and c["generator"] not in ("sifigan",):
        return False
    return True

def size(space):
    return math.prod(len(v) for v in space.values())

def enumerate_combos(space, prune=is_valid):
    keys = list(space)
    for vals in itertools.product(*(space[k] for k in keys)):
        c = dict(zip(keys, vals))
        if prune is None or prune(c):
            yield c

def build_plan(space=SPACE, objective="worst_group_composite", max_cost_usd=50.0,
               proxy_cost_per_combo_usd=0.02, prune=is_valid):
    n_raw = size(space)
    n = sum(1 for _ in enumerate_combos(space, prune))
    est = n * proxy_cost_per_combo_usd
    return {
        "space": space, "objective": objective, "max_cost_usd": max_cost_usd,
        "n_combinations_raw": n_raw, "n_combinations": n,
        "estimated_cost_usd": round(est, 2),
        "within_ceiling": est <= max_cost_usd,
        "note": "Each cell is a SHORT proxy run (small data, few steps). "
                "proxy_cost_per_combo_usd is a placeholder: measure it first.",
    }

if __name__ == "__main__":
    plan = build_plan()
    print(json.dumps(plan, indent=2))
    if not plan["within_ceiling"]:
        sys.exit("Estimate exceeds ceiling: shrink SPACE or the proxy run.")
