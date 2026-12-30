"""Choose a later hidden test set and add it to data/manifest.csv.

    python tools/select_fresh.py ss_index.mat ssstats.csv data/manifest.csv fresh
    python tools/select_fresh.py ss_index.mat ssstats.csv data/manifest.csv final

"fresh" was for testing `dissect`, "final" for `auto`. The first selection took
from every family in its size range, so these also admit larger matrices. They
never take a matrix from an earlier set, nor a near-copy of one, and they prefer
families that were not used for development. Like the first, they never look at how
any ordering other than SuiteSparse's own AMD performs.
"""
import collections
import csv
import random
import sys

from select_matrices import COLUMNS, eligible, group_by_family, stem

SPLITS = ["dev", "holdout", "fresh", "final"]
# max_lnz and max_flops: what a laptop can factorise in memory, within about a
# minute, or for "final" a few seconds. sizes: lowest AMD flops, how many to pick.
# per_family: at most so many of a family, in all for "fresh", per size for "final".
# developed_on: earlier sets that the tested algorithm was developed on.
RULES = {
    "fresh": dict(
        seed=20261231, n_range=(2_000, 1_000_000), max_nnz=8_000_000,
        max_lnz=300_000_000, max_flops=10**12, developed_on=["dev"], per_family=3, per_size=False,
        sizes=[("large", 5e9, 24), ("medium", 1e8, 12), ("small", 0, 12)]),
    "final": dict(
        seed=20270101, n_range=(1_000, 2_000_000), max_nnz=20_000_000,
        max_lnz=300_000_000, max_flops=2 * 10**11, developed_on=["dev", "holdout", "fresh"],
        per_family=8, per_size=True,
        sizes=[("large", 5e9, 20), ("medium", 1e8, 15), ("small", 0, 15)]),
}


def main(index_path, stats_path, manifest_path, split):
    rule = RULES[split]
    earlier = SPLITS[:SPLITS.index(split)]
    with open(manifest_path, newline="") as fh:
        used = [r for r in csv.DictReader(fh) if r["split"] in earlier]
    used_ids = {(r["group"], r["name"]): r for r in used}
    near_copy = {(r["group"], stem(r["name"])) for r in used}
    dimensions = {(int(r["n"]), int(r["nnz"])) for r in used}

    rows = eligible(index_path, stats_path, rule["n_range"], rule["max_nnz"])
    rng = random.Random(rule["seed"])
    picked = []
    count = collections.Counter()
    taken = set()
    pool = []
    for key, members in sorted(group_by_family(rows).items(), key=lambda kv: str(kv[0])):
        relatives = [used_ids[r["group"], r["name"]] for r in members if (r["group"], r["name"]) in used_ids]
        seen = [r["family"] for r in relatives if r["split"] in rule["developed_on"]]
        # A family with something in an earlier set keeps its label from there.
        labels = seen or [r["family"] for r in relatives] or [
            f"{r['group']}/{stem(r['name']) or r['name']}" for r in members]
        for r in members:
            me = (r["group"], r["name"])
            if me in used_ids or (r["group"], stem(r["name"])) in near_copy:
                continue
            if (r["n"], r["nnz"]) in dimensions:
                continue
            if r["ref_amd_lnz"] > rule["max_lnz"] or r["ref_amd_flops"] > rule["max_flops"]:
                continue
            pool.append(dict(r, split=split, family=min(labels), seen=bool(seen)))
    pool.sort(key=lambda r: (r["group"], r["name"]))
    rng.shuffle(pool)
    pool.sort(key=lambda r: r["seen"])  # stable: unseen families first

    high = float("inf")
    for title, low, wanted in rule["sizes"]:
        mine = [r for r in pool if low <= r["ref_amd_flops"] < high]
        chosen = []
        if rule["per_size"]:
            count.clear()
        for r in mine:
            traits = {(r["group"], stem(r["name"])), (r["n"], r["nnz"])}
            if len(chosen) < wanted and count[r["family"]] < rule["per_family"] and not traits & taken:
                taken |= traits
                count[r["family"]] += 1
                chosen.append(r)
        print(f"{title}: {len(chosen)} of {len(mine)}, "
              f"{sum(not r['seen'] for r in chosen)} from families not developed on")
        picked += chosen
        high = low

    picked.sort(key=lambda r: (r["group"], r["name"]))
    with open(manifest_path, "w", newline="\n") as fh:
        w = csv.DictWriter(fh, COLUMNS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(used + picked)
    print(f"{sum(r['nnz'] for r in picked) / 1e6:.1f}M nonzeros, "
          f"{len({r['family'] for r in picked})} families")


if __name__ == "__main__":
    main(*sys.argv[1:])
