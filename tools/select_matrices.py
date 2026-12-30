"""Choose the benchmark matrices and write data/manifest.csv.

Only needed to regenerate the manifest; the Rust tool just reads the CSV.

    curl -L -o ss_index.mat https://sparse.tamu.edu/files/ss_index.mat
    curl -L -o ssstats.csv  https://sparse.tamu.edu/files/ssstats.csv
    python tools/select_matrices.py ss_index.mat ssstats.csv data/manifest.csv

Selection is a pure function of the two index files and SEED. It never looks at
how any ordering other than SuiteSparse's own AMD performs.
"""
import collections
import csv
import random
import re
import sys

import scipy.io

SEED = 20261230
MAX_PER_FAMILY = 3
HOLDOUT_FRACTION = 0.30
N_RANGE = (2_000, 200_000)
MAX_NNZ = 2_000_000
MIN_FILL_RATIO = 1.3  # below this AMD is already near-perfect: nothing to improve

# Collections whose members were contributed by the same people / come from the
# same applications, so they must not straddle the dev/holdout split.
MERGED_GROUPS = {
    "GHS_indef": "GHS", "GHS_psdef": "GHS",
    "Schenk_IBMNA": "Schenk", "Schenk_ISEI": "Schenk", "Schenk_AFE": "Schenk", "Schenk": "Schenk",
    "Boeing": "HB", "Nasa": "HB", "Cylshell": "HB", "Simon": "HB",
}
# Grab-bag groups: members are unrelated, so the family is the name stem instead.
GRAB_BAGS = {"DIMACS10", "AG-Monien"}
SKIP_KINDS = ("duplicate", "random", "counter-example")


def category(kind):
    for key, cat in [
        ("graph", "graph"), ("optimi", "optimization"), ("optimal control", "optimization"),
        ("linear programming", "optimization"), ("economic", "optimization"),
        ("circuit", "network"), ("power", "network"),
        ("structural", "mechanics"), ("fluid", "mechanics"), ("materials", "mechanics"),
        ("thermal", "mechanics"), ("2D/3D", "mechanics"), ("acoustics", "mechanics"),
        ("model reduction", "mechanics"),
    ]:
        if key in kind:
            return cat
    return "physics-other"


def stem(name):
    """Leading word of a name, keeping leading digits: 3elt_dual -> 3elt."""
    return re.match(r"[0-9]*[A-Za-z]*", name).group(0).lower()


class UnionFind(dict):
    def find(self, x):
        self.setdefault(x, x)
        while self[x] != x:
            x = self[x]
        return x

    def union(self, a, b):
        a, b = sorted((self.find(a), self.find(b)))
        self[b] = a


COLUMNS = ["split", "group", "name", "family", "category", "kind", "n", "nnz", "ref_amd_lnz", "ref_amd_flops"]


def eligible(index_path, stats_path, n_range=N_RANGE, max_nnz=MAX_NNZ):
    """Symmetric matrices of the right size on which AMD causes some fill."""
    idx = scipy.io.loadmat(index_path, squeeze_me=True)["ss_index"]
    f = {k: idx[k].item() for k in idx.dtype.names}
    with open(stats_path, newline="") as fh:
        kinds = {(r[0], r[1]): r[11] for r in list(csv.reader(fh))[2:]}

    rows = []
    for i in range(len(f["Name"])):
        group, name = str(f["Group"][i]), str(f["Name"][i])
        n, nnz, diag = int(f["nrows"][i]), int(f["nnz"][i]), int(f["nnzdiag"][i])
        lnz, kind = int(f["amd_lnz"][i]), kinds[group, name]
        if n != int(f["ncols"][i]) or f["pattern_symmetry"][i] != 1 or f["nzero"][i] != 0:
            continue
        if not n_range[0] <= n <= n_range[1] or nnz > max_nnz or lnz <= 0:
            continue
        if any(k in kind for k in SKIP_KINDS):
            continue
        lower = (nnz - diag) // 2 + n
        if lnz < MIN_FILL_RATIO * lower:
            continue
        rows.append(dict(group=group, name=name, kind=kind, category=category(kind), n=n, nnz=nnz,
                         ref_amd_lnz=lnz, ref_amd_flops=int(f["amd_flops"][i])))

    return rows


def group_by_family(rows):
    """Same collection, same name stem, or same dimensions."""
    uf = UnionFind()
    for r in rows:
        me = ("m", r["group"], r["name"])
        s = stem(r["name"])
        if r["group"] not in GRAB_BAGS:
            uf.union(me, ("g", MERGED_GROUPS.get(r["group"], r["group"])))
        if len(s) >= 3:
            uf.union(me, ("s", s))
        uf.union(me, ("d", r["n"], r["nnz"]))
    families = collections.defaultdict(list)
    for r in rows:
        families[uf.find(("m", r["group"], r["name"]))].append(r)
    return families


def main(index_path, stats_path, out_path):
    rows = eligible(index_path, stats_path)
    families = group_by_family(rows)
    rng = random.Random(SEED)
    picked = []
    for key in sorted(families, key=str):
        members = sorted(families[key], key=lambda r: (r["group"], r["name"]))
        rng.shuffle(members)
        label = min(f"{r['group']}/{stem(r['name']) or r['name']}" for r in members)
        seen, chosen = set(), []
        for r in members:  # no two with the same stem or the same dimensions
            traits = {stem(r["name"]), (r["n"], r["nnz"])}
            if not traits & seen and len(chosen) < MAX_PER_FAMILY:
                seen |= traits
                chosen.append(r)
        for r in chosen:
            r["family"] = label
        picked.append(chosen)

    # Split whole families, balanced inside each category.
    by_cat = collections.defaultdict(list)
    for chosen in picked:
        by_cat[chosen[0]["category"]].append(chosen)
    for cat in sorted(by_cat):
        fams = by_cat[cat]
        rng.shuffle(fams)
        target = HOLDOUT_FRACTION * sum(map(len, fams))
        held = 0
        for chosen in fams:
            hold = held + len(chosen) / 2 <= target
            held += len(chosen) if hold else 0
            for r in chosen:
                r["split"] = "holdout" if hold else "dev"

    out = sorted((r for c in picked for r in c), key=lambda r: (r["split"], r["group"], r["name"]))
    with open(out_path, "w", newline="\n") as fh:
        w = csv.DictWriter(fh, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"{len(rows)} eligible, {len(families)} families, {len(out)} picked, "
          f"{sum(r['nnz'] for r in out) / 1e6:.1f}M nonzeros")
    print(collections.Counter((r["split"], r["category"]) for r in out))


if __name__ == "__main__":
    main(*sys.argv[1:])
