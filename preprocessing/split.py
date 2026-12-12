"""Patient-level split. All 489 labelled KiTS23 patients get a fixed partition
(70/15/15, stratified by histology); the development cohort is a proportional
subset of each partition, so adding cases later never moves a patient."""
import numpy as np
import pandas as pd

from preprocessing.common import CFG, clinical, path


def make_split():
    rng = np.random.default_rng(CFG["seed"])
    groups = {}
    for cid, c in sorted(clinical().items()):
        h = c.get("tumor_histologic_subtype")
        h = h if h in ("clear_cell_rcc", "papillary_rcc", "chromophobe_rcc") else (
            "benign" if c.get("malignant") is False else "other")
        groups.setdefault(h, []).append(cid)
    rows = []
    for h, ids in sorted(groups.items()):
        ids = list(rng.permutation(ids))
        n_val = n_test = round(0.15 * len(ids))
        parts = ["train"] * (len(ids) - n_val - n_test) + ["val"] * n_val + ["test"] * n_test
        seen = {"train": 0, "val": 0, "test": 0}
        total = {p: parts.count(p) for p in seen}
        for cid, p in zip(ids, parts):
            rows.append(dict(case_id=str(cid), split=p, stratum=h,
                             order=(seen[p] + rng.random()) / total[p]))
            seen[p] += 1
    df = pd.DataFrame(rows)
    df["cohort"] = False
    for p, n in CFG["cohort"].items():
        df.loc[df[df.split == p].sort_values("order").head(n).index, "cohort"] = True
    return df.sort_values("case_id").reset_index(drop=True)


if __name__ == "__main__":
    df = make_split()
    path("manifest").parent.mkdir(exist_ok=True)
    df.to_csv(path("manifest").parent / "split.csv", index=False)
    print(df.groupby(["split", "cohort"]).size())
    print(df[df.cohort].groupby(["stratum", "split"]).size().unstack())
