"""Benign vs malignant from radiomics (+ age/sex/BMI). Model selection by stratified CV
on train+val patients only; every transform is fitted inside the training folds."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from evaluation.classification import binary_report, youden_threshold
from preprocessing.common import path

CLINICAL = ["age", "sex_male", "bmi"]


def models():
    return {
        "logistic_regression": LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
        "random_forest": RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced", random_state=0),
        "svm_rbf": SVC(C=1, probability=True, class_weight="balanced", random_state=0),
        "xgboost": XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.5, random_state=0),
    }


def main():
    out_dir = path("outputs") / "radiomics"
    df = pd.read_csv(out_dir / "features_reference.csv")
    df = df[df.malignant.notna()].copy()
    df["y"] = df.malignant.astype(bool).astype(int)
    rad = [c for c in df.columns if c.split("_")[0] in ("shape", "firstorder", "glcm", "glrlm", "glszm")]
    dev, test = df[df.split != "test"], df[df.split == "test"]
    preds = sorted(out_dir.glob("features_*.csv"))
    preds = [p for p in preds if p.name != "features_reference.csv"]
    results = dict(task="benign vs malignant (pathology-confirmed)", n_dev=len(dev), n_test=len(test),
                   n_dev_benign=int((dev.y == 0).sum()), n_test_benign=int((test.y == 0).sum()), models={})
    sets = {"radiomics": rad, "radiomics+clinical": rad + CLINICAL, "clinical_only": CLINICAL}
    for fs, cols in sets.items():
        for name, clf in models().items():
            pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 SelectKBest(f_classif, k=min(20, len(cols))), clf)
            cv = StratifiedKFold(5, shuffle=True, random_state=0)
            p_cv = cross_val_predict(pipe, dev[cols], dev.y, cv=cv, method="predict_proba")[:, 1]
            thr = youden_threshold(dev.y, p_cv)
            pipe.fit(dev[cols], dev.y)
            p = pipe.predict_proba(test[cols])[:, 1]
            r = dict(cv=binary_report(dev.y, p_cv, thr), test=binary_report(test.y, p, thr))
            for f in preds:   # sensitivity to segmentation error
                pm = pd.read_csv(f)
                m = test[["case_id", "y"]].merge(pm, on="case_id")
                if m.y.nunique() == 2:
                    r[f"test_predicted_masks_{f.stem.replace('features_', '')}"] = binary_report(
                        m.y, pipe.predict_proba(m[cols])[:, 1], thr)
            results["models"][f"{fs}/{name}"] = r
            print(f"{fs}/{name}: cv AUROC {r['cv']['auroc']:.3f} test AUROC {r['test']['auroc']:.3f}", flush=True)
    best = max(results["models"], key=lambda k: results["models"][k]["cv"]["auroc"])
    results["selected_by_cv"] = best
    try:
        import shap
        fs, name = best.split("/")
        cols = sets[fs]
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), models()[name]).fit(dev[cols], dev.y)
        Z = pipe[:-1].transform(test[cols])
        bg = pipe[:-1].transform(dev[cols])
        ex = shap.Explainer(lambda v: pipe[-1].predict_proba(v)[:, 1], bg[:60], feature_names=cols)
        sv = ex(Z, max_evals=2 * len(cols) + 1)
        imp = np.abs(sv.values).mean(0)
        results["shap_top_features"] = [[cols[i], float(imp[i])] for i in np.argsort(imp)[::-1][:12]]
    except Exception as e:
        results["shap_error"] = f"{type(e).__name__}: {e}"
    d = path("experiments") / "mass_classification"
    d.mkdir(parents=True, exist_ok=True)
    (d / "radiomics.json").write_text(json.dumps(results, indent=1))
    print("selected by CV:", best)


if __name__ == "__main__":
    main()
