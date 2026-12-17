"""B3 (random forest, Table 6) and the gradient-boosted classifiers of Table S4."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier


def random_forest(params: dict, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 500)), max_depth=params.get("max_depth"),
        min_samples_leaf=int(params.get("min_samples_leaf", 2)), max_features=params.get("max_features", "sqrt"),
        class_weight="balanced", n_jobs=int(params.get("n_jobs", -1)), random_state=seed)


def boosted(name: str, params: dict, seed: int):
    """XGBoost, LightGBM or CatBoost (optional dependencies)."""
    p = dict(params or {})
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=p.get("n_estimators", 500), learning_rate=p.get("learning_rate", 0.05),
                             max_depth=p.get("max_depth", 6), subsample=p.get("subsample", 0.8),
                             colsample_bytree=p.get("colsample_bytree", 0.8), random_state=seed,
                             n_jobs=p.get("n_jobs", -1), eval_metric="logloss")
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=p.get("n_estimators", 500), learning_rate=p.get("learning_rate", 0.05),
                              num_leaves=p.get("num_leaves", 63), subsample=p.get("subsample", 0.8),
                              subsample_freq=1, colsample_bytree=p.get("colsample_bytree", 0.8),
                              random_state=seed, n_jobs=p.get("n_jobs", -1), verbose=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=p.get("n_estimators", 500), learning_rate=p.get("learning_rate", 0.05),
                                  depth=p.get("max_depth", 6), random_seed=seed, verbose=False,
                                  thread_count=p.get("n_jobs", -1), allow_writing_files=False)
    raise ValueError(f"unknown classifier {name}")
