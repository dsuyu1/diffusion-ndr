"""Gradient boosted trees with native missing value handling.

sklearn's HistGradientBoostingClassifier and LightGBM both learn, at every
split, which side NaN values should go to. That is the "direct missing data
predictor" Le Morvan and Varoquaux recommend comparing against imputation.
"""
from __future__ import annotations

import numpy as np


def resolve_backend(cfg: dict) -> str:
    """'auto' picks LightGBM when it is installed (much faster on Colab), else sklearn."""
    b = cfg.get("backend", "sklearn")
    if b == "auto":
        try:
            import lightgbm  # noqa: F401
            return "lightgbm"
        except ImportError:
            return "sklearn"
    return b


def make_gbdt(cfg: dict, seed: int):
    if resolve_backend(cfg) == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=cfg["max_iter"], learning_rate=cfg["learning_rate"],
            num_leaves=cfg["max_leaf_nodes"], reg_lambda=cfg["l2_regularization"],
            class_weight=cfg.get("class_weight"), random_state=seed, verbose=-1,
        )
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=cfg["max_iter"], learning_rate=cfg["learning_rate"],
        max_leaf_nodes=cfg["max_leaf_nodes"], l2_regularization=cfg["l2_regularization"],
        class_weight=cfg.get("class_weight"), early_stopping=False, random_state=seed,
    )


def score(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
