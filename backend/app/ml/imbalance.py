from typing import Tuple
import numpy as np
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def apply_imbalance_strategy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str = "class_weighted",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Applies resampling ONLY on the training split.
    Validation and testing distributions remain strictly untouched.
    """
    y_train = np.asarray(y_train).astype(int)
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())

    meta = {
        "strategy": strategy,
        "original_train_pos": pos_count,
        "original_train_neg": neg_count,
    }

    if strategy in {"original", "class_weighted"} or pos_count < 2:
        meta["resampled_train_pos"] = pos_count
        meta["resampled_train_neg"] = neg_count
        return X_train, y_train, meta

    if strategy == "random_undersampling":
        sampler = RandomUnderSampler(sampling_strategy=0.25 if neg_count > pos_count * 4 else "auto", random_state=random_state)
        X_res, y_res = sampler.fit_resample(X_train, y_train)
    elif strategy == "smote":
        k = min(5, max(1, pos_count - 1))
        sampler = SMOTE(k_neighbors=k, random_state=random_state)
        X_res, y_res = sampler.fit_resample(X_train, y_train)
    elif strategy == "smote_enn":
        k = min(5, max(1, pos_count - 1))
        sampler = SMOTEENN(smote=SMOTE(k_neighbors=k, random_state=random_state), random_state=random_state)
        X_res, y_res = sampler.fit_resample(X_train, y_train)
    else:
        raise ValueError(f"Unsupported imbalance strategy: {strategy}")

    meta["resampled_train_pos"] = int((y_res == 1).sum())
    meta["resampled_train_neg"] = int((y_res == 0).sum())
    return X_res, y_res, meta
