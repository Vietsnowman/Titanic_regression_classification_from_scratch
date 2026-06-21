import numpy as np


def stratified_train_valid_split(y, valid_size=0.2, seed=42):
    """Chia train/validation có giữ tỷ lệ class 0/1."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)

    train_idx = []
    valid_idx = []

    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)

        n_valid = int(round(len(idx) * valid_size))
        valid_idx.extend(idx[:n_valid])
        train_idx.extend(idx[n_valid:])

    return np.array(sorted(train_idx)), np.array(sorted(valid_idx))


def stratified_kfold_indices(y, n_splits=5, seed=42):
    """Tạo K-fold có giữ tỷ lệ class 0/1."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)

    folds = [[] for _ in range(n_splits)]

    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)

        for i, row_id in enumerate(idx):
            folds[i % n_splits].append(int(row_id))

    all_ids = set(range(len(y)))
    output = []

    for fold in folds:
        valid_idx = np.array(sorted(fold))
        train_idx = np.array(sorted(list(all_ids - set(fold))))
        output.append((train_idx, valid_idx))

    return output


def kfold_indices(n_samples, n_splits=5, seed=42):
    """K-fold thường dùng cho regression."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n_samples)
    rng.shuffle(idx)

    folds = np.array_split(idx, n_splits)
    all_ids = set(range(n_samples))
    output = []

    for fold in folds:
        valid_idx = np.array(sorted(fold))
        train_idx = np.array(sorted(list(all_ids - set(fold))))
        output.append((train_idx, valid_idx))

    return output
