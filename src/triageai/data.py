"""Loading the shared split files (Phase 1 output) with safety checks."""
import json
from pathlib import Path

import pandas as pd

REQUIRED_COLS = {"subject", "body", "queue", "group_id"}


def load_splits(data_dir):
    """Load train.csv / val.csv (the Test set is deliberately NOT loaded here).

    Stops with a clear message if columns are missing or if any duplicate group
    appears in both train and val (leakage).
    Returns (train_df, val_df, [train_path, val_path]).
    """
    data_dir = Path(data_dir)
    train_path, val_path = data_dir / "train.csv", data_dir / "val.csv"
    tr, va = pd.read_csv(train_path), pd.read_csv(val_path)
    for name, d in (("train.csv", tr), ("val.csv", va)):
        missing = REQUIRED_COLS - set(d.columns)
        if missing:
            raise SystemExit(f"{name} is missing columns {sorted(missing)}. "
                             "Use the group-aware split files from Phase 1.")
    shared = set(tr["group_id"]) & set(va["group_id"])
    if shared:
        raise SystemExit(f"{len(shared)} duplicate groups appear in BOTH train and val (leakage). "
                         "Regenerate the split before running experiments.")
    return tr, va, [train_path, val_path]


def get_labels(data_dir, y):
    """Fixed class order: label_classes.json if present, else sorted unique labels."""
    f = Path(data_dir) / "label_classes.json"
    return json.loads(f.read_text()) if f.exists() else sorted(y.unique())


def compute_strict_groups(texts, threshold=0.50, chunk=500):
    """Cluster tickets whose TF-IDF cosine similarity is >= threshold (connected components).

    Used ONLY inside the training set to build the folds for calibration, so that tickets that share a scenario
    never sit on both sides of a calibration fold. Pure text, no labels. Returns an int array of group ids.
    """
    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [str(t) for t in texts]
    X = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.5,
                        sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    n, XT = X.shape[0], X.T.tocsr()
    rows, cols = [], []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        S = (X[start:end] @ XT).toarray()
        upper = np.arange(n)[None, :] > np.arange(start, end)[:, None]
        r, c = np.nonzero((S >= threshold) & upper)
        rows.append(r + start); cols.append(c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    return connected_components(graph, directed=False)[1]
