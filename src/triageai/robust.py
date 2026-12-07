"""RobustTicketModel (v2): short-input robust classifier with a learned, similarity-aware confidence.

Why this exists (see docs/phase4_protocol_addendum_v4.md):
  * v1 was trained on long, formal e-mails only, so short tickets typed by a person (a subject, one sentence) were
    classified badly and always sent to REVIEW.
  * v1 used the softmax maximum as "confidence". That score separates right from wrong answers poorly (AUC 0.83 on
    validation), so almost everything was REVIEW.

What v2 does:
  1. Training-set augmentation: every training ticket is also used as subject-only, first-sentence, and random
     1-2 sentence variants (greeting / sign-off boilerplate removed). Same label, no new data is invented.
  2. One LinearSVC on word 1-3-gram TF-IDF (class_weight balanced).
  3. Confidence = P(prediction is correct), a small gradient-boosting model (depth 3) fitted on OUT-OF-FOLD predictions of the TRAIN split
     (group-aware folds, so a re-worded ticket is never in both parts). Its inputs: top score, margin, softmax
     maximum, cosine similarity to the closest training tickets, kNN agreement with the prediction, text length.
  4. predict_proba returns a valid probability vector whose largest entry is that calibrated confidence (so the existing
     ConfidenceRouter, app and tests work unchanged); the other classes share the rest in SVC-score order.
Validation and test are never used to fit anything here.
"""
import random
import re

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from .preprocessing import clean_text
from .validation import safe_str

_GREETING = re.compile(r"^(dear|hello|hi|good (morning|afternoon|evening))[^,\n.]{0,60}[,\n]+\s*", re.I)
_SIGNOFF = re.compile(r"(thank you[^.]{0,80}|best regards|kind regards|sincerely|regards)[\s\S]{0,120}$", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.?!])\s+")


def strip_boilerplate(body) -> str:
    """Remove the greeting and sign-off ("Dear Customer Support Team," ... "Best regards") from a ticket body."""
    b = safe_str(body).replace("\\n", "\n").strip()
    return _SIGNOFF.sub("", _GREETING.sub("", b)).strip()


def split_sentences(body):
    return [s for s in _SENT_SPLIT.split(strip_boilerplate(body)) if s]


def view_text(subject, body) -> str:
    """The single text representation used in training AND prediction."""
    return clean_text(f"{safe_str(subject).strip()} {' '.join(split_sentences(body))}")


def augmented_texts(subjects, bodies, labels, n_rand=2, seed=42):
    """Full ticket + subject only + first sentence (with/without subject) + n_rand random 1-2 sentence variants."""
    rng = random.Random(seed)
    X, y = [], []
    for s, b, q in zip(subjects, bodies, labels):
        s, ss = safe_str(s).strip(), split_sentences(b)
        X.append(view_text(s, b)); y.append(q)
        if s:
            X.append(clean_text(s)); y.append(q)
        if ss:
            X.append(clean_text(f"{s} {ss[0]}")); y.append(q)
            X.append(clean_text(ss[0])); y.append(q)
            for _ in range(n_rand):
                pick = rng.sample(ss, rng.randint(1, min(2, len(ss))))
                X.append(clean_text((f"{s} " if rng.random() < 0.5 else "") + " ".join(pick))); y.append(q)
    return X, y


def _spread(conf, weights):
    """Give the largest class `conf`; spread 1-conf over the others proportionally to `weights`, none above conf."""
    n = len(weights)
    conf = float(min(max(conf, 1.0 / (n - 1) + 1e-3), 0.999))
    caps = conf * (0.998 + 0.001 * weights / max(weights.max(), 1e-12))
    out, free, remaining = np.zeros(n), np.ones(n, bool), 1.0 - conf
    for _ in range(n):
        w = weights * free
        alloc = remaining * w / max(w.sum(), 1e-12)
        over = free & (alloc > caps)
        if not over.any():
            out[free] = alloc[free]
            break
        out[over] = caps[over]
        remaining -= caps[over].sum()
        free &= ~over
    return conf, out


class RobustTicketModel(BaseEstimator, ClassifierMixin):
    def __init__(self, C=1.0, temperature=0.2, n_rand=2, k=10, n_splits=5, seed=42):
        self.C, self.temperature, self.n_rand, self.k, self.n_splits, self.seed = C, temperature, n_rand, k, n_splits, seed

    # ---------------------------------------------------------------- training
    def _fit_base(self, subjects, bodies, y):
        X, ya = augmented_texts(subjects, bodies, y, self.n_rand, self.seed)
        vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 3), min_df=2, max_df=0.95)
        svc = LinearSVC(C=self.C, class_weight="balanced", random_state=self.seed).fit(vec.fit_transform(X), ya)
        sim = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
        full = [view_text(s, b) for s, b in zip(subjects, bodies)]
        index = {c: i for i, c in enumerate(svc.classes_)}
        return dict(vec=vec, svc=svc, sim=sim, A=sim.fit_transform(full), yi=np.array([index[v] for v in y]))

    def _features(self, base, subjects, bodies):
        texts = [view_text(s, b) for s, b in zip(subjects, bodies)]
        D = base["svc"].decision_function(base["vec"].transform(texts))
        pred = D.argmax(1)
        srt = np.sort(D, 1)
        S = (base["sim"].transform(texts) @ base["A"].T).toarray()
        k = min(self.k, S.shape[1])
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        sims, labs = np.take_along_axis(S, idx, 1), base["yi"][idx]
        w = np.zeros((len(S), D.shape[1]))
        for j in range(k):
            np.add.at(w, (np.arange(len(S)), labs[:, j]), sims[:, j] ** 2)
        rows = np.arange(len(S))
        share = w[rows, pred] / (w.sum(1) + 1e-9)
        agree = (labs[rows, sims.argmax(1)] == pred).astype(float)
        length = np.log1p([len(safe_str(s)) + len(safe_str(b)) for s, b in zip(subjects, bodies)])
        F = np.c_[srt[:, -1], srt[:, -1] - srt[:, -2], softmax(D / self.temperature, 1).max(1), sims.max(1), share, agree, length]
        return D, F

    def fit(self, X, y, groups):
        """X: DataFrame with subject/body (TRAIN only). groups: re-wording groups, so folds never split a group."""
        subjects, bodies, y = X["subject"].fillna("").tolist(), X["body"].fillna("").tolist(), np.asarray(y)
        oof_F, oof_ok = np.zeros((len(y), 7)), np.zeros(len(y), bool)
        cv = StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=self.seed)
        for a, b in cv.split(np.zeros(len(y)), y, groups):
            base = self._fit_base([subjects[i] for i in a], [bodies[i] for i in a], y[a])
            D, oof_F[b] = self._features(base, [subjects[i] for i in b], [bodies[i] for i in b])
            oof_ok[b] = base["svc"].classes_[D.argmax(1)] == y[b]
        # if the out-of-fold answers are all right (or all wrong) there is nothing to learn: fall back to the softmax maximum
        self.meta_ = (HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=self.seed).fit(oof_F, oof_ok)
                      if 0 < oof_ok.sum() < len(oof_ok) else None)
        self.oof_accuracy_ = float(oof_ok.mean())
        self.base_ = self._fit_base(subjects, bodies, y)
        self.classes_ = self.base_["svc"].classes_
        return self

    # --------------------------------------------------------------- prediction
    def _confidence(self, F):
        return F[:, 2] if self.meta_ is None else self.meta_.predict_proba(F)[:, 1]

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            subjects = X["subject"].fillna("").tolist() if "subject" in X else [""] * len(X)
            bodies = X["body"].fillna("").tolist() if "body" in X else [""] * len(X)
        else:
            subjects, bodies = [""] * len(X), list(X)
        D, F = self._features(self.base_, subjects, bodies)
        conf = self._confidence(F)
        out = np.zeros_like(D)
        for i in range(len(D)):
            top = int(D[i].argmax())
            w = softmax(D[i] / self.temperature)
            w[top] = 0.0
            c, rest = _spread(conf[i], w / w.sum())
            rest[top] = c
            out[i] = rest
        return out

    def predict_scores(self, X):
        """(ranking, confidence): `ranking` = softmax(SVC scores / T), used to ORDER the departments shown to a reviewer;
        `confidence` = calibrated P(top prediction is correct), used for AUTO / REVIEW. Kept separate on purpose: when the
        confidence is tiny the ranking must still say which departments are the most plausible."""
        if isinstance(X, pd.DataFrame):
            subjects = X["subject"].fillna("").tolist() if "subject" in X else [""] * len(X)
            bodies = X["body"].fillna("").tolist() if "body" in X else [""] * len(X)
        else:
            subjects, bodies = [""] * len(X), list(X)
        D, F = self._features(self.base_, subjects, bodies)
        return softmax(D / self.temperature, axis=1), np.clip(self._confidence(F), 0.001, 0.999)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
