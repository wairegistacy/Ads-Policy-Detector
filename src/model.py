from dataclasses import dataclass
from typing import List

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


@dataclass
class TextClassifierBundle:
    vectorizer: TfidfVectorizer
    clf: LogisticRegression
    labels: List[str]

    def predict(self, texts: List[str]) -> List[str]:
        X = self.vectorizer.transform(texts)
        return self.clf.predict(X).tolist()

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return self.clf.predict_proba(X)


def train_tfidf_logreg(texts: List[str], y: List[str]) -> TextClassifierBundle:
    """
    Train a TF-IDF + Logistic Regression classifier.
    """
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.95,
        stop_words="english",
    )

    X = vectorizer.fit_transform(texts)

    clf = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced",
    )
    clf.fit(X, y)

    labels = list(clf.classes_)

    return TextClassifierBundle(
        vectorizer=vectorizer,
        clf=clf,
        labels=labels,
    )


def save_bundle(bundle: TextClassifierBundle, path: str) -> None:
    joblib.dump(bundle, path)


def load_bundle(path: str) -> TextClassifierBundle:
    return joblib.load(path)
