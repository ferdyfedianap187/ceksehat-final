"""Naive Bayes Bernoulli untuk bukti gejala tiga nilai: ya / tidak / tidak diketahui.

Gejala yang tidak diketahui (NaN) dikeluarkan dari perhitungan (marginalisasi),
sehingga TIDAK diperlakukan sebagai "tidak ada".
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class EvidenceNB(ClassifierMixin, BaseEstimator):
    """Bernoulli Naive Bayes dengan validasi input dan prior kelas seragam."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha

    @staticmethod
    def _validate_features(X, expected_features=None):
        try:
            X = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Fitur harus berupa angka 0, 1, atau NaN.") from exc

        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X harus berupa matriks 2D yang tidak kosong.")
        if expected_features is not None and X.shape[1] != expected_features:
            raise ValueError(
                f"Jumlah fitur tidak sesuai: model mengharapkan {expected_features}, "
                f"menerima {X.shape[1]}."
            )
        valid = np.isnan(X) | (X == 0) | (X == 1)
        if not np.all(valid):
            raise ValueError("Setiap fitur hanya boleh bernilai 0, 1, atau NaN.")
        return X

    def fit(self, X, y):
        if not np.isscalar(self.alpha) or not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha harus berupa angka positif dan finite.")

        X = self._validate_features(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y harus berupa array 1D dengan jumlah baris yang sama seperti X.")
        if len(y) == 0 or np.any(pd_is_missing(y)):
            raise ValueError("y tidak boleh kosong atau memiliki label yang hilang.")

        self.classes_, counts = np.unique(y, return_counts=True)
        if len(self.classes_) < 2:
            raise ValueError("Training membutuhkan minimal dua kelas.")
        theta = []
        for class_label, count in zip(self.classes_, counts):
            class_rows = X[y == class_label]
            # Nilai NaN tidak dihitung sebagai gejala positif maupun negatif.
            known = np.isfinite(class_rows)
            positive = np.nansum(class_rows, axis=0)
            observed = known.sum(axis=0)
            theta.append((positive + self.alpha) / (observed + 2 * self.alpha))

        self.theta_ = np.asarray(theta, dtype=float)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, attributes=["classes_", "theta_", "n_features_in_"])
        X = self._validate_features(X, self.n_features_in_)
        yes = (X == 1).astype(float)
        no = (X == 0).astype(float)
        # Prior seragam: jumlah pola pada dataset tidak dianggap prevalensi penyakit.
        log = yes @ np.log(self.theta_).T + no @ np.log(1 - self.theta_).T
        log -= log.max(axis=1, keepdims=True)
        prob = np.exp(log)
        return prob / prob.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def pd_is_missing(values):
    """Deteksi label hilang tanpa mewajibkan dependency pandas di modul model."""
    try:
        return np.asarray([value is None or (isinstance(value, float) and np.isnan(value))
                           for value in values], dtype=bool)
    except TypeError:
        return np.zeros(len(values), dtype=bool)
