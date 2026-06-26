import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

class Calibrator:
    def __init__(self, method="platt"):
        self.method = method
        self._calibrators_hw = {}
        self._calibrators_draw = {}
        self._calibrators_aw = {}
        self._fitted = False

    def fit(self, y_true, y_pred_probs):
        n_classes = y_pred_probs.shape[1] if len(y_pred_probs.shape) > 1 else 3
        from sklearn.linear_model import LogisticRegression
        self._calibrators = []
        for i in range(n_classes):
            if self.method == "platt":
                cal = LogisticRegression(C=1.0, class_weight="balanced")
                cal.fit(y_pred_probs[:, i].reshape(-1, 1),
                        (y_true == i).astype(int))
            elif self.method == "isotonic":
                cal = IsotonicRegression(out_of_bounds="clip")
                cal.fit(y_pred_probs[:, i],
                        (y_true == i).astype(float))
            else:
                cal = None
            self._calibrators.append(cal)
        self._fitted = True
        return self

    def calibrate(self, probs):
        if not self._fitted:
            return probs
        cal_probs = np.zeros_like(probs)
        for i, cal in enumerate(self._calibrators):
            if cal is not None:
                cal_probs[:, i] = cal.predict(probs[:, i].reshape(-1, 1)).flatten()
        row_sums = cal_probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cal_probs = cal_probs / row_sums
        return cal_probs

    @staticmethod
    def reliability_diagram(y_true, y_pred, n_bins=10):
        bins = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        fraction_positives = np.zeros(n_bins)
        for i in range(n_bins):
            mask = (y_pred >= bins[i]) & (y_pred < bins[i + 1])
            if mask.sum() > 0:
                fraction_positives[i] = y_true[mask].mean()
            else:
                fraction_positives[i] = np.nan
        return bin_centers, fraction_positives

    @staticmethod
    def brier_score(y_true, y_pred):
        return brier_score_loss(y_true, y_pred)

    @staticmethod
    def calibration_error(y_true, y_pred, n_bins=10):
        bc, fp = Calibrator.reliability_diagram(y_true, y_pred, n_bins)
        valid = ~np.isnan(fp)
        if valid.sum() == 0:
            return 0.0
        return np.mean(np.abs(bc[valid] - fp[valid]))
