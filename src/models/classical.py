import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from config.config import FBCSP_BANDS, SAMPLING_RATE
from src.preprocessing import bandpass_epochs, euclidean_align


def build_csp_lda_pipeline(n_components: int = 4) -> Pipeline:
    """
    Builds a CSP + LDA classification pipeline.
    CSP maximizes variance for one class while minimizing it for another.
    """
    csp = CSP(n_components=n_components, log=True, norm_trace=False)
    lda = LinearDiscriminantAnalysis()
    return Pipeline([('CSP', csp), ('LDA', lda)])


def build_csp_svm_pipeline(n_components: int = 4) -> Pipeline:
    """
    Builds a CSP + SVM classification pipeline.
    """
    csp = CSP(n_components=n_components, log=True, norm_trace=False)
    svm = SVC(kernel='rbf', C=1.0, probability=True)
    return Pipeline([('CSP', csp), ('SVM', svm)])


class FilterBankCSPEnsemble:
    """
    Filter Bank Common Spatial Pattern (FBCSP) with Euclidean Covariance Alignment,
    Mutual Information Feature Selection, and Shrinkage-LDA Classification.

    Accepts either raw broadband multi-subject/single-subject trials or pre-aligned
    sub-band lists. Extracts spatio-spectral log-variance features across Mu & Beta
    sub-bands (8-32 Hz) and supports neurophysiological sub-band importance extraction.
    """
    def __init__(
        self,
        bands: list[tuple[float, float]] = FBCSP_BANDS,
        n_components: int = 4,
        k_best: int = 12,
        sfreq: float = SAMPLING_RATE,
        roi_indices: list[int] | None = None
    ):
        self.bands = bands
        self.n_components = n_components
        self.k_best = k_best
        self.sfreq = sfreq
        self.roi_indices = roi_indices
        self.csp_bank: list[CSP] = []
        self.scaler = StandardScaler()
        self.selector = SelectKBest(mutual_info_classif, k=k_best)
        self.classifier = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')

    def _prepare_subbands(self, X: np.ndarray, apply_ea: bool = True) -> list[np.ndarray]:
        X_in = X[:, self.roi_indices, :] if self.roi_indices is not None else X
        band_list = []
        for lf, hf in self.bands:
            Xb = bandpass_epochs(X_in, lf, hf, sfreq=self.sfreq)
            if apply_ea:
                Xb = euclidean_align(Xb)
            band_list.append(Xb)
        return band_list

    def fit_from_subbands(self, band_arrays: list[np.ndarray], y: np.ndarray):
        """
        Fits FBCSP + Mutual Information selector + Shrinkage-LDA directly on
        pre-aligned sub-band arrays of length len(self.bands).
        """
        self.csp_bank = []
        feat_list = []
        for Xb in band_arrays:
            csp = CSP(n_components=self.n_components, reg='ledoit_wolf', log=True, norm_trace=False)
            feat_list.append(csp.fit_transform(Xb, y))
            self.csp_bank.append(csp)

        F = np.concatenate(feat_list, axis=1)
        F_scaled = self.scaler.fit_transform(F)
        k_eff = min(self.k_best, F_scaled.shape[1])
        self.selector = SelectKBest(mutual_info_classif, k=k_eff)
        F_sel = self.selector.fit_transform(F_scaled, y)
        self.classifier.fit(F_sel, y)
        return self

    def transform_from_subbands(self, band_arrays: list[np.ndarray]) -> np.ndarray:
        feat_list = [csp.transform(Xb) for csp, Xb in zip(self.csp_bank, band_arrays)]
        F = np.concatenate(feat_list, axis=1)
        F_scaled = self.scaler.transform(F)
        return self.selector.transform(F_scaled)

    def predict_from_subbands(self, band_arrays: list[np.ndarray]) -> np.ndarray:
        return self.classifier.predict(self.transform_from_subbands(band_arrays))

    def predict_proba_from_subbands(self, band_arrays: list[np.ndarray]) -> np.ndarray:
        return self.classifier.predict_proba(self.transform_from_subbands(band_arrays))

    def fit(self, X: np.ndarray, y: np.ndarray, apply_ea: bool = True):
        band_arrays = self._prepare_subbands(X, apply_ea=apply_ea)
        return self.fit_from_subbands(band_arrays, y)

    def predict(self, X: np.ndarray, apply_ea: bool = True) -> np.ndarray:
        band_arrays = self._prepare_subbands(X, apply_ea=apply_ea)
        return self.predict_from_subbands(band_arrays)

    def predict_proba(self, X: np.ndarray, apply_ea: bool = True) -> np.ndarray:
        band_arrays = self._prepare_subbands(X, apply_ea=apply_ea)
        return self.predict_proba_from_subbands(band_arrays)

    def get_band_importance(self) -> dict[str, float]:
        """
        Returns normalized Mutual Information feature importance per EEG frequency sub-band
        for neurophysiological explainability.
        """
        if not hasattr(self.selector, "scores_") or self.selector.scores_ is None:
            return {}
        scores = np.nan_to_num(self.selector.scores_, nan=0.0)
        band_scores = {}
        total = float(np.sum(scores)) + 1e-12
        for b_idx, (lf, hf) in enumerate(self.bands):
            start = b_idx * self.n_components
            end = start + self.n_components
            band_scores[f"{int(lf)}-{int(hf)} Hz"] = round(float(np.sum(scores[start:end]) / total) * 100.0, 2)
        return band_scores


if __name__ == "__main__":
    from src.data_loader import load_subject_raw
    from src.preprocessing import preprocess_raw, extract_epochs
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    # Load and preprocess sample data
    raw = load_subject_raw(subject_id=1)
    raw_clean = preprocess_raw(raw)
    _, X, y = extract_epochs(raw_clean)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # Test CSP + LDA
    lda_pipeline = build_csp_lda_pipeline()
    lda_pipeline.fit(X_train, y_train)
    lda_preds = lda_pipeline.predict(X_test)
    print(f"CSP + LDA Baseline Accuracy (Subject 1 Holdout): {accuracy_score(y_test, lda_preds) * 100:.2f}%")

    # Test CSP + SVM
    svm_pipeline = build_csp_svm_pipeline()
    svm_pipeline.fit(X_train, y_train)
    svm_preds = svm_pipeline.predict(X_test)
    print(f"CSP + SVM Baseline Accuracy (Subject 1 Holdout): {accuracy_score(y_test, svm_preds) * 100:.2f}%")