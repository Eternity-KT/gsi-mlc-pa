"""GSI-MLC-PA Classifier with Minimal 2-Hyperparameter Multilayer Anchor Architecture.

Architecture (2 core problem hyperparameters: cost, gamma_min):
1. Phase 1 (Data-Driven Multilayer Anchor Discovery):
   Evaluates candidate labels via K-fold out-of-fold Selective-F1 at rejection cost c.
   From Stage-1 viable labels (Selective-F1 >= 0.50, the F1 signal-to-noise breakeven),
   computes mean mu and std sigma, and applies a linear decaying threshold
   tau_t = mu - (t - 1) * sigma across layers t = 1, 2, ... until tau_t < 0.50,
   no label qualifies, or at most one label remains.
   Each promoted layer AL_t augments features with zero-centered OOF probabilities
   X^(t+1) = [X, 2*P_hat(AL_{1:t}) - 1].
2. Phase 2 (Zero-Centered Contextual Inference):
   Predicts remaining Contextual Labels (CL) in parallel on the final augmented context
   X_context = [X, 2*P_hat(AL_{1:T}) - 1], reusing already-computed OOF probabilities
   whenever peeling stops with an empty promotion stage (zero redundant CV fits).
3. Phase 3 (Unified Identity-Regularized Balanced-Root Calibration):
   Calibrates OOF and test probabilities smoothly across all class-imbalance regimes.
4. Phase 4 (Closed-Form Prior-Adjusted Bayes Decision & OOF Coverage Guard):
   Computes parameter-free per-label Bayes thresholds [tau_0, tau_1] in {-1, 0, 1}
   with OOF coverage floor gamma_min.
"""

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .base_learners import create_binary_estimator
from .binary_relevance import _ConstantClassifier
from ..selection.cv_peeling import evaluate_label_5fold_cv
from ..selection.tri_regime_decision import (
    apply_tri_regime_abstention,
    compute_tri_regime_adaptive_thresholds_table,
)
from ..calibration.adaptive_calibrator import MultiLabelAdaptiveCalibrator


def _fit_binary_model_safe(estimator_factory, X: np.ndarray, y: np.ndarray) -> Any:
    """Safely fit a binary estimator, including single-class targets."""
    unique = np.unique(y)
    if len(unique) <= 1:
        const_val = int(unique[0]) if len(unique) == 1 else 0
        return _ConstantClassifier(const_val)
    est = estimator_factory()
    est.fit(X, y)
    return est


class GSIMLCPAv6_3_3Classifier(BaseEstimator, ClassifierMixin):
    """Minimal 2-hyperparameter GSI-MLC-PA with data-driven multilayer AL/CL cascade, unified calibration, and Bayes abstention."""

    ANCHOR_SIGNAL_FLOOR: float = 0.50
    _THRESHOLD_TOL: float = 1e-9

    def __init__(
        self,
        base_learner: str = "logistic",
        cost: float = 0.30,
        gamma_min: float = 0.70,
        cv_folds: int = 5,
        abstain_value: int = -1,
        random_state: int = 42,
    ):
        self.base_learner = base_learner
        self.cost = float(cost)
        self.gamma_min = float(gamma_min)
        self.cv_folds = int(cv_folds)
        self.abstain_value = int(abstain_value)
        self.random_state = int(random_state)
        self.is_fitted_ = False

    def _create_binary_model(self):
        """Create the configured binary estimator."""
        return create_binary_estimator(self.base_learner, random_state=self.random_state)

    @staticmethod
    def _predict_prob_single(estimator: Any, X_eval: np.ndarray) -> np.ndarray:
        """Extract positive-class probabilities from a fitted binary estimator."""
        if hasattr(estimator, "predict_proba"):
            probs = np.asarray(estimator.predict_proba(X_eval), dtype=np.float64)
            if probs.ndim == 2:
                return np.clip(probs[:, 1], 0.0, 1.0).astype(np.float32)
            return np.clip(probs.ravel(), 0.0, 1.0).astype(np.float32)
        if hasattr(estimator, "decision_function"):
            scores = np.asarray(estimator.decision_function(X_eval), dtype=np.float64)
            return np.clip(1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0))), 0.0, 1.0).astype(np.float32)
        preds = np.asarray(estimator.predict(X_eval), dtype=np.float64)
        return np.clip(preds.ravel(), 0.0, 1.0).astype(np.float32)

    # Read-only compatibility aliases for audit/legacy callers
    @property
    def stratified_threshold(self) -> Optional[float]:
        if getattr(self, "anchor_thresholds_", None):
            return self.anchor_thresholds_[0]
        return None

    @property
    def independent_layers_(self) -> List[List[int]]:
        return self.anchor_layers_

    @property
    def independent_labels_(self) -> List[int]:
        return self.anchor_labels_

    @property
    def dependent_labels_(self) -> List[int]:
        return self.contextual_labels_

    def predict_proba(self, X) -> np.ndarray:
        """Predict calibrated probabilities using the multilayer Anchor-to-Contextual cascade."""
        if not self.is_fitted_:
            raise ValueError("GSIMLCPAv6_3_3Classifier is not fitted yet.")

        X = np.asarray(X, dtype=np.float32)
        n_samples = X.shape[0]
        P_final = np.zeros((n_samples, self.n_labels_), dtype=np.float32)

        # STAGE 1: Layered forward pass over Anchor Labels (AL_1 -> AL_2 -> ... -> AL_T)
        X_cur = X
        accumulated_al_probs: List[np.ndarray] = []
        n_layers = len(self.anchor_layers_)

        for layer_idx, (layer_labels, layer_models) in enumerate(
            zip(self.anchor_layers_, self.anchor_layer_models_)
        ):
            for lbl in layer_labels:
                p_l = self._predict_prob_single(layer_models[lbl], X_cur)
                P_final[:, lbl] = p_l
                accumulated_al_probs.append(p_l)

            has_downstream = (layer_idx + 1 < n_layers) or bool(self.contextual_labels_)
            if has_downstream and accumulated_al_probs:
                p_centered = 2.0 * np.column_stack(accumulated_al_probs) - 1.0
                X_cur = np.hstack([X, p_centered.astype(np.float32)])

        # STAGE 2: Predict Contextual Labels (CL) in parallel on [X, 2*P_hat(AL_{1:T}) - 1]
        for lbl in self.contextual_labels_:
            P_final[:, lbl] = self._predict_prob_single(
                self.contextual_models_[lbl], X_cur
            )

        # STAGE 3: Apply unified tail probability calibration
        if self.calibrator_ is not None:
            P_final = self.calibrator_.transform(P_final)

        return np.clip(P_final, 0.0, 1.0).astype(np.float32)

    def _compute_thresholds_for_cost(
        self, Y_train: np.ndarray, oof_probs: np.ndarray, cost: float
    ) -> Dict[int, Dict[str, Any]]:
        return compute_tri_regime_adaptive_thresholds_table(
            Y_train=Y_train,
            OOF_probs=oof_probs,
            cost=float(cost),
            gamma_min=self.gamma_min,
        )

    def fit(self, X, Y):
        """Fit multilayer Anchor/Contextual cascade, unified calibrator, and Bayes thresholds."""
        if not (0.0 < float(self.cost) < 0.5):
            raise ValueError(f"cost must lie in (0, 0.5), got {self.cost}")
        if not (0.0 <= float(self.gamma_min) <= 1.0):
            raise ValueError(f"gamma_min must lie in [0.0, 1.0], got {self.gamma_min}")
        if int(self.cv_folds) < 2:
            raise ValueError(f"cv_folds must be >= 2, got {self.cv_folds}")

        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        Y = np.asarray(Y, dtype=np.int32)

        if X.ndim != 2:
            raise ValueError(f"X must be 2D feature matrix, got shape {X.shape}")
        if Y.ndim != 2:
            raise ValueError(f"Y must be 2D binary matrix, got shape {Y.shape}")
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"Sample count mismatch: X has {X.shape[0]}, Y has {Y.shape[0]}"
            )

        n_samples, n_labels = Y.shape
        self.n_samples_ = n_samples
        self.n_labels_ = n_labels
        self.n_features_in_ = X.shape[1]

        # -------------------------------------------------------------------------
        # PHASE 1: Data-Driven Multilayer Anchor Discovery (tau_t = mu - (t-1)*sigma)
        # -------------------------------------------------------------------------
        self.anchor_layers_: List[List[int]] = []
        self.anchor_labels_: List[int] = []
        self.anchor_layer_models_: List[Dict[int, Any]] = []
        self.anchor_models_: Dict[int, Any] = {}
        self.anchor_thresholds_: List[float] = []
        self.anchor_mu_: Optional[float] = None
        self.anchor_sigma_: Optional[float] = None

        P_OOF_all = np.zeros((n_samples, n_labels), dtype=np.float64)
        remaining: List[int] = list(range(n_labels))
        X_cur = X
        reused_cl_oof: Optional[Dict[int, np.ndarray]] = None

        stage = 1
        while len(remaining) > 1:
            if stage > 1:
                assert self.anchor_mu_ is not None and self.anchor_sigma_ is not None
                tau_t = self.anchor_mu_ - (stage - 1) * self.anchor_sigma_
                if tau_t < self.ANCHOR_SIGNAL_FLOOR - self._THRESHOLD_TOL:
                    break

            stage_scores: Dict[int, float] = {}
            stage_oof: Dict[int, np.ndarray] = {}
            for lbl in remaining:
                score, oof_p, _ = evaluate_label_5fold_cv(
                    X=X_cur,
                    y=Y[:, lbl],
                    estimator_factory=self._create_binary_model,
                    n_folds=self.cv_folds,
                    cost=self.cost,
                    metric="selective_f1",
                    random_state=self.random_state + stage,
                )
                stage_scores[lbl] = score
                stage_oof[lbl] = oof_p

            if stage == 1:
                viable_scores = [
                    s
                    for s in stage_scores.values()
                    if s >= self.ANCHOR_SIGNAL_FLOOR - self._THRESHOLD_TOL
                ]
                if not viable_scores:
                    # Safe fallback: no label beats the 0.50 SNR=1 signal floor
                    reused_cl_oof = stage_oof
                    break
                self.anchor_mu_ = float(np.mean(viable_scores))
                self.anchor_sigma_ = float(np.std(viable_scores))
                tau_t = self.anchor_mu_

            promoted = [
                lbl for lbl in remaining if stage_scores[lbl] >= tau_t - self._THRESHOLD_TOL
            ]
            if not promoted:
                # No remaining label qualifies -> stop and reuse stage_oof for CL
                reused_cl_oof = stage_oof
                break

            layer_models: Dict[int, Any] = {}
            for lbl in promoted:
                model = _fit_binary_model_safe(
                    self._create_binary_model, X_cur, Y[:, lbl]
                )
                layer_models[lbl] = model
                self.anchor_models_[lbl] = model
                P_OOF_all[:, lbl] = stage_oof[lbl]

            self.anchor_layers_.append(promoted)
            self.anchor_layer_models_.append(layer_models)
            self.anchor_labels_.extend(promoted)
            self.anchor_thresholds_.append(float(tau_t))

            remaining = [lbl for lbl in remaining if lbl not in promoted]
            if not remaining:
                break

            oof_al = np.column_stack([P_OOF_all[:, lbl] for lbl in self.anchor_labels_])
            oof_centered = (2.0 * oof_al - 1.0).astype(np.float32)
            X_cur = np.hstack([X, oof_centered])
            stage += 1

        # -------------------------------------------------------------------------
        # PHASE 2: Zero-Centered Contextual Label Inference
        # -------------------------------------------------------------------------
        self.contextual_labels_: List[int] = list(remaining)
        self.contextual_models_: Dict[int, Any] = {}

        if self.contextual_labels_:
            if reused_cl_oof is not None:
                # Reuse OOF probabilities already computed on X_cur without duplicate CV
                for lbl in self.contextual_labels_:
                    P_OOF_all[:, lbl] = reused_cl_oof[lbl]
                    self.contextual_models_[lbl] = _fit_binary_model_safe(
                        self._create_binary_model, X_cur, Y[:, lbl]
                    )
            else:
                for lbl in self.contextual_labels_:
                    _, oof_p, _ = evaluate_label_5fold_cv(
                        X=X_cur,
                        y=Y[:, lbl],
                        estimator_factory=self._create_binary_model,
                        n_folds=self.cv_folds,
                        cost=self.cost,
                        metric="selective_f1",
                        random_state=self.random_state + lbl,
                    )
                    P_OOF_all[:, lbl] = oof_p
                    self.contextual_models_[lbl] = _fit_binary_model_safe(
                        self._create_binary_model, X_cur, Y[:, lbl]
                    )

        # -------------------------------------------------------------------------
        # PHASE 3: Unified Smooth Balanced-Root Probability Calibration
        # -------------------------------------------------------------------------
        self.calibrator_ = MultiLabelAdaptiveCalibrator(random_state=self.random_state)
        self.calibrator_.fit(P_OOF_all, Y)
        P_OOF_all = self.calibrator_.transform(P_OOF_all)

        self.oof_probabilities_all_ = P_OOF_all
        self._y_train_cache_ = Y.copy()

        # -------------------------------------------------------------------------
        # PHASE 4: Closed-Form Prior-Adjusted Bayes Thresholds + OOF Coverage Guard
        # -------------------------------------------------------------------------
        self.adaptive_thresholds_ = self._compute_thresholds_for_cost(
            Y_train=Y,
            oof_probs=P_OOF_all,
            cost=self.cost,
        )

        self.is_fitted_ = True
        return self

    def predict(self, X, cost: Optional[float] = None) -> np.ndarray:
        """Predict multilabel targets with partial abstention in {-1, 0, 1}."""
        P = self.predict_proba(X)
        c = float(cost if cost is not None else self.cost)
        if cost is not None and c >= 0.5:
            return self.predict_full(X)
        if cost is not None and not np.isclose(c, self.cost) and 0.0 < c < 0.5:
            thresholds = self._compute_thresholds_for_cost(
                Y_train=self._y_train_cache_,
                oof_probs=self.oof_probabilities_all_,
                cost=c,
            )
        else:
            thresholds = self.adaptive_thresholds_
        return apply_tri_regime_abstention(
            P, thresholds, abstain_value=self.abstain_value
        )

    def predict_full(self, X, threshold: Optional[float] = None) -> np.ndarray:
        """Predict complete binary multilabel decisions without abstention."""
        P = self.predict_proba(X)
        th = 0.50 if threshold is None else float(threshold)
        return (P >= th).astype(np.int32)
