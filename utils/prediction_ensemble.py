"""Ensemble combiner for rule-based and DL drowsiness predictors.

Falls back gracefully to rule-based when DL model is unavailable.
Merges probabilities with configurable weighting and picks the higher
risk level between the two systems for safety.
"""

import logging
from typing import Dict, Optional

from utils.dl_predictor import DLDrowsinessPredictor, DLPredictionResult
from utils.drowsiness_predictor import DrowsinessPredictor, PredictionResult

logger = logging.getLogger(__name__)

# Risk level ordering for comparison
_RISK_ORDER = {"safe": 0, "watch": 1, "warning": 2, "imminent": 3}

# Recommendations indexed by risk level for the merged output
_MERGED_RECOMMENDATIONS = {
    "safe": "All clear, stay hydrated.",
    "watch": "Early fatigue signs detected. Consider a break in 15-20 minutes.",
    "warning": "Fatigue increasing. Take a break within 10 minutes.",
    "imminent": "High drowsiness risk! Pull over at the next safe opportunity.",
}


class PredictionEnsemble:
    """Combines rule-based and deep learning drowsiness predictions.

    The ensemble uses a weighted average of probabilities when the DL model
    is available and confident. Otherwise, it transparently falls back to
    the rule-based predictor.

    For safety, the output risk level is always the *higher* of the two
    individual risk levels (conservative merge).
    """

    def __init__(
        self,
        rule_predictor: DrowsinessPredictor,
        dl_predictor: DLDrowsinessPredictor,
        dl_weight: float = 0.7,
        min_confidence: float = 0.4,
    ):
        """
        Args:
            rule_predictor: The existing rule-based DrowsinessPredictor instance.
            dl_predictor: The DL-based DLDrowsinessPredictor instance.
            dl_weight: Weight given to DL prediction in the ensemble (0-1).
                       Rule-based gets (1 - dl_weight).
            min_confidence: Minimum DL confidence required to include DL in ensemble.
                           Below this threshold, only rule-based is used.
        """
        if not 0.0 <= dl_weight <= 1.0:
            raise ValueError(f"dl_weight must be in [0, 1], got {dl_weight}")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError(f"min_confidence must be in [0, 1], got {min_confidence}")

        self._rule_predictor = rule_predictor
        self._dl_predictor = dl_predictor
        self._dl_weight = dl_weight
        self._rule_weight = 1.0 - dl_weight
        self._min_confidence = min_confidence

    def predict(
        self,
        rule_result: PredictionResult,
        dl_result: Optional[DLPredictionResult],
    ) -> Dict:
        """Combine rule-based and DL predictions into a single output.

        Args:
            rule_result: Output from the rule-based DrowsinessPredictor.
            dl_result: Output from DLDrowsinessPredictor, or None if unavailable.

        Returns:
            Dict with keys:
                - probability (float): merged drowsiness probability
                - risk_level (str): conservative (higher) risk level
                - recommendation (str): corresponding recommendation
                - source (str): which system(s) contributed
                - dl_confidence (float | None): DL model confidence, if used
                - time_to_drowsiness_s (float | None): estimated time to drowsiness
                - contributing_features (list): top features from DL, if available
        """
        # Handle None rule_result (e.g. during warmup)
        if rule_result is None:
            if dl_result is not None and self._dl_predictor.is_available:
                return {
                    "probability": dl_result.probability,
                    "risk_level": dl_result.risk_level,
                    "recommendation": dl_result.recommendation,
                    "source": "dl_only",
                    "dl_confidence": dl_result.confidence,
                    "time_to_drowsiness_s": dl_result.time_to_drowsiness_s,
                    "contributing_features": dl_result.contributing_features,
                }
            return {
                "probability": 0.0,
                "risk_level": "safe",
                "recommendation": "",
                "source": "none",
                "dl_confidence": 0.0,
                "time_to_drowsiness_s": None,
                "contributing_features": [],
            }

        rule_prob = rule_result.drowsiness_probability
        rule_risk = rule_result.risk_level

        # Case 1: DL not available or no result
        if not self._dl_predictor.is_available or dl_result is None:
            return self._rule_only_result(rule_result, source="rule_based")

        # Case 2: DL confidence too low
        if dl_result.confidence < self._min_confidence:
            return self._rule_only_result(
                rule_result, source="rule_based_low_confidence"
            )

        # Case 3: Full ensemble merge
        dl_prob = dl_result.probability
        dl_risk = dl_result.risk_level

        merged_prob = self._dl_weight * dl_prob + self._rule_weight * rule_prob
        merged_prob = max(0.0, min(1.0, merged_prob))

        # Pick the higher (more conservative) risk level
        merged_risk = self._higher_risk(rule_risk, dl_risk)
        recommendation = _MERGED_RECOMMENDATIONS.get(
            merged_risk, rule_result.recommendation
        )

        return {
            "probability": round(merged_prob, 4),
            "risk_level": merged_risk,
            "recommendation": recommendation,
            "source": "ensemble",
            "dl_confidence": round(dl_result.confidence, 3),
            "time_to_drowsiness_s": dl_result.time_to_drowsiness_s,
            "contributing_features": dl_result.contributing_features,
        }

    @staticmethod
    def _rule_only_result(rule_result: PredictionResult, source: str) -> Dict:
        """Build output dict from rule-based result alone."""
        return {
            "probability": round(rule_result.drowsiness_probability, 4),
            "risk_level": rule_result.risk_level,
            "recommendation": rule_result.recommendation,
            "source": source,
            "dl_confidence": 0.0,
            "time_to_drowsiness_s": rule_result.time_to_drowsiness_s,
            "contributing_features": rule_result.contributing_factors,
        }

    @staticmethod
    def _higher_risk(a: str, b: str) -> str:
        """Return the higher (more severe) risk level."""
        order_a = _RISK_ORDER.get(a, 0)
        order_b = _RISK_ORDER.get(b, 0)
        if order_a >= order_b:
            return a
        return b
