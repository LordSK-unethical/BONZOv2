"""BONZO structural-leg prediction system.

The objective is a four-class structural-state prediction:

``HL_TO_HH``, ``HH_TO_HL``, ``LH_TO_LL``, ``LL_TO_LH``.

This package is independent of the binary ``BUY``/``SELL`` training system.  It
reuses the project's raw 2L/2R pivot detector and alternating-sequence logic,
but it does not reuse the legacy retroactively published per-candle ``struct_*``
series.
"""

from .config import (
    EXPECTED_DESTINATION,
    LABEL_BY_ORIGIN,
    LEG_COMPLETED,
    LEG_INVALIDATED,
    LEG_UNRESOLVED,
    ORIGIN_BY_LABEL,
    STRUCTURAL_CLASSES,
    StructuralConfig,
    StructuralLabelConfig,
    StructuralModelConfig,
    class_mapping,
)
from .features import (
    CAUSAL_FEATURE_COLUMNS,
    StructuralFeatureDefinition,
    build_structural_features,
    causal_feature_schema,
    market_feature_schema,
)
from .labels import (
    CausalStateResult,
    StructuralLabelResult,
    build_causal_state,
    build_structural_labels,
    reconstruct_structural_legs,
)
from .model import (
    StructuralLegModel,
    build_structural_random_forest,
    fit_structural_model,
    predict_proba_aligned,
    rule_baseline,
)
from .splits import assign_structural_splits, split_integrity_report

__all__ = [
    "STRUCTURAL_CLASSES",
    "EXPECTED_DESTINATION",
    "LABEL_BY_ORIGIN",
    "ORIGIN_BY_LABEL",
    "LEG_COMPLETED",
    "LEG_INVALIDATED",
    "LEG_UNRESOLVED",
    "StructuralConfig",
    "StructuralLabelConfig",
    "StructuralModelConfig",
    "class_mapping",
    "StructuralLabelResult",
    "CausalStateResult",
    "build_structural_labels",
    "build_causal_state",
    "reconstruct_structural_legs",
    "StructuralFeatureDefinition",
    "CAUSAL_FEATURE_COLUMNS",
    "build_structural_features",
    "market_feature_schema",
    "causal_feature_schema",
    "StructuralLegModel",
    "build_structural_random_forest",
    "fit_structural_model",
    "predict_proba_aligned",
    "rule_baseline",
    "assign_structural_splits",
    "split_integrity_report",
]
