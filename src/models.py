"""Model factory for the fixed Random Forest classifier."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier


def build_random_forest(*, n_estimators: int = 100, random_state: int = 42) -> RandomForestClassifier:
    """Build the only classifier used in this study."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
