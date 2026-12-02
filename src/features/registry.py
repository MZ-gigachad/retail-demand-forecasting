"""Central feature registry and validation helpers."""

from dataclasses import dataclass


VALID_AVAILABILITY = {"K", "P", "H", "S"}

VALID_GROUPS = {
    "time",
    "holiday",
    "lag",
    "rolling",
    "business",
    "inventory",
    "static",
    "external",
}

VALID_MODELS = {"prophet", "lstm", "catboost"}


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata describing one engineered feature."""

    name: str
    group: str
    availability: str
    horizon_shifted: bool
    warmup_days: int
    models: tuple
    description: str


REGISTRY: dict[str, FeatureSpec] = {}


def register(**kwargs) -> FeatureSpec:
    """Register a feature after validating its metadata."""

    spec = FeatureSpec(**kwargs)

    if not spec.name or not spec.name.strip():
        raise ValueError("Feature name cannot be empty")

    if spec.group not in VALID_GROUPS:
        raise ValueError(f"Invalid feature group: {spec.group}")

    if spec.availability not in VALID_AVAILABILITY:
        raise ValueError(
            f"Invalid availability: {spec.availability}"
        )

    if spec.availability == "H" and not spec.horizon_shifted:
        raise ValueError(
            f"History-only feature must be shifted: {spec.name}"
        )

    if spec.availability != "H" and spec.horizon_shifted:
        raise ValueError(
            f"Unexpected horizon shift: {spec.name}"
        )

    if spec.warmup_days < 0:
        raise ValueError("Warm-up days cannot be negative")

    if not isinstance(spec.models, tuple):
        raise ValueError("Models must be a tuple")

    if not spec.models or not set(spec.models).issubset(VALID_MODELS):
        raise ValueError(f"Invalid models: {spec.models}")

    if not spec.description.strip():
        raise ValueError("Feature description cannot be empty")

    existing = REGISTRY.get(spec.name)

    if existing is not None and existing != spec:
        raise ValueError(
            f"Conflicting registration: {spec.name}"
        )

    REGISTRY[spec.name] = spec
    return spec


def clear_registry() -> None:
    """Reset the registry before building a new feature frame."""
    REGISTRY.clear()


def get_feature_names() -> list[str]:
    """Return registered feature names."""
    return list(REGISTRY)


def get_model_features(model: str) -> list[str]:
    """Return registered features supported by a model."""

    if model not in VALID_MODELS:
        raise ValueError(f"Unknown model: {model}")

    return [
        name
        for name, spec in REGISTRY.items()
        if model in spec.models
    ]


def get_features_by_availability(
    availability: str,
) -> list[str]:
    """Return features belonging to an availability class."""

    if availability not in VALID_AVAILABILITY:
        raise ValueError(
            f"Invalid availability: {availability}"
        )

    return [
        name
        for name, spec in REGISTRY.items()
        if spec.availability == availability
    ]
