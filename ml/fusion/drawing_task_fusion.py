
import math


# Engineering diagnostic threshold only.
# This does not determine the final screening category.
DISAGREEMENT_THRESHOLD = 0.50


def _validate_probability(name, value):
    value = float(value)

    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

    return value


def fuse_task_probability(p_kinematic, p_static, kinematic_weight):
    p_kinematic = _validate_probability(
        "Kinematic probability", p_kinematic
    )
    p_static = _validate_probability(
        "Static probability", p_static
    )

    kinematic_weight = float(kinematic_weight)

    if (
        not math.isfinite(kinematic_weight)
        or not 0 <= kinematic_weight <= 1
    ):
        raise ValueError("Kinematic weight must be between 0 and 1.")

    static_weight = 1.0 - kinematic_weight

    return (
        kinematic_weight * p_kinematic
        + static_weight * p_static
    )


def get_model_confidence(probability):
    probability = _validate_probability(
        "Probability", probability
    )

    return abs(probability - 0.5) * 2.0


def select_dynamic_weights(p_kinematic, p_static):
    """
    Confidence-weighted fusion.

    Both model predictions contribute to the fused estimate.
    Large disagreement is retained as a diagnostic warning;
    it does not suppress the normal fused result.
    """

    p_kinematic = _validate_probability(
        "Kinematic probability", p_kinematic
    )
    p_static = _validate_probability(
        "Static probability", p_static
    )

    confidence_kinematic = get_model_confidence(p_kinematic)
    confidence_static = get_model_confidence(p_static)

    disagreement = abs(p_kinematic - p_static)

    total_confidence = (
        confidence_kinematic + confidence_static
    )

    if total_confidence < 1e-8:
        kinematic_weight = 0.5
    else:
        raw_weight = (
            confidence_kinematic / total_confidence
        )

        raw_weight = max(0.10, min(0.90, raw_weight))

        selected_step = round(raw_weight * 10)
        selected_step = max(1, min(9, selected_step))

        kinematic_weight = selected_step / 10.0

    static_weight = 1.0 - kinematic_weight

    fused_probability = fuse_task_probability(
        p_kinematic,
        p_static,
        kinematic_weight
    )

    high_disagreement = (
        disagreement >= DISAGREEMENT_THRESHOLD
    )

    return {
        "kinematic_confidence": round(
            confidence_kinematic, 6
        ),
        "static_confidence": round(
            confidence_static, 6
        ),
        "kinematic_weight": round(
            kinematic_weight, 2
        ),
        "static_weight": round(
            static_weight, 2
        ),
        "fused_probability": round(
            fused_probability, 6
        ),
        "model_disagreement": round(
            disagreement, 6
        ),

        # Diagnostic only: do not use this to replace
        # the normal fused result with an Inconclusive label.
        "inconclusive": False,
        "high_disagreement": high_disagreement,
        "status": "available",

        "weight_selection_method": (
            "Confidence-weighted fusion"
        )
    }


def compare_task_weights(p_kinematic, p_static):
    p_kinematic = _validate_probability(
        "Kinematic probability", p_kinematic
    )
    p_static = _validate_probability(
        "Static probability", p_static
    )

    results = []

    for step in range(11):
        weight = step / 10.0

        probability = fuse_task_probability(
            p_kinematic,
            p_static,
            weight
        )

        results.append({
            "kinematic_weight": round(weight, 1),
            "static_weight": round(1 - weight, 1),
            "fused_probability": round(probability, 6)
        })

    return results
