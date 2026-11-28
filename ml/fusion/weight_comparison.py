from ml.fusion.drawing_task_fusion import fuse_task_probability


def compare_task_weights(p_kinematic, p_static):
    """Compare all 11 percentage weight combinations."""

    results = []

    for kinematic_percent in range(0, 101, 10):
        static_percent = 100 - kinematic_percent

        probability = fuse_task_probability(
            p_kinematic,
            p_static,
            kinematic_percent / 100
        )

        results.append({
            "kinematic_weight": f"{kinematic_percent}%",
            "static_weight": f"{static_percent}%",
            "fused_probability": round(probability, 6)
        })

    return results
