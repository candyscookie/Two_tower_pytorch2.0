"""
Evaluation utilities for incremental stage comparison.
Calculates metrics and lift between Baseline, Two-Tower, and Ranker stages.
"""

import mlflow

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _calculate_pct_lift(current: float, previous: float) -> float:
    """Calculates percentage lift safely."""
    if previous <= 0:
        return 0.0
    return (current - previous) / previous * 100.0


def calculate_lifts(
    map_baseline: float,
    map_two_tower: float,
    map_final: float,
) -> dict:
    """
    Calculates percentage lift between stages.
    """
    lifts = {
        "lift_tt_vs_baseline_pct": _calculate_pct_lift(map_two_tower, map_baseline),
        "lift_ranker_vs_tt_pct": _calculate_pct_lift(map_final, map_two_tower),
        "lift_ranker_vs_baseline_pct": _calculate_pct_lift(map_final, map_baseline),
    }
    return lifts


def log_step_metrics(
    stage_name: str,
    metrics: dict,
    previous_map: float = None,
) -> None:
    """
    Logs metrics for a single evaluation step with optional lift vs previous stage.

    Args:
        stage_name: Name of the stage (e.g., "Baseline", "Two-Tower", "2-Stage").
        metrics: Dict with metric values (from compute_all_metrics).
        previous_map: MAP@12 from previous stage for lift calculation.
    """
    logger.info("=" * 60)
    logger.info(f"EVALUATION: {stage_name}")
    logger.info("-" * 60)

    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")

    if previous_map is not None:
        current_map = metrics.get("MAP@12", 0)
        lift = _calculate_pct_lift(current_map, previous_map)
        logger.info(f"  Lift vs previous: {lift:+.1f}%")

    logger.info("=" * 60)

    if mlflow.active_run():

        def sanitize_key(k):
            return k.replace("@", "_at_").replace("-", "_")

        clean_metrics = {sanitize_key(k): v for k, v in metrics.items()}
        mlflow.log_metrics(clean_metrics)


def log_stage_comparison(
    map_baseline: float,
    map_two_tower: float,
    map_final: float,
) -> None:
    """
    Logs final comparison summary with all MAP scores and lifts.
    """
    lifts = calculate_lifts(map_baseline, map_two_tower, map_final)

    logger.info("=" * 60)
    logger.info("STAGE COMPARISON SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Baseline:    MAP@12 = {map_baseline:.4f}")
    logger.info(
        f"  Two-Tower:   MAP@12 = {map_two_tower:.4f}  ({lifts['lift_tt_vs_baseline_pct']:+.1f}% vs baseline)"
    )
    logger.info(
        f"  2-Stage:     MAP@12 = {map_final:.4f}  ({lifts['lift_ranker_vs_tt_pct']:+.1f}% vs TT, {lifts['lift_ranker_vs_baseline_pct']:+.1f}% vs baseline)"
    )
    logger.info("=" * 60)

    if mlflow.active_run():
        mlflow.log_metrics(
            {
                "final_map_baseline": map_baseline,
                "final_map_two_tower": map_two_tower,
                "final_map_2stage": map_final,
                **lifts,
            }
        )
