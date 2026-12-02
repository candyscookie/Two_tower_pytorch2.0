import argparse
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src import config
from src.data.candidate_generation import generate_candidates
from src.data.preprocessing import run_preprocessing_pipeline
from src.models.baseline import run_popularity_baseline
from src.pipelines.analysis import run_shap_analysis
from src.pipelines.evaluation import log_stage_comparison
from src.pipelines.inference import evaluate_model, generate_submission_file
from src.pipelines.ranking import run_ranking_evaluation, train_ranker
from src.pipelines.training import train_model
from src.pipelines.tune_ranker import tune_ranker

EXPERIMENT_NAME = config.MLFLOW_EXPERIMENT_NAME

# Store metrics across steps for incremental comparison

_metrics_store = {}


def _get_latest_metric(metric_name):
    """Attempts to fetch the latest value of a metric from MLflow history."""
    try:
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            return None

        # Search all runs in experiment, order by start_time desc
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=20,  # Look at recent runs
        )

        if runs.empty:
            return None

        # Iterate to find the first non-null metric
        # Accessing metrics columns usually requires knowing exact key
        # MLflow dataframe columns often prefix with 'metrics.'
        metric_col = f"metrics.{metric_name}"
        if metric_col in runs.columns:
            for val in runs[metric_col]:
                if val is not None and not pd.isna(val):
                    return float(val)
    except Exception as e:
        print(
            f"Warning: Could not fetch previous metric {metric_name} from MLflow: {e}"
        )
        return None
    return None


def main(steps_to_run, shap_fold, skip_tuning=False):
    """Main orchestrator for the MLOps pipeline."""
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="Main Pipeline Run") as parent_run:
        print("--- Started Main Pipeline ---")
        print(f"MLflow Run ID: {parent_run.info.run_id}")

        # Step 1: Preprocess
        if "preprocess" in steps_to_run:
            with mlflow.start_run(run_name="Step 1: Preprocess", nested=True):
                print("\n>>> STEP 1: Running Data Preprocessing...")
                run_preprocessing_pipeline()

                print("Data Preprocessing finished successfully.")
        else:
            print("\n>>> SKIPPING STEP 1: Data Preprocessing")

        # Step 2: Baseline
        if "baseline" in steps_to_run:
            with mlflow.start_run(run_name="Step 2: Popularity Baseline", nested=True):
                print("\n>>> STEP 2: Running Popularity Baseline...")
                baseline_mapk = run_popularity_baseline()
                if baseline_mapk is not None:
                    mlflow.log_metric("MAP_at_12", baseline_mapk)
                    _metrics_store["baseline"] = baseline_mapk
                print("Popularity Baseline finished successfully.")
        else:
            print("\n>>> SKIPPING STEP 2: Popularity Baseline")

        # Step 3: Train Two-Tower
        if "train" in steps_to_run:
            with mlflow.start_run(run_name="Step 3: Train Two-Tower", nested=True):
                print("\n>>> STEP 3: Running Model Training...")
                model = train_model()
                print("Model Training finished successfully.")

                mlflow.log_params(
                    {
                        "epochs": config.EPOCHS,
                        "batch_size": config.BATCH_SIZE,
                        "embedding_dim": config.EMBEDDING_DIM,
                        "learning_rate": config.LEARNING_RATE,
                    }
                )

                mlflow.pytorch.log_model(
                    pytorch_model=model, artifact_path="two_tower_model"
                )
        else:
            print("\n>>> SKIPPING STEP 3: Model Training")

        # Step 4: Evaluate Two-Tower (for incremental comparison)
        if "evaluate-tt" in steps_to_run:
            with mlflow.start_run(run_name="Step 4: Evaluate Two-Tower", nested=True):
                print("\n>>> STEP 4: Evaluating Two-Tower Model...")
                # If baseline skipped, try fetch from history
                if "baseline" not in _metrics_store:
                    _metrics_store["baseline"] = _get_latest_metric("MAP_at_12")

                baseline_map = _metrics_store.get("baseline")
                metrics = evaluate_model(
                    stage_name="Two-Tower", previous_map=baseline_map
                )
                if metrics is not None:
                    _metrics_store["two_tower"] = metrics.get("MAP@12", 0)
                print("Two-Tower Evaluation finished successfully.")
        else:
            pass

        # Step 5: Generate Candidates
        if "candidates" in steps_to_run:
            with mlflow.start_run(run_name="Step 5: Candidate Generation", nested=True):
                print("\n>>> STEP 5: Generating Candidates...")
                generate_candidates(k=config.TOP_K)
                mlflow.log_param("top_k_candidates", config.TOP_K)
                print("Candidate Generation finished successfully.")
        else:
            print("\n>>> SKIPPING STEP 5: Candidate Generation")

        # Step 6: Tune Ranker (optional)
        best_params = None
        if "tune" in steps_to_run and not skip_tuning:
            with mlflow.start_run(run_name="Step 6: Tune Ranker", nested=True):
                print("\n>>> STEP 6: Tuning Ranker Hyperparameters...")
                best_params = tune_ranker(n_trials=config.RANKER_TUNING_TRIALS)
                print("Ranker Tuning finished successfully.")
        else:
            # Try to load previously saved best params
            best_params_path = config.MODELS_DIR / "ranker_best_params.json"
            if best_params_path.exists():
                with open(best_params_path) as f:
                    best_params = json.load(f)
                print(
                    f"\n>>> SKIPPING STEP 6: Using saved params from {best_params_path}"
                )
            else:
                print("\n>>> SKIPPING STEP 6: Ranker Tuning (using config defaults)")

        # Step 7: Train Ranker
        if "ranking" in steps_to_run:
            with mlflow.start_run(run_name="Step 7: Train Ranker", nested=True):
                print("\n>>> STEP 7: Training Ranking Model...")
                train_ranker(hyperparams=best_params)
                print("Ranker Training finished successfully.")
        else:
            print("\n>>> SKIPPING STEP 7: Ranker Training")

        if "evaluate" in steps_to_run:
            with mlflow.start_run(run_name="Step 8: Final Evaluation", nested=True):
                print("\n>>> STEP 8: Running Final Evaluation (2-Stage)...")

                # Use the dedicated Ranking Evaluation function
                # Try to get previous map from store or MLflow
                tt_map = _metrics_store.get("two_tower")
                if tt_map is None:
                    # Attempt to fetch from last run if possible, but for now we just look at current store
                    # A robust solution would query MLflow experiments, but that's complex.
                    # Let's just default to None and log what we have.
                    pass

                metrics = run_ranking_evaluation(previous_map=tt_map)

                if metrics:
                    _metrics_store["final"] = metrics.get("MAP@12")
                    print("Final Evaluation finished successfully.")

                    # Log Stage Comparison if all metrics available

                    pass
                else:
                    print("Final Evaluation failed (metrics is None).")

                # We need to manually log stage comparison here if we want it to be part of Step 9 log,
                # but run_pipeline does it globally at the end too.
                # Let's just store it for the final report.
        else:
            print("\n>>> SKIPPING STEP 8: Final Evaluation")

        # Step 9: SHAP Analysis
        if "shap" in steps_to_run:
            with mlflow.start_run(run_name="Step 9: SHAP Analysis", nested=True):
                print("\n>>> STEP 9: Running SHAP Analysis...")
                run_shap_analysis()
                print("SHAP Analysis finished successfully.")
        else:
            print("\n>>> SKIPPING STEP 9: SHAP Analysis")

        # Log Stage Comparison if all metrics available
        # Log directly to Parent Run for easy visibility in Experiment Table
        if all(k in _metrics_store for k in ["baseline", "two_tower", "final"]):
            print("\n>>> Logging Stage Comparison to Main Run...")
            log_stage_comparison(
                map_baseline=_metrics_store["baseline"],
                map_two_tower=_metrics_store["two_tower"],
                map_final=_metrics_store["final"],
            )

    # Step 10: Submission (outside parent run)
    if "submission" in steps_to_run:
        print("\n>>> STEP 10: Generating Final Submission File...")
        generate_submission_file()
        print("Submission generation finished successfully.")
    else:
        print("\n>>> SKIPPING STEP 10: Submission Generation")

    print("\n--- Pipeline Finished Successfully ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the full MLOps pipeline for the PyTorch Two-Tower Model."
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=[
            "preprocess",
            "baseline",
            "train",
            "evaluate-tt",
            "candidates",
            "ranking",
            "evaluate",
            "submission",
        ],
        help="Steps: preprocess, baseline, train, evaluate-tt, candidates, tune, ranking, evaluate, shap, submission",
    )
    parser.add_argument(
        "--shap-fold",
        type=int,
        default=0,
        help="The fold number to use for the SHAP analysis (default: 0).",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip hyperparameter tuning even if 'tune' is in steps.",
    )
    args = parser.parse_args()

    # Handle the "all" keyword for steps
    if "all" in args.steps:
        all_steps = [
            "preprocess",
            "baseline",
            "train",
            "evaluate-tt",
            "candidates",
            "tune",
            "ranking",
            "evaluate",
            "shap",
            "submission",
        ]
        steps_to_run = all_steps
    else:
        steps_to_run = args.steps

    main(steps_to_run, args.shap_fold, args.skip_tuning)
