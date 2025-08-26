"""
Evaluation utilities for ML pipelines.

This module provides bootstrap evaluation, metrics computation, and shared utilities
for both traditional ML models and transformer-based models.
"""

import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Union, Tuple
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve
)


@dataclass
class BaseConfig:
    """Base configuration class for ML pipelines."""
    random_state: int = 42
    output_dir: str = "results"

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)


class MetricsComputer:
    """Compute various classification metrics."""

    @staticmethod
    def compute_basic_metrics(y_pred: np.ndarray, y_true: np.ndarray,
                              threshold: float = 0.5) -> Dict[str, float]:
        """Compute basic classification metrics."""
        y_pred_binary = (y_pred > threshold).astype(int)

        return {
            'accuracy': accuracy_score(y_true, y_pred_binary),
            'auroc': roc_auc_score(y_true, y_pred),
            'auprc': average_precision_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred_binary),
            'minpse': np.min(np.abs(y_pred - y_true))  # Minimum prediction squared error
        }

    @staticmethod
    def compute_confusion_matrix(y_pred: np.ndarray, y_true: np.ndarray,
                                 threshold: float = 0.5) -> np.ndarray:
        """Compute confusion matrix."""
        y_pred_binary = (y_pred > threshold).astype(int)
        return confusion_matrix(y_true, y_pred_binary)

    @staticmethod
    def compute_curves(y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """Compute ROC and PR curves."""
        # ROC curve
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred)

        # Precision-Recall curve
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred)

        return {
            'roc_curve': {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': roc_thresholds.tolist()
            },
            'pr_curve': {
                'precision': precision.tolist(),
                'recall': recall.tolist(),
                'thresholds': pr_thresholds.tolist()
            }
        }


class BootstrapEvaluator:
    """Bootstrap evaluation for robust metrics computation."""

    def __init__(self, n_bootstrap: int = 1000, random_state: int = 42):
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        self.metrics_computer = MetricsComputer()

    def bootstrap_sample_single_task(self, predictions: np.ndarray, labels: np.ndarray) -> List[Dict[str, float]]:
        """Generate bootstrap samples and compute metrics for single task."""
        np.random.seed(self.random_state)
        metrics_list = []

        for _ in range(self.n_bootstrap):
            indices = np.random.choice(len(predictions), len(predictions), replace=True)
            boot_preds = predictions[indices]
            boot_labels = labels[indices]

            # Skip if bootstrap sample has only one class
            if len(np.unique(boot_labels)) < 2:
                continue

            metrics = self.metrics_computer.compute_basic_metrics(boot_preds, boot_labels)
            metrics_list.append(metrics)

        return metrics_list

    def bootstrap_sample_dual_task(self, preds_outcome: np.ndarray, preds_readmission: np.ndarray,
                                   labels_outcome: np.ndarray, labels_readmission: np.ndarray,
                                   k_samples: int = 10) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Generate bootstrap samples for dual task (outcome + readmission)."""
        length = len(preds_outcome)
        np.random.seed(self.random_state)
        bootstrapped_samples = []

        for _ in range(k_samples):
            sample_indices = np.random.choice(length, length, replace=True)

            sample_preds_outcome = preds_outcome[sample_indices]
            sample_preds_readmission = preds_readmission[sample_indices]
            sample_labels_outcome = labels_outcome[sample_indices]
            sample_labels_readmission = labels_readmission[sample_indices]

            bootstrapped_samples.append((
                sample_preds_outcome, sample_preds_readmission,
                sample_labels_outcome, sample_labels_readmission
            ))

        return bootstrapped_samples

    def compute_bootstrap_stats(self, metrics_list: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """Compute mean and std from bootstrap samples."""
        if not metrics_list:
            return {}

        result = {}
        for metric_name in metrics_list[0].keys():
            values = [m[metric_name] for m in metrics_list if metric_name in m]
            if values:
                result[metric_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'ci_lower': np.percentile(values, 2.5),
                    'ci_upper': np.percentile(values, 97.5)
                }
        return result

    def evaluate_single_task(self, predictions: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Complete bootstrap evaluation for single task."""
        # Compute point estimates
        point_metrics = self.metrics_computer.compute_basic_metrics(predictions, labels)
        conf_matrix = self.metrics_computer.compute_confusion_matrix(predictions, labels)
        curves = self.metrics_computer.compute_curves(predictions, labels)

        # Bootstrap evaluation
        bootstrap_metrics = self.bootstrap_sample_single_task(predictions, labels)
        bootstrap_stats = self.compute_bootstrap_stats(bootstrap_metrics)

        return {
            'point_estimates': point_metrics,
            'bootstrap_stats': bootstrap_stats,
            'confusion_matrix': conf_matrix.tolist(),
            'curves': curves,
            'n_samples': len(predictions),
            'n_positive': int(np.sum(labels)),
            'n_negative': int(len(labels) - np.sum(labels))
        }


class ResultsManager:
    """Manage saving and loading of results."""

    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

    def save_predictions(self, predictions_df: pd.DataFrame, filename: str) -> Path:
        """Save predictions to CSV."""
        filepath = self.output_dir / f"{filename}_predictions.csv"
        predictions_df.to_csv(filepath, index=False)
        return filepath

    def save_model(self, model_data: Dict[str, Any], filename: str) -> Path:
        """Save model and associated data."""
        filepath = self.output_dir / f"{filename}_model.pkl"
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        return filepath

    def save_results(self, results: Dict[str, Any], filename: str) -> Path:
        """Save results to JSON."""
        filepath = self.output_dir / f"{filename}_results.json"
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=self._json_serializer)
        return filepath

    def load_results(self, filepath: Union[str, Path]) -> Dict[str, Any]:
        """Load results from JSON."""
        with open(filepath, 'r') as f:
            return json.load(f)

    def load_model(self, filepath: Union[str, Path]) -> Dict[str, Any]:
        """Load model from pickle file."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def _json_serializer(obj):
        """JSON serializer for numpy arrays and other objects."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    def create_experiment_name(self, config: BaseConfig, model_type: str,
                               dataset_name: str = "", additional_info: str = "") -> str:
        """Create a unique experiment name."""
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        parts = [model_type]

        if dataset_name:
            parts.append(dataset_name.replace('/', '_'))
        if additional_info:
            parts.append(additional_info)
        parts.append(timestamp)

        return "_".join(parts)


class DatasetUtils:
    """Utilities for dataset handling."""

    @staticmethod
    def create_predictions_dataframe(splits_data: Dict[str, Dict[str, np.ndarray]],
                                     model_name: str = "model") -> pd.DataFrame:
        """Create a predictions DataFrame from multiple splits."""
        all_data = []

        for split_name, data in splits_data.items():
            split_df = pd.DataFrame({
                'split': split_name,
                'model': model_name,
                'true_label': data['labels'],
                'predicted_proba': data['predictions'],
                'predicted_label': (data['predictions'] > 0.5).astype(int)
            })

            # Add sample indices if available
            if 'indices' in data:
                split_df['sample_idx'] = data['indices']
            else:
                split_df['sample_idx'] = range(len(data['labels']))

            all_data.append(split_df)

        return pd.concat(all_data, ignore_index=True)

    @staticmethod
    def balance_dataset(X: List[str], y: np.ndarray, method: str = "undersample",
                        random_state: int = 42) -> Tuple[List[str], np.ndarray]:
        """Balance dataset using undersampling or oversampling."""
        np.random.seed(random_state)

        # Get class counts
        unique_classes, counts = np.unique(y, return_counts=True)
        minority_class = unique_classes[np.argmin(counts)]
        majority_class = unique_classes[np.argmax(counts)]
        min_count = np.min(counts)
        max_count = np.max(counts)

        if method == "undersample":
            # Undersample majority class
            majority_indices = np.where(y == majority_class)[0]
            minority_indices = np.where(y == minority_class)[0]

            sampled_majority = np.random.choice(majority_indices, min_count, replace=False)
            balanced_indices = np.concatenate([sampled_majority, minority_indices])

        elif method == "oversample":
            # Oversample minority class
            majority_indices = np.where(y == majority_class)[0]
            minority_indices = np.where(y == minority_class)[0]

            sampled_minority = np.random.choice(minority_indices, max_count, replace=True)
            balanced_indices = np.concatenate([majority_indices, sampled_minority])

        else:
            raise ValueError(f"Unknown balancing method: {method}")

        # Shuffle indices
        np.random.shuffle(balanced_indices)

        # Return balanced data
        X_balanced = [X[i] for i in balanced_indices]
        y_balanced = y[balanced_indices]

        return X_balanced, y_balanced


def get_binary_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Compute binary classification metrics (backwards compatibility)."""
    return MetricsComputer.compute_basic_metrics(y_pred, y_true)


def get_all_metrics(preds_outcome: np.ndarray, preds_readmission: np.ndarray,
                    labels_outcome: np.ndarray, labels_readmission: np.ndarray) -> Dict[str, float]:
    """Compute metrics for dual task (backwards compatibility)."""
    outcome_metrics = MetricsComputer.compute_basic_metrics(preds_outcome, labels_outcome)
    readmission_metrics = MetricsComputer.compute_basic_metrics(preds_readmission, labels_readmission)

    result = {}
    for key, value in outcome_metrics.items():
        result[f'outcome_{key}'] = value
    for key, value in readmission_metrics.items():
        result[f'readmission_{key}'] = value

    return result


def check_metric_is_better(new_value: float, old_value: float, metric_name: str) -> bool:
    """Check if new metric value is better than old value."""
    # For most metrics, higher is better
    higher_is_better = ['accuracy', 'auroc', 'auprc', 'f1']
    lower_is_better = ['minpse']  # Minimum prediction squared error

    if any(m in metric_name.lower() for m in higher_is_better):
        return new_value > old_value
    elif any(m in metric_name.lower() for m in lower_is_better):
        return new_value < old_value
    else:
        # Default to higher is better
        return new_value > old_value


# Backwards compatibility functions
def bootstrap(preds_outcome: np.ndarray, preds_readmission: np.ndarray,
              labels_outcome: np.ndarray, labels_readmission: np.ndarray,
              K: int = 10, N: int = 1000, seed: int = 42) -> List[Tuple]:
    """Bootstrap resampling for binary classification metrics (backwards compatibility)."""
    evaluator = BootstrapEvaluator(n_bootstrap=N, random_state=seed)
    return evaluator.bootstrap_sample_dual_task(
        preds_outcome, preds_readmission, labels_outcome, labels_readmission, K
    )


def export_metrics(bootstrapped_samples: List[Tuple]) -> Dict[str, Dict[str, float]]:
    """Export metrics from bootstrap samples (backwards compatibility)."""
    metrics = {
        "outcome_accuracy": [], "outcome_auroc": [], "outcome_auprc": [],
        "outcome_f1": [], "outcome_minpse": [],
        "readmission_accuracy": [], "readmission_auroc": [], "readmission_auprc": [],
        "readmission_f1": [], "readmission_minpse": []
    }

    for sample in bootstrapped_samples:
        sample_preds_outcome, sample_preds_readmission, sample_labels_outcome, sample_labels_readmission = sample
        res = get_all_metrics(sample_preds_outcome, sample_preds_readmission,
                              sample_labels_outcome, sample_labels_readmission)

        for k, v in res.items():
            if k in metrics:
                metrics[k].append(v)

    # Convert to numpy array and calculate stats
    for k, v in metrics.items():
        metrics[k] = {"mean": np.mean(v), "std": np.std(v)}

    return metrics


def run_bootstrap(preds_outcome: np.ndarray, preds_readmission: np.ndarray,
                  labels_outcome: np.ndarray, labels_readmission: np.ndarray,
                  seed: int = 42) -> Dict[str, Dict[str, float]]:
    """Run bootstrap evaluation (backwards compatibility)."""
    bootstrap_samples = bootstrap(preds_outcome, preds_readmission,
                                  labels_outcome, labels_readmission, seed=seed)
    return export_metrics(bootstrap_samples)