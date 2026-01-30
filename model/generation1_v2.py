"""
Traditional ML models pipeline with TF-IDF vectorization.

This module provides training pipelines for traditional ML models including
Logistic Regression, Random Forest, XGBoost, and LightGBM with TF-IDF features.
"""

import math
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List, Optional, Union
from pathlib import Path
import hashlib


import optuna
import xgboost as xgb
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, average_precision_score
from datasets import load_from_disk

from evaluation_utils import (
    BaseConfig, BootstrapEvaluator, ResultsManager,
    DatasetUtils, MetricsComputer
)
import sys
import argparse

@dataclass
class TraditionalMLConfig(BaseConfig):
    """Configuration for traditional ML pipeline."""
    dataset_name: str = ""
    model_type: str = "lr"  # lr, rf, xgb, lgb
    ngram_range: Tuple[int, int] = (1, 3)
    n_trials: int = 20
    text_column: str = "text"
    label_column: str = "labels"
    balance_data: bool = False
    balance_method: str = "" # oversample undersample


class BaseMLTrainer:
    """Base class for traditional ML model training with hyperparameter optimization."""

    def __init__(self, config: TraditionalMLConfig):
        self.config = config
        self.random_state = config.random_state

    def _create_objective_function(self, X_train: List[str], y_train: np.ndarray,
                                   X_val: List[str], y_val: np.ndarray) -> callable:
        """Create objective function for Optuna optimization."""
        raise NotImplementedError

    # def _create_study_name(self) -> str:
    #     """Create a short, unique study name for Optuna."""
    #     # Create a short hash of the config to ensure uniqueness while keeping it short
    #     config_str = f"{self.config.model_type}_{self.config.dataset_name}_{self.config.ngram_range}"
    #     return f"{self.config.model_type}_{self.config.dataset_name}_{self.config.ngram_range}"
    #     config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
    #     return f"{self.config.model_type}_{config_hash}"


    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: List[str], y_val: np.ndarray) -> Tuple[Any, TfidfVectorizer, Dict[str, Any]]:
        """Train model with hyperparameter optimization."""
        objective = self._create_objective_function(X_train, y_train, X_val, y_val)

        # Change study name style
        # study_name = self._create_study_name()
        # storage_path = Path(self.config.output_dir) / "optuna_studies" / f"{study_name}.db"
        # storage_path.parent.mkdir(parents=True, exist_ok=True)

        # Create study with persistent storage
        study_name = f"{self.config.model_type}_{hash(str(self.config))}"
        study_name = f"{self.config.model_type}_{self.config.dataset_name.split('/')[-1]}"
        storage_path = Path(self.config.output_dir) / "optuna_studies" / f"{study_name}.db"
        storage_path.parent.mkdir(parents=True, exist_ok=True)

        study = optuna.create_study(
            direction="maximize",
            study_name=study_name,
            storage=f"sqlite:///{storage_path}",
            load_if_exists=True,
            pruner=optuna.pruners.HyperbandPruner()
        )

        # Suppress optuna logs for cleaner output
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=self.config.n_trials, show_progress_bar=True, n_jobs=4)

        return self._train_best_model(study.best_params, X_train, y_train)

    def _train_best_model(self, best_params: Dict[str, Any],
                          X_train: List[str], y_train: np.ndarray) -> Tuple[Any, TfidfVectorizer, Dict[str, Any]]:
        """Train final model with best parameters."""
        raise NotImplementedError

    def predict(self, model: Any, tfidf: TfidfVectorizer, texts: List[str]) -> np.ndarray:
        """Make predictions on new data."""
        X_transformed = tfidf.transform(texts)
        return model.predict_proba(X_transformed)[:, 1]


class LogisticRegressionTrainer(BaseMLTrainer):
    """Logistic Regression trainer with TF-IDF."""

    def _create_objective_function(self, X_train: List[str], y_train: np.ndarray,
                                   X_val: List[str], y_val: np.ndarray) -> callable:
        def objective(trial):
            tfidf_params = {
                "max_df": trial.suggest_float("tfidf_max_df", 0.65, 0.95, step=0.05),
                "min_df": trial.suggest_int("tfidf_min_df", 1, 5),
                "max_features": trial.suggest_int("tfidf_max_features", 1000, 5000, step=500),
            }
            lr_params = {
                "penalty": trial.suggest_categorical("lr_penalty", ["l2", None]),
                "C": trial.suggest_float("lr_C", 1e-4, 10.0, log=True),
                "solver": trial.suggest_categorical("lr_solver", ["lbfgs", "saga"]),
            }

            tfidf = TfidfVectorizer(**tfidf_params, ngram_range=self.config.ngram_range)
            X_train_tfidf = tfidf.fit_transform(X_train)
            X_val_tfidf = tfidf.transform(X_val)

            model = LogisticRegression(
                **lr_params,
                max_iter=1000,
                class_weight="balanced",
                random_state=self.random_state
            )
            model.fit(X_train_tfidf, y_train)
            y_pred = model.predict_proba(X_val_tfidf)[:, 1]

            return average_precision_score(y_val, y_pred)

        return objective

    def _train_best_model(self, best_params: Dict[str, Any],
                          X_train: List[str], y_train: np.ndarray) -> Tuple[Any, TfidfVectorizer, Dict[str, Any]]:
        tfidf = TfidfVectorizer(
            max_df=best_params["tfidf_max_df"],
            min_df=best_params["tfidf_min_df"],
            ngram_range=self.config.ngram_range,
            max_features=best_params["tfidf_max_features"]
        )
        X_train_tfidf = tfidf.fit_transform(X_train)

        model = LogisticRegression(
            penalty=best_params["lr_penalty"],
            C=best_params["lr_C"],
            solver=best_params["lr_solver"],
            class_weight="balanced",
            max_iter=1000,
            random_state=self.random_state
        )
        model.fit(X_train_tfidf, y_train)

        return model, tfidf, best_params


class RandomForestTrainer(BaseMLTrainer):
    """Random Forest trainer with TF-IDF."""

    def _create_objective_function(self, X_train: List[str], y_train: np.ndarray,
                                   X_val: List[str], y_val: np.ndarray) -> callable:
        def objective(trial):
            tfidf_params = {
                "max_df": trial.suggest_float("tfidf_max_df", 0.7, 1.0, step=0.1),
                "min_df": trial.suggest_int("tfidf_min_df", 1, 10),
                "max_features": trial.suggest_int("tfidf_max_features", 1000, 5000, step=500),
            }
            rf_params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
                "max_depth": trial.suggest_int("max_depth", 5, 30, step=5),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            }

            tfidf = TfidfVectorizer(**tfidf_params, ngram_range=self.config.ngram_range)
            X_train_tfidf = tfidf.fit_transform(X_train)
            X_val_tfidf = tfidf.transform(X_val)

            model = RandomForestClassifier(
                **rf_params,
                class_weight="balanced",
                random_state=self.random_state
            )
            model.fit(X_train_tfidf, y_train)
            y_pred = model.predict_proba(X_val_tfidf)[:, 1]

            return average_precision_score(y_val, y_pred)

        return objective

    def _train_best_model(self, best_params: Dict[str, Any],
                          X_train: List[str], y_train: np.ndarray) -> Tuple[Any, TfidfVectorizer, Dict[str, Any]]:
        tfidf = TfidfVectorizer(
            max_df=best_params["tfidf_max_df"],
            min_df=best_params["tfidf_min_df"],
            ngram_range=self.config.ngram_range,
            max_features=best_params["tfidf_max_features"]
        )
        X_train_tfidf = tfidf.fit_transform(X_train)

        model = RandomForestClassifier(
            class_weight="balanced",
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            max_features=best_params["max_features"],
            random_state=self.random_state
        )
        model.fit(X_train_tfidf, y_train)

        return model, tfidf, best_params


class XGBoostTrainer(BaseMLTrainer):
    """XGBoost trainer with TF-IDF."""

    def _create_objective_function(self, X_train: List[str], y_train: np.ndarray,
                                   X_val: List[str], y_val: np.ndarray) -> callable:
        num_pos = sum(y_train == 1)
        num_neg = sum(y_train == 0)
        scale_pos_weight = math.sqrt(num_neg / num_pos) if num_pos > 0 else 1.0

        def objective(trial):
            tfidf_params = {
                "max_df": trial.suggest_float("tfidf_max_df", 0.7, 0.95),
                "min_df": trial.suggest_int("tfidf_min_df", 1, 10),
                "max_features": trial.suggest_int("tfidf_max_features", 1000, 3000, step=500),
            }
            xgb_params = {
                'n_estimators': trial.suggest_int("n_estimators", 100,500, step=50),
                'max_depth': trial.suggest_int("max_depth", 3, 10),
                'learning_rate': trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                'subsample': trial.suggest_float("subsample", 0.6, 1.0, step=0.1),
                'reg_alpha': trial.suggest_float("reg_alpha", 0, 10),
                'reg_lambda': trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            }

            tfidf = TfidfVectorizer(**tfidf_params, ngram_range=self.config.ngram_range)
            X_train_tfidf = tfidf.fit_transform(X_train)
            X_val_tfidf = tfidf.transform(X_val)

            model = xgb.XGBClassifier(
                **xgb_params,
                random_state=self.random_state,
                # use_label_encoder=False,
                eval_metric='auc',
                tree_method='hist',
                scale_pos_weight=scale_pos_weight
            )
            model.fit(X_train_tfidf, y_train)
            y_pred = model.predict_proba(X_val_tfidf)[:, 1]

            return average_precision_score(y_val, y_pred)

        return objective

    def _train_best_model(self, best_params: Dict[str, Any],
                          X_train: List[str], y_train: np.ndarray) -> Tuple[Any, TfidfVectorizer, Dict[str, Any]]:
        num_pos = sum(y_train == 1)
        num_neg = sum(y_train == 0)
        scale_pos_weight = math.sqrt(num_neg / num_pos) if num_pos > 0 else 1.0

        tfidf = TfidfVectorizer(
            max_df=best_params["tfidf_max_df"],
            min_df=best_params["tfidf_min_df"],
            ngram_range=self.config.ngram_range,
            max_features=best_params["tfidf_max_features"]
        )
        X_train_tfidf = tfidf.fit_transform(X_train)

        xgb_params = {k: v for k, v in best_params.items() if not k.startswith('tfidf_')}
        model = xgb.XGBClassifier(
            **xgb_params,
            random_state=self.random_state,
            # use_label_encoder=False,
            eval_metric='auc',
            tree_method='hist',
            scale_pos_weight=scale_pos_weight
        )
        model.fit(X_train_tfidf, y_train)

        return model, tfidf, best_params


class LightGBMTrainer(BaseMLTrainer):
    """LightGBM trainer with TF-IDF."""

    def _create_objective_function(self, X_train: List[str], y_train: np.ndarray,
                                   X_val: List[str], y_val: np.ndarray) -> callable:
        num_pos = sum(y_train == 1)
        num_neg = sum(y_train == 0)
        scale_pos_weight = num_neg / num_pos if num_pos > 0 else 1.0

        def objective(trial):
            tfidf_params = {
                "max_df": trial.suggest_float("tfidf_max_df", 0.7, 0.95, step=0.05),
                "min_df": trial.suggest_int("tfidf_min_df", 1, 10),
                "max_features": trial.suggest_int("tfidf_max_features", 1000, 5000, step=500),
            }
            lgb_params = {
                'objective': 'binary',
                'n_estimators': trial.suggest_int("n_estimators", 100, 500, step=50),
                'max_depth': trial.suggest_int("max_depth", 3, 10, step=1),
                'learning_rate': trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                'num_leaves': trial.suggest_int("num_leaves", 20, 100),
                'reg_alpha': trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),  # Log scale
                'reg_lambda': trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),  # Log scale
            }

            tfidf = TfidfVectorizer(**tfidf_params, ngram_range=self.config.ngram_range)
            X_train_tfidf = tfidf.fit_transform(X_train).astype(np.float32)
            X_val_tfidf = tfidf.transform(X_val).astype(np.float32)

            model = LGBMClassifier(
                **lgb_params,
                random_state=self.random_state,
                scale_pos_weight=scale_pos_weight,
                metric='auc',
                force_col_wise=True,  # Avoid threading issues
                verbose = -1  # Suppress warnings
            )
            model.fit(X_train_tfidf, y_train, eval_metric='auc')
            y_pred = model.predict_proba(X_val_tfidf)[:, 1]

            return average_precision_score(y_val, y_pred)

        return objective

    def _train_best_model(self, best_params: Dict[str, Any],
                          X_train: List[str], y_train: np.ndarray) -> Tuple[Any, TfidfVectorizer, Dict[str, Any]]:
        num_pos = sum(y_train == 1)
        num_neg = sum(y_train == 0)
        scale_pos_weight = num_neg / num_pos if num_pos > 0 else 1.0

        tfidf = TfidfVectorizer(
            max_df=best_params["tfidf_max_df"],
            min_df=best_params["tfidf_min_df"],
            ngram_range=self.config.ngram_range,
            max_features=best_params["tfidf_max_features"]
        )
        X_train_tfidf = tfidf.fit_transform(X_train).astype(np.float32)

        lgb_params = {k: v for k, v in best_params.items() if not k.startswith('tfidf_')}
        lgb_params['objective'] = 'binary'

        model = LGBMClassifier(
            **lgb_params,
            random_state=self.random_state,
            scale_pos_weight=scale_pos_weight,
            eval_metric='auc'
        )
        model.fit(X_train_tfidf, y_train)

        return model, tfidf, best_params


class TraditionalMLPipeline:
    """Main pipeline for traditional ML models."""

    TRAINERS = {
        'lr': LogisticRegressionTrainer,
        'rf': RandomForestTrainer,
        'xgb': XGBoostTrainer,
        'lgb': LightGBMTrainer,
    }

    def __init__(self, config: TraditionalMLConfig):
        self.config = config
        self.results_manager = ResultsManager(config.output_dir)
        self.evaluator = BootstrapEvaluator(random_state=config.random_state)
        self.dataset_utils = DatasetUtils()

    def load_data(self) -> Dict[str, Dict[str, Union[List[str], np.ndarray]]]:
        """Load dataset from Hugging Face."""
        print(f"Loading dataset: {self.config.dataset_name}")
        dataset = load_from_disk(self.config.dataset_name)

        data = {}
        for split in ['train', 'val', 'test']:
            if split in dataset:

                texts = dataset[split][self.config.text_column]
                labels = np.array(dataset[split][self.config.label_column])

                # Convert texts to list if needed
                if not isinstance(texts, list):
                    texts = list(texts)

                # Balance data if requested
                if split == 'train' and self.config.balance_data:
                    print(f"Balancing training data using {self.config.balance_method}")
                    texts, labels = self.dataset_utils.balance_dataset(
                        texts, labels, method=self.config.balance_method,
                        random_state=self.config.random_state
                    )

                data[split] = {'texts': texts, 'labels': labels}
                print(f"{split} set: {len(texts)} samples, {np.sum(labels)} positive")

        return data

    def train_model(self, data: Dict[str, Dict[str, Union[List[str], np.ndarray]]]) -> Tuple[
        Any, TfidfVectorizer, Dict[str, Any]]:
        """Train the specified model."""
        trainer_class = self.TRAINERS.get(self.config.model_type)
        if not trainer_class:
            raise ValueError(f"Unsupported model type: {self.config.model_type}")

        print(f"Training {self.config.model_type} model...")
        trainer = trainer_class(self.config)

        model, tfidf, best_params = trainer.train(
            data['train']['texts'], data['train']['labels'],
            data['val']['texts'], data['val']['labels']
        )

        print(f"Best hyperparameters: {best_params}")
        return model, tfidf, best_params

    def evaluate_model(self, model: Any, tfidf: TfidfVectorizer,
                       data: Dict[str, Dict[str, Union[List[str], np.ndarray]]]) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """Evaluate model with bootstrap metrics."""
        print("Evaluating model...")
        results = {}
        predictions_data = {}

        trainer_class = self.TRAINERS.get(self.config.model_type)
        trainer = trainer_class(self.config)

        for split in ['val', 'test']:
            if split not in data:
                continue

            print(f"Evaluating on {split} set...")
            y_pred = trainer.predict(model, tfidf, data[split]['texts'])
            y_true = data[split]['labels']

            # Store predictions for later use
            predictions_data[split] = {
                'predictions': y_pred,
                'labels': y_true
            }

            # Bootstrap evaluation
            results[split] = self.evaluator.evaluate_single_task(y_pred, y_true)

            # Print summary
            metrics = results[split]['point_estimates']
            print(f"  {split} - AUC-ROC: {metrics['auroc']:.4f}, "
                  f"AUC-PRC: {metrics['auprc']:.4f}, F1: {metrics['f1']:.4f}")

        # Create predictions DataFrame
        predictions_df = self.dataset_utils.create_predictions_dataframe(
            predictions_data, model_name=f"{self.config.model_type}_tfidf"
        )

        return results, predictions_df

    def run(self) -> Dict[str, Any]:
        """Run the complete traditional ML pipeline."""
        print(f"Starting Traditional ML Pipeline")
        print(f"Config: {self.config}")

        # Load data
        data = self.load_data()

        # Train model
        model, tfidf, best_params = self.train_model(data)

        # Evaluate model
        results, predictions_df = self.evaluate_model(model, tfidf, data)

        # Create experiment name
        experiment_name = self.results_manager.create_experiment_name(
            self.config,
            f"{self.config.model_type}_tfidf",
            self.config.dataset_name
        )

        # Save results
        model_data = {
            'model': model,
            'tfidf': tfidf,
            'config': self.config,
            'best_params': best_params
        }

        results_data = {
            'config': self.config.to_dict(),
            'best_params': best_params,
            'evaluation_results': results,
            'model_type': f"{self.config.model_type}_tfidf"
        }

        # Save all outputs
        model_path = self.results_manager.save_model(model_data, experiment_name)
        predictions_path = self.results_manager.save_predictions(predictions_df, experiment_name)
        results_path = self.results_manager.save_results(results_data, experiment_name)

        print(f"\n=== Results Summary ===")
        for split, split_results in results.items():
            bootstrap_stats = split_results['bootstrap_stats']
            print(f"\n{split.upper()} Set:")
            for metric, stats in bootstrap_stats.items():
                print(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f} "
                      f"[{stats['ci_lower']:.4f}, {stats['ci_upper']:.4f}]")

        print(f"\nFiles saved:")
        print(f"  Model: {model_path}")
        print(f"  Predictions: {predictions_path}")
        print(f"  Results: {results_path}")

        return results_data


def load_config_from_file(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML or JSON file."""
    import yaml
    import json

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        if config_path.suffix.lower() in ['.yml', '.yaml']:
            return yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            return json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train traditional ML models with TF-IDF features",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Configuration file
    parser.add_argument(
        '--config',
        type=str,
        help="Path to YAML or JSON configuration file"
    )

    # Dataset arguments
    parser.add_argument(
        '--dataset_name',
        type=str,
        help="Dataset name or path (HuggingFace dataset or local path)"
    )
    parser.add_argument(
        '--text_column',
        type=str,
        default="text",
        help="Name of the text column in the dataset"
    )
    parser.add_argument(
        '--label_column',
        type=str,
        default="labels",
        help="Name of the label column in the dataset"
    )

    # Model arguments
    parser.add_argument(
        '--model_type',
        type=str,
        choices=['lr', 'rf', 'xgb', 'lgb'],
        default="lr",
        help="Type of model to train"
    )
    parser.add_argument(
        '--ngram_range',
        type=str,
        default="1,3",
        help="N-gram range for TF-IDF (e.g., '1,2' for unigrams and bigrams)"
    )
    parser.add_argument(
        '--n_trials',
        type=int,
        default=20,
        help="Number of hyperparameter optimization trials"
    )

    # Data preprocessing
    parser.add_argument(
        '--balance_data',
        action='store_true',
        help="Whether to balance the training data"
    )
    parser.add_argument(
        '--balance_method',
        type=str,
        choices=['undersample', 'oversample'],
        default="undersample",
        help="Method for balancing data"
    )

    # Output arguments
    parser.add_argument(
        '--output_dir',
        type=str,
        default="results/traditional_ml",
        help="Output directory for results"
    )
    parser.add_argument(
        '--random_state',
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )

    return parser.parse_args()

def create_config_from_args(args: argparse.Namespace) -> TraditionalMLConfig:
    """Create configuration from command line arguments and optional config file."""

    # Start with default config
    config_dict = {}

    # Load from config file if provided
    if args.config:
        print(f"Loading configuration from: {args.config}")
        config_dict = load_config_from_file(args.config)

    else:
        #
        arg_dict = vars(args)

        # Parse ngram_range
        if 'ngram_range' in arg_dict and arg_dict['ngram_range']:
            ngram_parts = arg_dict['ngram_range'].split(',')
            if len(ngram_parts) == 2:
                arg_dict['ngram_range'] = (int(ngram_parts[0]), int(ngram_parts[1]))
            else:
                raise ValueError(f"Invalid ngram_range format: {arg_dict['ngram_range']}. Expected 'min,max'")

        # Remove None values and config file path from args
        for key, value in arg_dict.items():
            if key != 'config' and value is not None:
                config_dict[key] = value

        # Validate required arguments
        if 'dataset_name' not in config_dict or not config_dict['dataset_name']:
            raise ValueError("dataset_name must be provided either via --dataset_name or in config file")

    return TraditionalMLConfig(**config_dict)


def save_example_config(output_path: str = "config/example_config.yaml"):
    """Save an example configuration file."""
    import yaml

    example_config = {
        'dataset_name': 'your_dataset_name_or_path',
        'model_type': 'lr',
        'ngram_range': [1, 3],
        'n_trials': 20,
        'text_column': 'text',
        'label_column': 'labels',
        'balance_data': False,
        'balance_method': 'undersample',
        'output_dir': 'results/traditional_ml',
        'random_state': 42
    }

    with open(output_path, 'w') as f:
        yaml.dump(example_config, f, default_flow_style=False, indent=2)

    print(f"Example configuration saved to: {output_path}")

def main():
    # Parse arguments
    args = parse_arguments()

    # Special case: if no arguments provided, show help and create example config
    if len(sys.argv) == 1:
        parser = argparse.ArgumentParser()
        parser.print_help()
        print("\n" + "=" * 50)
        print("Creating example configuration file...")
        save_example_config()
        print("\nUsage examples:")
        print("  python traditional_models.py --config example_config.yaml")
        print("  python traditional_models.py --dataset_name imdb --model_type xgb --n_trials 50")
        print("  python traditional_models.py --config example_config.yaml --model_type rf --n_trials 30")
        return

    try:
        # Create configuration
        config = create_config_from_args(args)

        print("Configuration:")
        print("-" * 40)
        for key, value in config.to_dict().items():
            print(f"  {key}: {value}")
        print("-" * 40)

        # Run pipeline
        pipeline = TraditionalMLPipeline(config)
        results = pipeline.run()

        return results

    except Exception as e:
        print(f"Error: {e}")
        return None

    # """Example usage of the Traditional ML Pipeline."""
    #
    # datapath="/deepia/inutero/efemeris/data/datasets/all_txt_presc_t1_en"
    # outputdir = "/deepia/inutero/efemeris/expes/g1"
    # config = TraditionalMLConfig(
    #     dataset_name=datapath,  # Replace with actual dataset
    #     model_type="lr",  # lr, rf, xgb, lgb
    #     ngram_range=(1, 2),
    #     n_trials=20,
    #     text_column="text",
    #     label_column="labels",
    #     balance_data=False,
    #     output_dir=outputdir
    # )
    #
    # pipeline = TraditionalMLPipeline(config)
    # results = pipeline.run()
    #
    # return results


if __name__ == "__main__":
    main()