# Script to train xgboost model with number-based data

import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
import pickle
import xgboost as xgb
import lightgbm as lgb
import optuna
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, precision_score, recall_score,
                             average_precision_score, recall_score, confusion_matrix, roc_curve)
from sklearn.linear_model import LogisticRegression
import math
import sys
import json


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

processed_db: str = '/deepia/inutero/efemeris/data/efemeris_journal' # Contains data from T30, T14 are in a subfolder
storage_path = '/data/expes_efemeris/g1_number_t30'
storage_path = '/data/expes_efemeris/g1_number_t30_light' # for easy light version

def load_numpy_matrices(load_path):

    data = {
        'X_train': np.load(f'{load_path}_X_train.npy'),
        'y_train': np.load(f'{load_path}_y_train.npy'),
        'X_dev': np.load(f'{load_path}_X_dev.npy'),
        'y_dev': np.load(f'{load_path}_y_dev.npy'),
        'X_test': np.load(f'{load_path}_X_test.npy'),
        'y_test': np.load(f'{load_path}_y_test.npy')
    }

    with open(f'{load_path}_feature_names.pkl', 'rb') as f:
        data['feature_names'] = pickle.load(f)

    print(f"Loaded datasets:")
    print(f"  Train: X={data['X_train'].shape}, y={data['y_train'].shape}")
    print(f"  Dev:   X={data['X_dev'].shape}, y={data['y_dev'].shape}")
    print(f"  Test:  X={data['X_test'].shape}, y={data['y_test'].shape}")

    return data



def load_numpy_matrices_perc(load_path, perc=1):

    data = {
        'X_train': np.load(f'{load_path}_X_train_{perc}.npy'),
        'y_train': np.load(f'{load_path}_y_train_{perc}.npy'),
        'X_dev': np.load(f'{load_path}_X_dev_{perc}.npy'),
        'y_dev': np.load(f'{load_path}_y_dev_{perc}.npy'),
        'X_test': np.load(f'{load_path}_X_test_{perc}.npy'),
        'y_test': np.load(f'{load_path}_y_test_{perc}.npy')
    }

    with open(f'{load_path}_feature_names_{perc}.pkl', 'rb') as f:
        data['feature_names'] = pickle.load(f)

    print(f"Loaded datasets:")
    print(f"  Train: X={data['X_train'].shape}, y={data['y_train'].shape}")
    print(f"  Dev:   X={data['X_dev'].shape}, y={data['y_dev'].shape}")
    print(f"  Test:  X={data['X_test'].shape}, y={data['y_test'].shape}")

    return data



def optimal_threshold_youden(y_true, y_pred):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    J = tpr - fpr
    return thresholds[np.argmax(J)]


def compute_basic_metrics(y_pred, y_true,threshold = 0.5):
    """Compute basic classification metrics."""

    threshold = optimal_threshold_youden(y_true, y_pred)

    y_pred_binary = (y_pred > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # recall for positive class
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # recall for negative class
    return {
        # 'accuracy': accuracy_score(y_true, y_pred_binary),
        'auroc': roc_auc_score(y_true, y_pred),
        'auprc': average_precision_score(y_true, y_pred),
        'sensitivity': sensitivity,
        'specificity': specificity,
        'f1': f1_score(y_true, y_pred_binary),
        'minpse': np.min(np.abs(y_pred - y_true)),  # Minimum prediction squared error
    }


def compute_bootstrap_stats(metrics_list):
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

def bootstrap_sample_single_task(predictions, labels, n_bootstrap=500):
    """Generate bootstrap samples and compute metrics for single task."""
    np.random.seed(42)
    metrics_list = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(len(predictions), len(predictions), replace=True)
        boot_preds = predictions[indices]
        boot_labels = labels[indices]

        # Skip if bootstrap sample has only one class
        if len(np.unique(boot_labels)) < 2:
            continue

        metrics = compute_basic_metrics(boot_preds, boot_labels)
        metrics_list.append(metrics)

    return metrics_list



def create_predictions_dataframe(data, model_name= "model"):
    """Create a predictions DataFrame from multiple splits."""
    all_data = []

    split_df = pd.DataFrame({
        'split': 'test',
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




def train_lr_with_optuna(load_path, n_trials=100, random_state=42, study_name='test'):
    """
    Train Logistic regression model with Optuna hyperparameter optimization.

    Parameters:
    -----------
    load_path : str
        Base path for loading numpy matrices
    n_trials : int
        Number of Optuna trials
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    dict : Dictionary containing best_model, best_params, results
    """

    # Load data
    data = load_numpy_matrices(load_path)
    X_train, y_train = data['X_train'], data['y_train']
    X_dev, y_dev = data['X_dev'], data['y_dev']
    X_test, y_test = data['X_test'], data['y_test']

    num_pos = sum(y_train == 1)
    num_neg = sum(y_train == 0)
    scale_pos_weight = math.sqrt(num_neg / num_pos) if num_pos > 0 else 1.0

    def objective(trial):
        """Optuna objective function"""

        # Suggest hyperparameters
        C = trial.suggest_float('C', 1e-4, 1e2, log=True)
        penalty = trial.suggest_categorical('penalty', ['l1', 'l2', 'elasticnet'])
        solver = trial.suggest_categorical('solver', ['liblinear', 'saga'])

        params = {
            'C': C,
            'penalty': penalty,
            'solver': solver,
            'random_state': random_state,
            'max_iter': 1000,
            'class_weight': {0: 1.0, 1: scale_pos_weight}
        }

        # Handle elasticnet-specific parameters
        if penalty == 'elasticnet':
            params['l1_ratio'] = trial.suggest_float('l1_ratio', 0.0, 1.0)
            params['solver'] = 'saga'  # elasticnet only works with saga
        elif penalty == 'l1':
            # l1 works with liblinear and saga
            pass
        elif penalty == 'l2':
            # l2 works with all solvers
            pass

        try:
            # Train model
            model = LogisticRegression(**params)
            model.fit(X_train, y_train)

            # Predict probabilities on dev set
            y_pred_proba = model.predict_proba(X_dev)[:, 1]
            return average_precision_score(y_dev, y_pred_proba)
        except Exception as e:
            # Handle invalid parameter combinations
            print(f"Trial failed: {e}")
            return 0.0



    # Run Optuna optimization
    print(f"\nStarting Optuna optimization with {n_trials} trials...")
    final_storage_path = f"{storage_path}/{study_name}.db"
    print(storage_path, final_storage_path)
    os.makedirs(storage_path, exist_ok=True)
    study = optuna.create_study(direction='maximize',
                                study_name=study_name,
                                storage=f"sqlite:///{final_storage_path}",
                                load_if_exists=True,
                                pruner=optuna.pruners.HyperbandPruner())
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True, n_jobs=4)

    print(f"\nBest trial:")
    print(f"  AUC: {study.best_trial.value:.4f}")
    print(f"  Params: {study.best_trial.params}")

    # Train final model with best parameters
    best_params = study.best_trial.params.copy()
    best_params.update({
        'random_state': random_state,
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'scale_pos_weight': scale_pos_weight
    })

    print("\nTraining final model with best parameters...")
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_dev, y_dev)],
        # early_stopping_rounds=50,
        verbose=False
    )

    # Count parameters
    num_features = X_train.shape[1]
    num_params = num_features + 1  # weights + bias
    print(f"\nModel parameters: {num_params} (features: {num_features}, bias: 1)")


    # Evaluate on test set
    def evaluate(model, X, y_true, set_name):
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        predictions_data = {
            'predictions': y_pred_proba,
            'labels': y_true
        }

        metrics_list = bootstrap_sample_single_task(y_pred_proba, y_true)
        metrics_stats = compute_bootstrap_stats(metrics_list)
        print(f"\n{set_name} set metrics:")
        for metric, stats in metrics_stats.items():
            print(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")

        predictions_df = create_predictions_dataframe(predictions_data, model_name='lr')
        return metrics_stats, predictions_df

    test_metrics, test_preds = evaluate(best_model, X_test, y_test, "Test")

    # Save model
    model_path = f'{storage_path}/{study_name}_best_model.json'
    best_model.save_model(model_path)
    print(f"\nModel saved to: {model_path}")

    return {
        'best_model': best_model,
        'best_params': study.best_trial.params,
        'study': study,
        'results': {
            'test': {'metrics': test_metrics, 'predictions': test_preds}
        },
        'feature_names': data['feature_names']
    }



def train_xgboost_with_optuna(load_path, n_trials=100, random_state=42, study_name='test'):
    """
    Train XGBoost model with Optuna hyperparameter optimization.

    Parameters:
    -----------
    load_path : str
        Base path for loading numpy matrices
    n_trials : int
        Number of Optuna trials
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    dict : Dictionary containing best_model, best_params, results
    """

    # Load data
    data = load_numpy_matrices(load_path)
    X_train, y_train = data['X_train'], data['y_train']
    X_dev, y_dev = data['X_dev'], data['y_dev']
    X_test, y_test = data['X_test'], data['y_test']

    num_pos = sum(y_train == 1)
    num_neg = sum(y_train == 0)
    scale_pos_weight = math.sqrt(num_neg / num_pos) if num_pos > 0 else 1.0

    def objective(trial):
        """Optuna objective function"""

        params = {
            'eval_metric': 'auc',
            'random_state': random_state,
            'tree_method': 'hist',
            'scale_pos_weight': scale_pos_weight,

            # Hyperparameters to optimize
            'n_estimators': trial.suggest_int('n_estimators', 50, 950, step=100),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0, step=0.1),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        }

        # Train model using XGBClassifier
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            # early_stopping_rounds=50,
            verbose=False
        )

        # Predict probabilities on dev set
        y_pred_proba = model.predict_proba(X_dev)[:, 1]
        # auc = roc_auc_score(y_dev, y_pred_proba)
        return average_precision_score(y_dev, y_pred_proba)

    # Run Optuna optimization
    print(f"\nStarting Optuna optimization with {n_trials} trials...")
    final_storage_path = f"{storage_path}/{study_name}.db"
    print(storage_path, final_storage_path)
    os.makedirs(storage_path, exist_ok=True)
    study = optuna.create_study(direction='maximize',
                                study_name=study_name,
                                storage=f"sqlite:///{final_storage_path}",
                                load_if_exists=True,
                                pruner=optuna.pruners.HyperbandPruner())
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True, n_jobs=4)

    print(f"\nBest trial:")
    print(f"  AUC: {study.best_trial.value:.4f}")
    print(f"  Params: {study.best_trial.params}")

    # Train final model with best parameters
    best_params = study.best_trial.params.copy()
    best_params.update({
        'random_state': random_state,
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'scale_pos_weight': scale_pos_weight
    })

    print("\nTraining final model with best parameters...")
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_dev, y_dev)],
        # early_stopping_rounds=50,
        verbose=False
    )

    # Evaluate on test set
    def evaluate(model, X, y_true, set_name):
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        predictions_data = {
            'predictions': y_pred_proba,
            'labels': y_true
        }

        metrics_list = bootstrap_sample_single_task(y_pred_proba, y_true)
        metrics_stats = compute_bootstrap_stats(metrics_list)
        print(f"\n{set_name} set metrics:")
        for metric, stats in metrics_stats.items():
            print(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")

        predictions_df = create_predictions_dataframe(predictions_data, model_name='xgb')
        return metrics_stats, predictions_df

    test_metrics, test_preds = evaluate(best_model, X_test, y_test, "Test")

    # Save model
    model_path = f'{storage_path}/{study_name}_best_model.json'
    best_model.save_model(model_path)
    print(f"\nModel saved to: {model_path}")

    return {
        'best_model': best_model,
        'best_params': study.best_trial.params,
        'study': study,
        'results': {
            'test': {'metrics': test_metrics, 'predictions': test_preds}
        },
        'feature_names': data['feature_names']
    }


def train_lightgbm_with_optuna(load_path, n_trials=100, random_state=42, study_name='test', percentage=-1):
    """
    Train LightGBM model with Optuna hyperparameter optimization.

    Parameters
    ----------
    load_path : str
        Base path for loading numpy matrices (via load_numpy_matrices)
    n_trials : int
        Number of Optuna trials
    random_state : int
        Random seed for reproducibility
    study_name : str
        Name for the Optuna study (used in SQLite storage)

    Returns
    -------
    dict
        Dictionary containing best_model, best_params, study, and test results
    """

    # ---- Load data ----
    if percentage == -1:
        data = load_numpy_matrices(load_path)
    else:
        data = load_numpy_matrices_perc(load_path, percentage)

    X_train, y_train = data['X_train'], data['y_train']
    X_dev, y_dev = data['X_dev'], data['y_dev']
    X_test, y_test = data['X_test'], data['y_test']

    # ---- Handle class imbalance ----
    num_pos = sum(y_train == 1)
    num_neg = sum(y_train == 0)
    scale_pos_weight = math.sqrt(num_neg / num_pos) if num_pos > 0 else 1.0

    # ---- Objective function for Optuna ----
    def objective(trial):
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'verbosity': -1,
            'boosting_type': 'gbdt',
            'random_state': random_state,
            'scale_pos_weight': scale_pos_weight,

            # Tunable hyperparameters
            'n_estimators': trial.suggest_int("n_estimators", 100, 700, step=100),
            'max_depth': trial.suggest_int("max_depth", 3, 12, step=1),
            'learning_rate': trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            'num_leaves': trial.suggest_int("num_leaves", 20, 100, step=10),
            'reg_alpha': trial.suggest_float("reg_alpha", 0, 10),
            'reg_lambda': trial.suggest_float("reg_lambda", 1, 10),
        }

        # ---- Train model ----
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)

        # ---- Evaluate on validation (dev) set ----
        y_pred_proba = model.predict_proba(X_dev)[:, 1]
        return average_precision_score(y_dev, y_pred_proba)


    # Run Optuna optimization
    print(f"\nStarting Optuna optimization with {n_trials} trials...")
    final_storage_path = f"{storage_path}/{study_name}.db"
    os.makedirs(storage_path, exist_ok=True)
    study = optuna.create_study(direction='maximize',
                                study_name=study_name,
                                storage=f"sqlite:///{final_storage_path}",
                                load_if_exists=True,
                                pruner=optuna.pruners.HyperbandPruner())
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True, n_jobs=4)

    print(f"\nBest trial:")
    print(f"  AUC: {study.best_trial.value:.4f}")
    print(f"  Params: {study.best_trial.params}")

    # Train final model with best parameters
    best_params = study.best_trial.params.copy()
    best_params.update({
        'objective': 'binary',
        'metric': 'auc',
        # 'verbosity': -1,
        'boosting_type': 'gbdt',
        'random_state': random_state,
        'scale_pos_weight': scale_pos_weight
    })

    print("\nTraining final model with best parameters...")
    best_model = lgb.LGBMClassifier(**best_params)
    best_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_dev, y_dev)],
        # early_stopping_rounds=50,
        # verbose=False
    )

    # Evaluate on test set
    def evaluate(model, X, y_true, set_name):
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        predictions_data = {
            'predictions': y_pred_proba,
            'labels': y_true
        }

        metrics_list = bootstrap_sample_single_task(y_pred_proba, y_true)
        metrics_stats = compute_bootstrap_stats(metrics_list)
        print(f"\n{set_name} set metrics:")
        for metric, stats in metrics_stats.items():
            print(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")

        predictions_df = create_predictions_dataframe(predictions_data, model_name='lgb')
        return metrics_stats, predictions_df

    test_metrics, test_preds = evaluate(best_model, X_test, y_test, "Test")

    # Save model
    # model_path = f'{storage_path}/{study_name}_best_model.json'
    # best_model.save_model(model_path)
    # print(f"\nModel saved to: {model_path}")

    return {
        'best_model': best_model,
        'best_params': study.best_trial.params,
        'study': study,
        'results': {
            'test': {'metrics': test_metrics, 'predictions': test_preds}
        },
        'feature_names': data['feature_names']
    }

def save_results(results_dict, prefix_path):
    """
    Save a results dictionary to disk:
      - full dict as .pkl
      - test results as .csv
    """

    # Ensure directory exists
    os.makedirs(os.path.dirname(prefix_path), exist_ok=True)

    # ---- Save full dictionary as pickle ----
    pkl_path = f"{prefix_path}.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(results_dict, f)
    print(f"Saved dictionary to: {pkl_path}")

    # ---- Save test results as CSV ----
    test_results = results_dict["results"]["test"]
    test_metrics = test_results["metrics"] # Bootstrap results
    test_preds = test_results["predictions"]

    # ---- Save test metrics as JSON ----
    json_path = f"{prefix_path}_test_metrics.json"
    with open(json_path, "w") as f:
        json.dump(test_metrics, f, indent=4)
    print(f"Saved test metrics to: {json_path}")

    # ---- Save test predictions as CSV ----
    df_preds = pd.DataFrame(test_preds)
    csv_path = f"{prefix_path}_test_preds.csv"
    df_preds.to_csv(csv_path, index=False)
    print(f"Saved test predictions to: {csv_path}")

    return {"pkl": pkl_path, "csv": csv_path}



def time_based(_id, config_name='2g_full_presc'):
    # Runs training as default, full features
    map_filenames = dict()
    map_folder = dict()
    counter = 0
    # 24
    nb_times = 24
    # 18 for time starting -14, -7
    nb_times = 18
    # 9*3+8 for time starting -30, -14, -7, 0
    nb_times = 35
    # t0 = [-30, 0, 14]
    # t0 = [-14, -7]
    t0 = [-30, -14, -7, 0]
    tf = [0, 14, 21, 28, 35, 42, 49, 56, 62, 69, 76, 83, 90, 97]


    for t_ini in t0:
        for t_end in tf:
            if t_end <= t_ini:
                continue

            # datapath = f'{config_name}' # to be read {}_X_train.npy
            datapath = f'presc_{config_name}'  # to be read {}_X_train.npy
            # map_folder[counter] = f'time_from_{t_ini}_to_{t_end}/{datapath}'
            # map_filenames[counter] = f'time_from_{t_ini}_to_{t_end}_{datapath}'
            map_folder[counter] = f'flag_time_from_{t_ini}_to_{t_end}/{datapath}'
            map_filenames[counter] = f'flag_time_from_{t_ini}_to_{t_end}_{datapath}'
            counter += 1

    nb_times = counter # 55
    if _id <nb_times:
        # With XGB
        print(_id)
        print(map_filenames[_id])
        final_metrics = train_xgboost_with_optuna(f"{processed_db}/{map_folder[_id]}", n_trials=100, random_state=42, study_name=f'xgb_{map_filenames[_id]}')
        paths = save_results(final_metrics, f"{storage_path}/xgb_{map_filenames[_id]}")
        print("Saved final metrics to: {}".format(paths))

    if _id >=nb_times:
        # With lgb
        nid = _id -nb_times
        print(_id)
        print(map_filenames[nid])

        final_metrics = train_lightgbm_with_optuna(f"{processed_db}/{map_folder[nid]}", n_trials=100, random_state=42, study_name=f'lgb_{map_filenames[nid]}')
        paths = save_results(final_metrics, f"{storage_path}/lgb_{map_filenames[nid]}")
        print("Saved final metrics to: {}".format(paths))


def lr_run(_id, config_name='2g_full_presc'):
    # Runs training as default, full features


    datapath = f'presc_{config_name}'  # to be read {}_X_train.npy
    folder = f'flag_time_from_-30_to_56/{datapath}'
    filename = f'flag_time_from_-30_to_56_{datapath}'


    final_metrics = train_lr_with_optuna(f"{processed_db}/{folder}", n_trials=100, random_state=42, study_name=f'lr_{filename}')
    paths = save_results(final_metrics, f"{storage_path}/lr_{filename}")
    print("Saved final metrics to: {}".format(paths))



def lr_run_easy(_id, config_name='2g_full_all'):
    # Runs training as default, full features


    datapath = f'presc_{config_name}'  # to be read {}_X_train.npy
    folder = f'flag_time_from_-30_to_56/{datapath}'
    filename = f'flag_time_from_-30_to_56_{datapath}'


    final_metrics = train_lr_with_optuna(f"{processed_db}/{config_name}", n_trials=180, random_state=42, study_name=f'easy_lr_{filename}')
    paths = save_results(final_metrics, f"{storage_path}/lr_{filename}")
    print("Saved final metrics to: {}".format(paths))


def time_based_easy(_id, config_name='easy_2g_full_all'):
    # Runs training as default, full features
    map_filenames = dict()
    map_folder = dict()
    counter = 0
    # default t0=-30, tf = 56
    nb_times = counter # 55

    if _id == 0 :
        # With XGB
        final_metrics = train_xgboost_with_optuna(f"{processed_db}/{config_name}", n_trials=300, random_state=42, study_name=f'easy_xgb')
        paths = save_results(final_metrics, f"{storage_path}/xgb_{config_name}")
        print("Saved final metrics to: {}".format(paths))

    if _id == 1:
        # With lgb
        final_metrics = train_lightgbm_with_optuna(f"{processed_db}/{config_name}", n_trials=100, random_state=42, study_name=f'easy_lgb')
        paths = save_results(final_metrics, f"{storage_path}/lgb_{config_name}")
        print("Saved final metrics to: {}".format(paths))


def feat_based(_id, config_name='2g_full_presc'):
    # Runs training as default, full features

    map_filenames = dict()
    map_folder = dict()
    map_perc = dict()
    counter = 0
    # Total 36
    methods = ['variance', 'rfe', 'mi', 'mrmr']
    for method in methods:
        for perc in range(1,10):

            datapath = f'{config_name}' # to be read {}_X_train.npy
            map_folder[counter] = f'{method}_method/{datapath}'
            map_filenames[counter] = f'{method}_{perc}_{datapath}'
            map_perc[counter] = perc
            counter +=1

    # With lgb
    final_metrics = train_lightgbm_with_optuna(f"{processed_db}/{map_folder[_id]}", n_trials=300,
                                               random_state=42, study_name=f'lgb_{map_filenames[_id]}',
                                               percentage=map_perc[_id])
    paths = save_results(final_metrics, f"{storage_path}/lgb_{map_filenames[_id]}")
    print("Saved final metrics to: {}".format(paths))


def default(_id):
    # Runs training as default, full features
    map_filenames = dict()
    counter = 0
    # for label in ['3g','2g','1g']:
    #     for presc_label in ['full', 'filter']:
    #         for t in ['all', 'demo', 'socio', 'presc']:
    for label in ['3g', '2g']:
        for presc_label in ['full']:
            for t in ['all', 'presc']:  # Total: 2x1x2 = 4
                datapath = f"{label}_{presc_label}_{t}"
                map_filenames[counter] = datapath
                counter += 1

    if _id <4:
        # With XGB
        print(_id)
        print(map_filenames[_id])
        final_metrics = train_xgboost_with_optuna(f"{processed_db}/{map_filenames[_id]}", n_trials=4, random_state=42, study_name=f'xgb_{map_filenames[_id]}')
        paths = save_results(final_metrics, f"{storage_path}/xgb_{map_filenames[_id]}")
        print("Saved final metrics to: {}".format(paths))

    if _id >=4:
        # With lgb
        nid = _id -4
        print(_id)
        print(map_filenames[nid])

        final_metrics = train_lightgbm_with_optuna(f"{processed_db}/{map_filenames[nid]}", n_trials=4, random_state=42,
                                                   study_name=f'lgb_{map_filenames[nid]}')
        paths = save_results(final_metrics, f"{storage_path}/lgb_{map_filenames[nid]}")
        print("Saved final metrics to: {}".format(paths))



def main(_id):

    # default(_id)
    # time_based(_id)
    # time_based(_id, config_name='2g_full_all')
    # feat_based(_id, config_name='2g_full_all')

    # time_based_easy(_id, config_name='easy_2g_full_all')

    # lr_run(_id, config_name='2g_full_all')

    lr_run_easy(_id, config_name='easy_2g_full_all')

if __name__ == "__main__":
    _id = sys.argv[1]
    main(int(_id))

"""
Loaded datasets:
  Train: X=(103697, 2835), y=(103697,)
  Dev:   X=(12958, 2835), y=(12958,)
  Test:  X=(12936, 2835), y=(12936,)
"""