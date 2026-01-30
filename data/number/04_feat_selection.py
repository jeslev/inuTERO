import pandas as pd
import numpy as np
import os
import pickle
import logging
from pathlib import Path
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from mrmr import mrmr_classif



# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)




def read_csv(path_csv, dtypes=None):
    """Read CSV file with error handling and validation."""
    filepath = Path(path_csv)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    try:
        df = pd.read_csv(
            filepath,
            dtype=dtypes,
            sep= ';',
            encoding='ISO-8859-1',
            decimal=',',
        )
        logger.info(f"Successfully loaded {filepath}: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Error reading {filepath}: {e}")
        raise


def read_npy(filepath):
    """
    Read a .npy file.

    Args:
        filepath: Path to .npy file

    Returns:
        NumPy array
    """
    try:
        data = np.load(filepath)
        print(f"Loaded .npy file: shape {data.shape}, dtype {data.dtype}")
        return data
    except Exception as e:
        print(f"Error loading .npy file: {e}")
        raise


def read_pkl(filepath):
    """
    Read a .pkl file.

    Args:
        filepath: Path to .pkl file

    Returns:
        Unpickled Python object
    """
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        print(f"Loaded .pkl file: type {type(data)}")
        return data
    except Exception as e:
        print(f"Error loading .pkl file: {e}")
        raise


def time_based(source_matrix, prescriptions_path, config_name):

    # Read matrix and feature names
    feature_list_pkl = f"{source_matrix}/{config_name}_feature_names.pkl"
    feature_list = read_pkl(feature_list_pkl)
    # Read prescriptions
    presc_df = read_csv(prescriptions_path)

    t0 = [-30, -14, -7, 0]
    tf = [0, 14, 21, 28, 35, 42, 49, 56, 62, 69, 76, 83, 90, 97]

    t0 = [-30]
    tf = [56]

    # Select criteria
    for t_ini in t0:
        for t_fin in tf:
            if t_fin <= t_ini:
                continue

            # Create folder with label in source_matrix / label
            # label = f'time_from_{t_ini}_to_{t_fin}' # without DANGER_MAX column
            label = f'flag_time_from_{t_ini}_to_{t_fin}'
            output_path = os.path.join(source_matrix, label)
            os.makedirs(output_path, exist_ok = True)

            # Build mapping: feature_name -> teratogene value
            presc_tera_map = dict(zip(presc_df['atc'].str.upper(), presc_df['TERATOGENE']))

            # Filter prescriptions
            filtered_presc = list(set(presc_df[presc_df['DELAI_PRESCRIPTION_SA'].between(t_ini, t_fin)]['atc'].values))
            # filtered_columns = ['AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT', 'ATCD_DIABETE', 'DENSITE_GEO', 'FDEP']

            filtered_columns = []
            for presc in filtered_presc:
                filtered_columns.append(f"EXPO_ORGANO_{presc.upper()}")
                filtered_columns.append(f"EXPO_T1_{presc.upper()}")


            columns_ids = [column_id for column_id, column in enumerate(feature_list)  if column in filtered_columns ]
            columns_names = [column for column_id, column in enumerate(feature_list) if column in filtered_columns ]

            # Write modified file *_X_*.npy and *_feature_names.pkl file
            for split in ['train', 'dev', 'test']:
                matrix_name = f"{source_matrix}/{config_name}_X_{split}.npy"
                label_path = f"{source_matrix}/{config_name}_y_{split}.npy"
                matrix_train = read_npy(matrix_name)
                label_matrix = read_npy(label_path)
                new_matrix = matrix_train[:,columns_ids]
                assert new_matrix.shape[1] == len(columns_names)

                # Computer DANGER_MAX in function of available columns and teratogene information
                danger_column = np.zeros(new_matrix.shape[0])
                for col_idx, col_name in enumerate(columns_names):
                    # Check if it's a prescription feature
                    if col_name.startswith('EXPO_ORGANO_') or col_name.startswith('EXPO_T1_'):
                        # Extract prescription code by removing prefix
                        presc_code = col_name.replace('EXPO_ORGANO_', '').replace('EXPO_T1_', '')
                        if presc_code in presc_tera_map:
                            # Update danger with max teratogene where feature is active
                            mask = new_matrix[:, col_idx] > 0
                            danger_column[mask] = np.maximum(danger_column[mask], presc_tera_map[presc_code])
                # Append DANGER column
                new_matrix = np.concatenate([new_matrix, danger_column.reshape(-1, 1)], axis=1)
                # End

                np.save(os.path.join(output_path, f"presc_{config_name}_X_{split}.npy"), new_matrix)
                np.save(os.path.join(output_path, f"presc_{config_name}_y_{split}.npy"), label_matrix)

            with open(os.path.join(output_path, f"presc_{config_name}_feature_names.pkl") , 'wb') as f:
                columns_names.append('DANGER_MAX')
                pickle.dump(columns_names, f)

            print("Saved matrices in", os.path.join(output_path, f"{config_name}_X_*.npy"))



def chi_method(source_matrix, config_name):
    # Read matrix and feature names
    feature_list_pkl = f"{source_matrix}/{config_name}_feature_names.pkl"
    feature_list = read_pkl(feature_list_pkl)
    label = 'chi_method'

    output_path = os.path.join(source_matrix, label)
    os.makedirs(output_path, exist_ok=True)

    # Read training data
    train_matrix_name = f"{source_matrix}/{config_name}_X_train.npy"
    train_label_path = f"{source_matrix}/{config_name}_y_train.npy"
    train_matrix_train = read_npy(train_matrix_name)
    train_label_matrix = read_npy(train_label_path)

    # Apply chi2 feature selection to get scores for all features
    # Note: Chi2 requires non-negative features
    chi2_scores, p_values = chi2(train_matrix_train, train_label_matrix)

    # Get feature indices sorted by chi2 score (descending)
    sorted_indices = np.argsort(chi2_scores)[::-1]


    # Write version augmenting 10% each time
    for i in range(1,10):

        # Select top i*10% features
        percentage = i * 10
        n_features_to_select = int(len(feature_list) * percentage / 100)
        n_features_to_select = max(1, n_features_to_select)  # Ensure at least 1 feature

        # Get the top features indices and names
        columns_ids = sorted_indices[:n_features_to_select]
        columns_ids = np.sort(columns_ids)  # Sort to maintain original order
        columns_names = [feature_list[idx] for idx in columns_ids]

        # Write modified file *_X_*.npy and *_feature_names.pkl file
        for split in ['train', 'dev', 'test']:
            matrix_name = f"{source_matrix}/{config_name}_X_{split}.npy"
            label_path = f"{source_matrix}/{config_name}_y_{split}.npy"
            matrix_train = read_npy(matrix_name)
            label_matrix = read_npy(label_path)

            new_matrix = matrix_train[:, columns_ids]
            assert new_matrix.shape[1] == len(columns_names)

            np.save(os.path.join(output_path, f"{config_name}_X_{split}_{i}.npy"), new_matrix)
            np.save(os.path.join(output_path, f"{config_name}_y_{split}_{i}.npy"), label_matrix)

        with open(os.path.join(output_path, f"{config_name}_feature_names_{i}.pkl"), 'wb') as f:
            pickle.dump(columns_names, f)
        print(f"Saved {percentage}% of features ({n_features_to_select} features)")


def threshold_method(source_matrix, config_name):
    # Read matrix and feature names
    feature_list_pkl = f"{source_matrix}/{config_name}_feature_names.pkl"
    feature_list = read_pkl(feature_list_pkl)
    label = 'variance_method'

    output_path = os.path.join(source_matrix, label)
    os.makedirs(output_path, exist_ok=True)

    # Read training data
    train_matrix_name = f"{source_matrix}/{config_name}_X_train.npy"
    train_label_path = f"{source_matrix}/{config_name}_y_train.npy"
    train_matrix_train = read_npy(train_matrix_name)
    train_label_matrix = read_npy(train_label_path)

    # Calculate variance for all features
    variances = np.var(train_matrix_train, axis=0)
    # Get feature indices sorted by variance (descending)
    sorted_indices = np.argsort(variances)[::-1]

    # Write version augmenting 10% each time
    for i in range(1, 10):

        # Select top i*10% features
        percentage = i * 10
        n_features_to_select = int(len(feature_list) * percentage / 100)
        n_features_to_select = max(1, n_features_to_select)  # Ensure at least 1 feature

        # Get the top features indices and names
        columns_ids = sorted_indices[:n_features_to_select]
        columns_ids = np.sort(columns_ids)  # Sort to maintain original order
        columns_names = [feature_list[idx] for idx in columns_ids]

        # Write modified file *_X_*.npy and *_feature_names.pkl file
        for split in ['train', 'dev', 'test']:
            matrix_name = f"{source_matrix}/{config_name}_X_{split}.npy"
            label_path = f"{source_matrix}/{config_name}_y_{split}.npy"
            matrix_train = read_npy(matrix_name)
            label_matrix = read_npy(label_path)

            new_matrix = matrix_train[:, columns_ids]
            assert new_matrix.shape[1] == len(columns_names)

            np.save(os.path.join(output_path, f"{config_name}_X_{split}_{i}.npy"), new_matrix)
            np.save(os.path.join(output_path, f"{config_name}_y_{split}_{i}.npy"), label_matrix)

        with open(os.path.join(output_path, f"{config_name}_feature_names_{i}.pkl"), 'wb') as f:
            pickle.dump(columns_names, f)
        print(f"Saved {percentage}% of features ({n_features_to_select} features)")


def rfe_method(source_matrix, config_name):
    # Read matrix and feature names
    feature_list_pkl = f"{source_matrix}/{config_name}_feature_names.pkl"
    feature_list = read_pkl(feature_list_pkl)
    label = 'rfe_method'

    output_path = os.path.join(source_matrix, label)
    os.makedirs(output_path, exist_ok=True)

    # Read training data
    train_matrix_name = f"{source_matrix}/{config_name}_X_train.npy"
    train_label_path = f"{source_matrix}/{config_name}_y_train.npy"
    train_matrix_train = read_npy(train_matrix_name)
    train_label_matrix = read_npy(train_label_path)

    # Use Logistic Regression as stimator
    estimator = LogisticRegression(max_iter=1000, random_state=42)

    # Write version augmenting 10% each time
    for i in range(1, 10):

        # Select top i*10% features
        percentage = i * 10
        n_features_to_select = int(len(feature_list) * percentage / 100)
        n_features_to_select = max(1, n_features_to_select)  # Ensure at least 1 feature

        print(f"Running RFE for {percentage}% of features ({n_features_to_select} features)...")
        # Apply RFE for this specific number of features
        rfe = RFE(estimator=estimator, n_features_to_select=n_features_to_select, step=0.1)
        rfe.fit(train_matrix_train, train_label_matrix)

        # Get selected feature indices
        columns_ids = np.where(rfe.support_)[0]
        columns_names = [feature_list[idx] for idx in columns_ids]

        # Write modified file *_X_*.npy and *_feature_names.pkl file
        for split in ['train', 'dev', 'test']:
            matrix_name = f"{source_matrix}/{config_name}_X_{split}.npy"
            label_path = f"{source_matrix}/{config_name}_y_{split}.npy"
            matrix_train = read_npy(matrix_name)
            label_matrix = read_npy(label_path)

            new_matrix = matrix_train[:, columns_ids]
            assert new_matrix.shape[1] == len(columns_names)

            np.save(os.path.join(output_path, f"{config_name}_X_{split}_{i}.npy"), new_matrix)
            np.save(os.path.join(output_path, f"{config_name}_y_{split}_{i}.npy"), label_matrix)

        with open(os.path.join(output_path, f"{config_name}_feature_names_{i}.pkl"), 'wb') as f:
            pickle.dump(columns_names, f)
        print(f"Saved {percentage}% of features ({n_features_to_select} features)")


def mrmr_method(source_matrix, config_name):
    # Read matrix and feature names
    feature_list_pkl = f"{source_matrix}/{config_name}_feature_names.pkl"
    feature_list = read_pkl(feature_list_pkl)
    label = 'mrmr_method'

    output_path = os.path.join(source_matrix, label)
    os.makedirs(output_path, exist_ok=True)

    # Read training data
    train_matrix_name = f"{source_matrix}/{config_name}_X_train.npy"
    train_label_path = f"{source_matrix}/{config_name}_y_train.npy"
    train_matrix_train = read_npy(train_matrix_name)
    train_label_matrix = read_npy(train_label_path)

    df_train = pd.DataFrame(train_matrix_train, columns=feature_list)
    y_train = pd.Series(train_label_matrix)

    # Apply MRMR to get ranked features
    # K parameter should be set to total number of features to get complete ranking
    print("Running MRMR feature selection...")
    selected_features = mrmr_classif(X=df_train, y=y_train, K=len(feature_list))

    # Get feature indices in the order of MRMR ranking
    sorted_indices = [feature_list.index(feat) for feat in selected_features]

    # Write version augmenting 10% each time
    for i in range(1, 10):

        # Select top i*10% features
        percentage = i * 10
        n_features_to_select = int(len(feature_list) * percentage / 100)
        n_features_to_select = max(1, n_features_to_select)  # Ensure at least 1 feature

        # Get the top features indices and names
        columns_ids = sorted_indices[:n_features_to_select]
        columns_ids_sorted = np.sort(columns_ids)  # Sort to maintain original order
        columns_names = [feature_list[idx] for idx in columns_ids_sorted]

        # Write modified file *_X_*.npy and *_feature_names.pkl file
        for split in ['train', 'dev', 'test']:
            matrix_name = f"{source_matrix}/{config_name}_X_{split}.npy"
            label_path = f"{source_matrix}/{config_name}_y_{split}.npy"
            matrix_train = read_npy(matrix_name)
            label_matrix = read_npy(label_path)

            new_matrix = matrix_train[:, columns_ids]
            assert new_matrix.shape[1] == len(columns_names)

            np.save(os.path.join(output_path, f"{config_name}_X_{split}_{i}.npy"), new_matrix)
            np.save(os.path.join(output_path, f"{config_name}_y_{split}_{i}.npy"), label_matrix)

        with open(os.path.join(output_path, f"{config_name}_feature_names_{i}.pkl"), 'wb') as f:
            pickle.dump(columns_names, f)
        print(f"Saved {percentage}% of features ({n_features_to_select} features)")


def mi_method(source_matrix, config_name):
    # Read matrix and feature names
    feature_list_pkl = f"{source_matrix}/{config_name}_feature_names.pkl"
    feature_list = read_pkl(feature_list_pkl)
    label = 'mi_method'

    output_path = os.path.join(source_matrix, label)
    os.makedirs(output_path, exist_ok=True)

    # Read training data
    train_matrix_name = f"{source_matrix}/{config_name}_X_train.npy"
    train_label_path = f"{source_matrix}/{config_name}_y_train.npy"
    train_matrix_train = read_npy(train_matrix_name)
    train_label_matrix = read_npy(train_label_path)

    # Calculate mutual information scores
    mi_scores = mutual_info_classif(train_matrix_train, train_label_matrix, random_state=42)
    # Get feature indices sorted by MI score (descending)
    sorted_indices = np.argsort(mi_scores)[::-1]

    # Write version augmenting 10% each time
    for i in range(1, 10):

        # Select top i*10% features
        percentage = i * 10
        n_features_to_select = int(len(feature_list) * percentage / 100)
        n_features_to_select = max(1, n_features_to_select)  # Ensure at least 1 feature

        # Get the top features indices and names
        columns_ids = sorted_indices[:n_features_to_select]
        columns_ids = np.sort(columns_ids)  # Sort to maintain original order
        columns_names = [feature_list[idx] for idx in columns_ids]

        # Write modified file *_X_*.npy and *_feature_names.pkl file
        for split in ['train', 'dev', 'test']:
            matrix_name = f"{source_matrix}/{config_name}_X_{split}.npy"
            label_path = f"{source_matrix}/{config_name}_y_{split}.npy"
            matrix_train = read_npy(matrix_name)
            label_matrix = read_npy(label_path)

            new_matrix = matrix_train[:, columns_ids]
            assert new_matrix.shape[1] == len(columns_names)

            np.save(os.path.join(output_path, f"{config_name}_X_{split}_{i}.npy"), new_matrix)
            np.save(os.path.join(output_path, f"{config_name}_y_{split}_{i}.npy"), label_matrix)

        with open(os.path.join(output_path, f"{config_name}_feature_names_{i}.pkl"), 'wb') as f:
            pickle.dump(columns_names, f)
        print(f"Saved {percentage}% of features ({n_features_to_select} features)")


def xgb_method(source_matrix, config_name):
    pass


def rf_method(source_matrix, config_name):
    pass


def lgb_method(source_matrix, config_name):
    pass


def main():
    source_matrix = '/deepia/inutero/efemeris/data/efemeris_journal'
    prescriptions_path = '/deepia/inutero/efemeris/data/efemeris_journal/prescriptions.csv'
    # config_name = '2g_full_presc'
    # config_name = '2g_full_presc' # change filtered columns in time_based function
    config_name = '2g_full_all'
    time_based(source_matrix, prescriptions_path, config_name)

    # chi_method(source_matrix, config_name)
    # threshold_method(source_matrix, config_name)
    # rfe_method(source_matrix, config_name)
    # mrmr_method(source_matrix, config_name)
    # mi_method(source_matrix, config_name)
    # xgb_method(source_matrix, config_name)
    # rf_method(source_matrix, config_name)
    # lgb_method(source_matrix, config_name)

if __name__ == "__main__":
    main()