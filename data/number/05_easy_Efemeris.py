# This script creates a variant of EFEMERIS with a more balanced class distribution
# We aim to 20/80 distribution


import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
import pickle
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler

# from model.evaluate_results import df_results

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

processed_db: str = '/deepia/inutero/efemeris/data/efemeris_journal'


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



def write_csv(df, path_csv):
    """Write DataFrame to CSV file with error handling."""
    filepath = Path(path_csv)
    try:
        df.to_csv(
            filepath,
            sep=';',
            encoding='ISO-8859-1',
            decimal=',',
            index=False
        )
        logger.info(f"Successfully saved DataFrame to {filepath}")
    except Exception as e:
        logger.error(f"Error writing to {filepath}: {e}")
        raise

def create_three_period_matrix(df_preg, df_presc):
    # We follow Julie's approach, we create three time periods to characterize drug prescription
    # with an exposure rule per period: a 2 if >=2 prescriptions, 1 if 1, 0 otherwise
    # We also add a teratogene DANGER level

    # ---- Convert Days to SA ----
    df_presc["SA"] = df_presc["DELAI_PRESCRIPTION_SA"] / 7


    def get_period(sa):
        if -12 <= sa < 2:
            return "PRE"
        elif 2 <= sa <= 8:
            return "ORGANO"
        elif 8 < sa < 14:
            return "T1"
        else:
            return None

    df_presc["PERIOD"] = df_presc["SA"].apply(get_period)
    df_presc = df_presc.dropna(subset=["PERIOD"])
    # ---- Compute Exposure Count ----
    exposure = (
        df_presc.groupby(["NUM_GROSSESSE", "atc", "PERIOD"])
        .size()
        .reset_index(name="count")
    )
    exposure["exposure"] = exposure["count"].apply(lambda x: 2 if x >= 2 else 1)

    # ---- Pivot into Wide Format ----
    exposure_wide = exposure.pivot_table(
        index="NUM_GROSSESSE",
        columns=["atc", "PERIOD"],
        values="exposure",
        fill_value=0
    )

    # Flatten MultiIndex column names → EXPO_PRE_ATC_XYZ
    exposure_wide.columns = [
        f"EXPO_{period}_{atc.upper()}" for atc, period in exposure_wide.columns
    ]

    exposure_wide = exposure_wide.reset_index()
    danger = (
        df_presc.groupby("NUM_GROSSESSE")["TERATOGENE"]
        .max()
        .reset_index()
        .rename(columns={"TERATOGENE": "DANGER_MAX"})
    )

    df_final = df_preg.merge(exposure_wide, on="NUM_GROSSESSE", how="left")
    df_final = df_final.merge(danger, on="NUM_GROSSESSE", how="left")

    exposure_cols = [col for col in df_final.columns if col.startswith("EXPO_")]
    df_final[exposure_cols] = df_final[exposure_cols].fillna(0)

    df_final["DANGER_MAX"] = df_final["DANGER_MAX"].fillna(0)
    print("Matrix shape", df_final.shape)
    print(df_final.head())

    return df_final



def create_two_period_matrix(df_preg, df_presc):
    # We adapt follow Julie's approach, we create two time periods to characterize drug prescription
    # with an exposure rule per period: a 2 if >=2 prescriptions, 1 if 1, 0 otherwise
    # We also add a teratogene DANGER level

    # ---- Convert Days to SA ----
    df_presc["SA"] = df_presc["DELAI_PRESCRIPTION_SA"] / 7

    def get_period(sa):
        if -12 <= sa <= 8:
            return "ORGANO"
        elif 8 < sa < 14:
            return "T1"
        else:
            return None

    df_presc["PERIOD"] = df_presc["SA"].apply(get_period)
    df_presc = df_presc.dropna(subset=["PERIOD"])

    # ---- Compute Exposure Count ----
    exposure = (
        df_presc.groupby(["NUM_GROSSESSE", "atc", "PERIOD"])
        .size()
        .reset_index(name="count")
    )
    exposure["exposure"] = exposure["count"].apply(lambda x: 2 if x >= 2 else x)

    # ---- Pivot into Wide Format ----
    exposure_wide = exposure.pivot_table(
        index="NUM_GROSSESSE",
        columns=["atc", "PERIOD"],
        values="exposure",
        fill_value=0
    )

    # Flatten MultiIndex column names → EXPO_PRE_ATC_XYZ
    exposure_wide.columns = [
        f"EXPO_{period}_{atc.upper()}" for atc, period in exposure_wide.columns
    ]

    exposure_wide = exposure_wide.reset_index()
    danger = (
        df_presc.groupby("NUM_GROSSESSE")["TERATOGENE"]
        .max()
        .reset_index()
        .rename(columns={"TERATOGENE": "DANGER_MAX"})
    )

    df_final = df_preg.merge(exposure_wide, on="NUM_GROSSESSE", how="left")
    df_final = df_final.merge(danger, on="NUM_GROSSESSE", how="left")

    exposure_cols = [col for col in df_final.columns if col.startswith("EXPO_")]
    df_final[exposure_cols] = df_final[exposure_cols].fillna(0)

    df_final["DANGER_MAX"] = df_final["DANGER_MAX"].fillna(0)
    print("Matrix shape", df_final.shape)
    print(df_final.head())

    return df_final


def create_easy_cohort_old():
    """ In this version, we selected negative cases as the most correlated with a
    positive malformation case. However, after discussion with Christine, we opted to a
    random-based downsampling approach for the EFEMERIS ligh version.

    The main reason is that providing the hard negative cases, the model will rely in other
    information rather than prescription to justify a positive case of malformation"""


    df_preg = read_csv(os.path.join(processed_db, 'pregnancies.csv'))
    df_preg_orig = read_csv(os.path.join(processed_db, 'pregnancies.csv'))
    df_preg = df_preg[['NUM_GROSSESSE', 'MALFO_MAJEURE', 'AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT',
                       'ATCD_DIABETE','DENSITE_GEO','FDEP', 'split']].copy()
    numeric_cols = ['AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT', 'ATCD_DIABETE', 'DENSITE_GEO']
    # Convert to numeric (force errors to NaN), then fill with 0, then cast to int
    df_preg[numeric_cols] = df_preg[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)
    df_preg['FDEP'] = df_preg['FDEP'].astype(float).fillna(0).astype(float)

    df_presc = read_csv(os.path.join(processed_db, 'prescriptions.csv'))
    df_presc = df_presc[['NUM_GROSSESSE', 'atc', 'DELAI_PRESCRIPTION_SA', 'TERATOGENE']]

    # Approach 1: When chossing all prescriptions related to positive cases, the dataset does not change a lot
    # Approach 2: Use only known teratogen drugs, remove cases that does not use them.

    # From Julie's code
    teratogenes_T1 = [
        "N03AG01",  # Valproate → anomalies du tube neural, facial, cardiaques
        "D10BA01",  # Isotrétinoïne → malformations crâniofaciales, cardiaques
        "D05BB02",  # Acitrétine → tératogène majeur (structurel)
        "L01BA01",  # Méthotrexate → anomalies faciales, crâniennes
        "L01AA01",  # Cyclophosphamide → anomalies diverses (cardiaques, faciales)
        "L04AX02",  # Mycophénolate mofétil → anomalies cranio-faciales, fente palatine
        "L04AX04",  # Thalidomide → focomélie, déformations sévères
        "L04AA13",  # Leflunomide → anomalies structurelles multiples
        "B01AA03",  # Warfarine → embryopathie de warfarine
        "N05AN01",  # Lithium → anomalies cardiaques (canal atrioventriculaire)
        "N03AB02",  # Phénytoïne → syndrome fœtal hydantoïne
        "N03AF01",  # Carbamazépine → anomalies du tube neural
        # List from lecrat
        'M04AA01',
        'J02AC01',
        'N03AX11',
        'V03AX',
        'B01AA12',
        'H03BB01',
        'B01AA07',
        'N03AA02',
        'G03BA03',
        'G02AD',
        'L04AA06',
        'QG03EB',
        'L04AX03',
        'J01EE01',
        'J01EE01'
    ]



    # Using only teratogenes create a new dataset with size 2k with 3% of positive cases.

    # Adding correlation
    profile_train = df_preg
    prescription_train = df_presc

    # === TESTS CHI2 POUR SÉLECTION DES PRINCIPES ACTIFS ===
    # Créer une table d'exposition binaire par principe actif
    principes_actifs_train = prescription_train['atc'].dropna().unique()
    print(len(principes_actifs_train), "principes actifs filtrés")


    # Créer un mapping ID -> exposition pour tous les principes actifs en une seule passe
    exposure_dict = {}
    for pa in principes_actifs_train:
        exposed_ids = prescription_train[prescription_train['atc'] == pa]['NUM_GROSSESSE'].unique()
        exposure_dict[pa] = set(exposed_ids)

    # Créer toutes les variables d'exposition en une fois
    exposure_matrix = pd.DataFrame({
        pa: profile_train['NUM_GROSSESSE'].isin(ids).astype(int)
        for pa, ids in exposure_dict.items()
    }, index=profile_train.index)

    # Calculer les tests chi2 vectorisés
    chi2_results = []
    malfo_train = profile_train['MALFO_MAJEURE'].values

    for pa in principes_actifs_train:
        exposed = exposure_matrix[pa].values

        # Créer la table de contingence manuellement (plus rapide)
        exposed_malfo = np.sum((exposed == 1) & (malfo_train == 1))
        exposed_no_malfo = np.sum((exposed == 1) & (malfo_train == 0))
        not_exposed_malfo = np.sum((exposed == 0) & (malfo_train == 1))
        not_exposed_no_malfo = np.sum((exposed == 0) & (malfo_train == 0))

        contingency = np.array([[not_exposed_no_malfo, not_exposed_malfo],
                                [exposed_no_malfo, exposed_malfo]])

        if np.all(contingency.sum(axis=1) > 0) and np.all(contingency.sum(axis=0) > 0):
            try:
                chi2, p_value, dof, expected = chi2_contingency(contingency)
                chi2_results.append({
                    'principe_actif': pa,
                    'chi2': chi2,
                    'p_value': p_value,
                })
            except Exception as e:
                print(f"Erreur pour {pa}: {e}")

    chi2_df = pd.DataFrame(chi2_results)

    chi2_df = chi2_df.sort_values('p_value')
    chi2_df_atc = chi2_df['principe_actif'].values

    # i=14
    # for i in range(0,20):
    #     print(i)
    #     filtered_atc = list(set(teratogenes_T1).union(set(chi2_df_atc[:i+1])))
    #
    #     filtered_presc = df_presc[df_presc['atc'].isin(filtered_atc)]
    #     df_case_rx = filtered_presc.merge(df_preg[["NUM_GROSSESSE", 'MALFO_MAJEURE']], on="NUM_GROSSESSE", how="inner")
    #     print(df_case_rx['MALFO_MAJEURE'].value_counts(normalize=False))

    filtered_atc = list(set(teratogenes_T1).union(set(chi2_df_atc[:15])))
    filtered_presc_ids = df_presc[df_presc['atc'].isin(filtered_atc)].NUM_GROSSESSE.values
    df_cases = df_preg[ (df_preg["MALFO_MAJEURE"] == 1) | (df_preg["NUM_GROSSESSE"].isin(filtered_presc_ids)) ]

    print(df_cases['MALFO_MAJEURE'].value_counts(normalize=True))
    #MALFO_MAJEURE
    #0    0.709447
    #1    0.290553


    # Create splits
    # Split into train (60%) and temp (20%) with stratification
    train, temp = train_test_split(
        df_cases,
        test_size=0.4,
        stratify=df_cases['MALFO_MAJEURE'],
        random_state=42
    )

    # Split temp into dev (50% of temp) and test (50% of temp) with stratification
    dev, test = train_test_split(
        temp,
        test_size=0.5,
        stratify=temp['MALFO_MAJEURE'],
        random_state=42
    )

    final_dfs = []
    for split, tmp_df in zip(['train', 'dev', 'test'],[train, dev, test]):
        tmp = df_preg_orig[df_preg['NUM_GROSSESSE'].isin(tmp_df['NUM_GROSSESSE'].values)]
        tmp['split'] = split
        final_dfs.append(tmp)

    df_combined = pd.concat(final_dfs, ignore_index=True)
    write_csv(df_combined, '/deepia/inutero/efemeris/data/efemeris_journal/pregnancies_easy.csv')


def create_easy_cohort():
    # Random downsampling of the negative cases


    df_preg = read_csv(os.path.join(processed_db, 'pregnancies.csv'))

    df_presc = read_csv(os.path.join(processed_db, 'prescriptions.csv'))
    df_presc = df_presc[['NUM_GROSSESSE', 'atc', 'DELAI_PRESCRIPTION_SA', 'TERATOGENE']]

    # Filter only pregnancies with prescription in target range
    df_presc = df_presc[df_presc['DELAI_PRESCRIPTION_SA'].between(-30, 98)]
    valid_pregnancies = set(df_presc.NUM_GROSSESSE.values)
    df_preg = df_preg[df_preg['NUM_GROSSESSE'].isin(valid_pregnancies)]

    print("MALFORMATION RATE", df_preg['MALFO_MAJEURE'].value_counts(normalize=True))
    undersample = RandomUnderSampler(sampling_strategy=0.25, random_state=42)

    X = df_preg.drop('MALFO_MAJEURE', axis=1)  # Features
    y = df_preg['MALFO_MAJEURE']  # Target

    X_resampled, y_resampled = undersample.fit_resample(X, y)
    df_preg = pd.DataFrame(X_resampled, columns=X.columns)
    df_preg['MALFO_MAJEURE'] = y_resampled
    undersampled_ids = set(df_preg.NUM_GROSSESSE.values)
    print("MALFORMATION RATE", df_preg['MALFO_MAJEURE'].value_counts(normalize=True))

    filtered_presc = df_presc[df_presc['NUM_GROSSESSE'].isin(undersampled_ids)]

    # Create splits
    # Split into train (60%) and temp (20%) with stratification
    train, temp = train_test_split(
        df_preg,
        test_size=0.4,
        stratify=df_preg['MALFO_MAJEURE'],
        random_state=42
    )

    # Split temp into dev (50% of temp) and test (50% of temp) with stratification
    dev, test = train_test_split(
        temp,
        test_size=0.5,
        stratify=temp['MALFO_MAJEURE'],
        random_state=42
    )

    final_dfs = []
    for split, tmp_df in zip(['train', 'dev', 'test'], [train, dev, test]):
        tmp = df_preg[df_preg['NUM_GROSSESSE'].isin(tmp_df['NUM_GROSSESSE'].values)]
        tmp['split'] = split
        final_dfs.append(tmp)

    df_combined = pd.concat(final_dfs, ignore_index=True)
    write_csv(df_combined, '/deepia/inutero/efemeris/data/efemeris_journal/pregnancies_easy.csv')


def save_dataframe_as_numpy(df, target_col, split_col, save_path):
    """
    Save dataframe as numpy matrices split by train/dev/test.
    Preserves int types for all columns except FDEP (float).
    """

    # Split data
    train_mask = df[split_col] == 'train'
    dev_mask = df[split_col] == 'dev'
    test_mask = df[split_col] == 'test'

    # Drop unnecessary columns
    df = df.drop(columns=['NUM_GROSSESSE', split_col])

    # Separate target
    df_y = df[target_col]
    df_X = df.drop(columns=[target_col])

    # Convert dtypes: int for all except FDEP
    for col in df_X.columns:
        if col == 'FDEP':
            df_X[col] = df_X[col].astype(np.float32)  # or float64 if needed
        else:
            # Convert to int, handling any NaNs first
            if df_X[col].isna().any():
                print(f"Warning: Column {col} has NaN values, filling with 0")
                df_X[col] = df_X[col].fillna(0)
            df_X[col] = df_X[col].astype(np.int32)

    # Extract features and target
    X_train = df_X.loc[train_mask].values
    y_train = df_y.loc[train_mask].values.astype(np.int32)

    X_dev = df_X.loc[dev_mask].values
    y_dev = df_y.loc[dev_mask].values.astype(np.int32)

    X_test = df_X.loc[test_mask].values
    y_test = df_y.loc[test_mask].values.astype(np.int32)

    # Save as numpy arrays
    np.save(f'{save_path}_X_train.npy', X_train)
    np.save(f'{save_path}_y_train.npy', y_train)
    np.save(f'{save_path}_X_dev.npy', X_dev)
    np.save(f'{save_path}_y_dev.npy', y_dev)
    np.save(f'{save_path}_X_test.npy', X_test)
    np.save(f'{save_path}_y_test.npy', y_test)

    # Save feature names for reference
    with open(f'{save_path}_feature_names.pkl', 'wb') as f:
        pickle.dump(df_X.columns.tolist(), f)

    print(f"Saved datasets:")
    print(f"  Train: X={X_train.shape} ({X_train.dtype}), y={y_train.shape} ({y_train.dtype})")
    print(f"  Dev:   X={X_dev.shape} ({X_dev.dtype}), y={y_dev.shape} ({y_dev.dtype})")
    print(f"  Test:  X={X_test.shape} ({X_test.dtype}), y={y_test.shape} ({y_test.dtype})")

    return {
        'train': (X_train.shape, y_train.shape),
        'dev': (X_dev.shape, y_dev.shape),
        'test': (X_test.shape, y_test.shape)
    }


def create_matrix():
    # Following 03_create_matrix.py script
    df_preg = read_csv(os.path.join(processed_db, 'pregnancies_easy.csv'))
    # breakpoint()
    df_preg = df_preg[['NUM_GROSSESSE', 'MALFO_MAJEURE', 'AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT',
                       'ATCD_DIABETE', 'DENSITE_GEO', 'FDEP', 'split']].copy()
    numeric_cols = ['AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT', 'ATCD_DIABETE', 'DENSITE_GEO']
    # Convert to numeric (force errors to NaN), then fill with 0, then cast to int
    df_preg[numeric_cols] = df_preg[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)
    df_preg['FDEP'] = df_preg['FDEP'].astype(float).fillna(0).astype(float)

    df_presc = read_csv(os.path.join(processed_db, 'prescriptions.csv'))
    df_presc = df_presc[df_presc['NUM_GROSSESSE'].isin(set(df_preg['NUM_GROSSESSE'].values))]
    df_presc = df_presc[['NUM_GROSSESSE', 'atc', 'DELAI_PRESCRIPTION_SA', 'TERATOGENE']]

    # for label, function in zip(['3g','2g','1g'], [create_three_period_matrix, create_two_period_matrix, create_one_period_matrix]):
    for label, function in zip(['3g', '2g'], [create_three_period_matrix, create_two_period_matrix]):
        demo_columns = ['AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT', 'ATCD_DIABETE']
        socio_columns = ['DENSITE_GEO', 'FDEP']
        # continue
        for presc_label, presc_type in zip(['full'], [df_presc]):
            print("CONFIG", label, presc_label)
            # prescription + demo + socio
            final_matrix = function(df_preg, presc_type)
            save_dataframe_as_numpy(final_matrix, 'MALFO_MAJEURE', 'split', f"{processed_db}/easy_{label}_{presc_label}_all")

            # only prescriptions
            tmp = final_matrix.copy().drop(columns=demo_columns + socio_columns)
            save_dataframe_as_numpy(tmp, 'MALFO_MAJEURE', 'split', f"{processed_db}/easy_{label}_{presc_label}_presc")


if __name__ == "__main__":
    create_easy_cohort()
    create_matrix()