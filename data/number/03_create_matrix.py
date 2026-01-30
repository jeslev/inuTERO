# This script creates different numeric matrix for EFEMERIS
# using different information types

import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
import pickle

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


def create_one_period_matrix(df_preg, df_presc):
    # We adapt follow Julie's approach, we create one time periods to characterize drug prescription
    # with an exposure rule per period: a 2 if >=2 prescriptions, 1 if 1, 0 otherwise
    # We also add a teratogene DANGER level

    # ---- Convert Days to SA ----
    df_presc["SA"] = df_presc["DELAI_PRESCRIPTION_SA"] / 7

    def get_period(sa):
        return "T1"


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


def get_top_n_atc_correlations(df_presc, df_preg, top_n=10):
    """
    Calculate correlation between ATC codes and MALFO_MAJEURE for training data.

    Parameters:
    -----------
    df_presc : pd.DataFrame
        Prescription dataframe with columns: NUM_GROSSESSE, atc, DELAI_PRESCRIPTION_SA, TERATOGENE
    df_preg : pd.DataFrame
        Pregnancy dataframe with columns: NUM_GROSSESSE, MALFO_MAJEURE, AGE, ..., split
    top_n : int
        Number of top correlations to return

    Returns:
    --------
    pd.DataFrame
        DataFrame with columns: atc, correlation, abs_correlation
        Sorted by absolute correlation value (descending)
    """

    # Merge dataframes on NUM_GROSSESSE
    df_merged = df_presc.merge(df_preg, on='NUM_GROSSESSE', how='inner')

    # Filter for training set only
    df_train = df_merged[df_merged['split'] == 'train'].copy()

    teratogens_t1 = ["N03AG01",  # Valproate → anomalies du tube neural, facial, cardiaques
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
    "N03AF01"  # Carbamazépine → anomalies du tube neural
    ]

    # Create a binary indicator for each ATC code per pregnancy
    # Group by NUM_GROSSESSE and ATC to get presence of each ATC per pregnancy
    atc_pivot = df_train.groupby(['NUM_GROSSESSE', 'atc']).size().unstack(fill_value=0)
    atc_pivot = (atc_pivot > 0).astype(int)  # Convert to binary

    # Get MALFO_MAJEURE for each pregnancy (drop duplicates)
    malfo = df_train[['NUM_GROSSESSE', 'MALFO_MAJEURE']].drop_duplicates()

    # Merge ATC indicators with MALFO_MAJEURE
    data = atc_pivot.merge(malfo, on='NUM_GROSSESSE', how='inner')

    # Calculate correlation for each ATC code
    correlations = {}
    for atc_code in atc_pivot.columns:
        corr = data[atc_code].corr(data['MALFO_MAJEURE'])
        correlations[atc_code] = corr

    # Create results dataframe
    results = pd.DataFrame([
        {'atc': atc, 'correlation': corr, 'abs_correlation': abs(corr)}
        for atc, corr in correlations.items()
    ])

    # Sort by absolute correlation and get top N
    results = results.sort_values('abs_correlation', ascending=False).head(top_n)


    # 1. select top-N excluding teratogens
    top_n_non_terato = results[~results['atc'].isin(teratogens_t1)].head(top_n)

    # 2. fetch all teratogens present in results (some may be absent in data)
    terato_rows = results[results['atc'].isin(teratogens_t1)]

    # 3. combine (teratogens first or keep original order? → keep sorted order)
    combined = pd.concat([terato_rows, top_n_non_terato], axis=0)

    # 4. drop duplicates while preserving order
    combined = combined.drop_duplicates(subset='atc')

    # 5. reset index
    results = combined.reset_index(drop=True)

    return results


# To filter df_presc to keep only top-N ATC codes:
def filter_top_atc(df_presc, df_preg, top_n=10):
    """
    Filter df_presc to keep only prescriptions with top-N correlated ATC codes.
    """
    top_atc = get_top_n_atc_correlations(df_presc, df_preg, top_n)
    top_atc_codes = top_atc['atc'].tolist()

    df_presc_filtered = df_presc[df_presc['atc'].isin(top_atc_codes)].copy()

    return df_presc_filtered, top_atc, top_atc_codes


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


def save_list_to_text(file_path, data_list):
    """Save a list to a text file (one element per line)."""
    with open(file_path, 'w', encoding='utf-8') as file:
        for item in data_list:
            file.write(f"{item}\n")

def main():


    df_preg = read_csv(os.path.join(processed_db, 'pregnancies.csv'))
    df_preg = df_preg[['NUM_GROSSESSE', 'MALFO_MAJEURE', 'AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT',
                       'ATCD_DIABETE','DENSITE_GEO','FDEP', 'split']].copy()
    numeric_cols = ['AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT', 'ATCD_DIABETE', 'DENSITE_GEO']
    # Convert to numeric (force errors to NaN), then fill with 0, then cast to int
    df_preg[numeric_cols] = df_preg[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)
    df_preg['FDEP'] = df_preg['FDEP'].astype(float).fillna(0).astype(float)

    df_presc = read_csv(os.path.join(processed_db, 'prescriptions.csv'))
    df_presc = df_presc[['NUM_GROSSESSE', 'atc', 'DELAI_PRESCRIPTION_SA', 'TERATOGENE']]

    # for label, function in zip(['3g','2g','1g'], [create_three_period_matrix, create_two_period_matrix, create_one_period_matrix]):
    for label, function in zip(['3g', '2g'],[create_three_period_matrix, create_two_period_matrix]):
        demo_columns = ['AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT', 'ATCD_DIABETE']
        socio_columns = ['DENSITE_GEO', 'FDEP']
        df_presc_filtered, top_correlations, top_atc_codes = filter_top_atc(df_presc, df_preg, top_n=270)
        # Save top ATC codes
        save_list_to_text('/deepia/inutero/efemeris/data/efemeris_text_journal/top_270_atc_correlations.txt',top_atc_codes)
        # continue
        for presc_label, presc_type in zip(['full','filter'],[df_presc, df_presc_filtered]):
            print("CONFIG", label, presc_label)
            # prescription + demo + socio
            final_matrix = function(df_preg, presc_type)
            save_dataframe_as_numpy(final_matrix, 'MALFO_MAJEURE', 'split', f"{processed_db}/{label}_{presc_label}_all")

            # # prescription + demo
            # tmp = final_matrix.copy().drop(columns=socio_columns)
            # save_dataframe_as_numpy(tmp, 'MALFO_MAJEURE', 'split', f"{processed_db}/{label}_{presc_label}_demo")
            #
            # # prescription + socio
            # tmp = final_matrix.copy().drop(columns=demo_columns)
            # save_dataframe_as_numpy(tmp, 'MALFO_MAJEURE', 'split', f"{processed_db}/{label}_{presc_label}_socio")

            # only prescriptions
            #tmp = final_matrix.copy().drop(columns=demo_columns+socio_columns)
            #save_dataframe_as_numpy(tmp, 'MALFO_MAJEURE', 'split', f"{processed_db}/{label}_{presc_label}_presc")




if __name__ == "__main__":
    main()