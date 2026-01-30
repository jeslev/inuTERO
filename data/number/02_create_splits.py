# This script process EFEMERIS following 01_explore_tables.py
# Then create train/dev/test tags, keeping previous splitted version from V1 experiments

# The final cohorts are (for -14 to 97 days):
# Split with 2519 (2.4765275524750527%) samples found.
# Split with 315 (2.4803149606299213%) samples found.
# Split with 316 (2.491720548809336%) samples found.

# The final cohorts are (for -30 to 97 days):
# Split with 2570 (2.4783744949227073%) samples found.
# Split with 324 (2.5003858620157433%) samples found.
# Split with 323 (2.4969078540507113%) samples found.


import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import Counter
import yaml
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

root_db: str = '/deepia/inutero/efemeris/data/EFEMERIS IRIT'
base_splits: str = '/deepia/inutero/efemeris/data/efemeris_text/all/en_random_{}/txt_presc_t1.csv'
processed_db: str = '/deepia/inutero/efemeris/data/efemeris_journal'
teratogene_flag: str = '/deepia/inutero/efemeris/data/unique_pa_atclib_for_translation.csv'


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


def write_csv(df, path_csv, create_dirs=True, include_index=False):
    """Write DataFrame to CSV file with error handling and validation.

    Args:
        df: DataFrame to write
        path_csv: Path to output CSV file
        create_dirs: Whether to create parent directories if they don't exist
        include_index: Whether to include the DataFrame index in the output
    """
    filepath = Path(path_csv)

    # Create parent directories if they don't exist
    if create_dirs and not filepath.parent.exists():
        filepath.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {filepath.parent}")

    try:
        df.to_csv(
            filepath,
            sep=';',
            encoding='ISO-8859-1',
            decimal=',',
            index=include_index
        )
        logger.info(f"Successfully saved {filepath}: {df.shape}")
    except Exception as e:
        logger.error(f"Error writing {filepath}: {e}")
        raise

def preprocessing():
    # Read main table
    main_dtypes = {
        'GROSSESSE_MULTIPLE': 'Int64', 'SEXE': str, 'AGE': 'Int64', 'ALD': 'Int64',
        'ECHO': 'Int64', 'HOSPIT': 'Int64', 'CAT_AGE': str, 'MALFO_MAJEURE': 'Int64',
        'ALCOOL': 'Int64', 'TABAC': 'Int64', 'ATCD_DIABETE': 'Int64', 'DIAB_GESTA': 'Int64',
        'GESTITE': 'Int64', 'HTA_TOT': 'Int64', 'DIABETE_PRESC': 'Int64',
        'ID': 'Int64', 'NUM_MERE': 'Int64', 'NUM_GROSSESSE': str
    }


    main_csv = os.path.join(root_db, 'issue.csv')
    main_df = read_csv(main_csv, main_dtypes)
    print(f"Reading Issue.csv file with shape: {main_df.shape}")

    main_df = main_df[main_df['GROSSESSE_MULTIPLE'] == 0].drop(columns=['GROSSESSE_MULTIPLE'])
    ## Select only concerning columns
    SELECTED_COLUMNS = [
        'GROSSESSE_MULTIPLE', 'SEXE', 'AGE', 'ALD', 'DATE_LMP', 'DEB_GROSSESSEBIS',
        'DEB_GROSSESSE', 'ECHO', 'HOSPIT', 'CAT_AGE', 'MALFO_MAJEURE', 'ALCOOL',
        'TABAC', 'ATCD_DIABETE', 'DIAB_GESTA', 'GESTITE', 'HTA_TOT', 'DIABETE_PRESC'
    ]
    ALIGNMENT_COLUMNS = ['ID', 'NUM_MERE', 'NUM_GROSSESSE']
    main_df['ALCOOL'] = main_df['ALCOOL'].fillna(0)
    main_df['TABAC'] = main_df['TABAC'].fillna(0)
    ## Select columns
    columns_to_select = SELECTED_COLUMNS + ALIGNMENT_COLUMNS
    available_columns = [col for col in columns_to_select if col in main_df.columns]
    main_df = main_df[available_columns]
    print(f"Removed multiple pregnancy cases. Shape: {main_df.shape}")

    # Read Prescription table
    prescription_csv = os.path.join(root_db, 'prescription.csv')
    prescription_dtypes = {
        'NUM_GROSSESSE': str, 'DATE_DEL': str, 'DELAI_PRESCRIPTION_SA': 'Int64',
        'PRESC_GROSSESSE_SA': 'Int64', 'TRIM_PRESCRIPTION_SA': 'Int64',
        'NOM': str, 'SPECIALITE': str, 'CIP': str, 'atc': str, 'FORME': 'Int64',
        'SPE_MEDECIN': 'Int64', 'QUANT': 'Int64', 'DATE_LMP': str,
        'LIBELLE_FORME': str, 'LIBELLE_SPECIALITE': str
    }
    presc_df = read_csv(prescription_csv, prescription_dtypes)
    print(f"Reading prescription.csv file with shape: {presc_df.shape}")

    main_malf_presc = presc_df[presc_df['DELAI_PRESCRIPTION_SA'].between(-30, 97)]
    print(f"Prescriptions in sensitive time for malformation (between -30 and 97 days) with shape: {main_malf_presc.shape}")
    main_df = main_df[main_df['NUM_GROSSESSE'].isin(main_malf_presc['NUM_GROSSESSE'])]
    print(f"Removing pregnancies without prescriptions between -30 and 97 days inclusive. Issue table shape: {main_df.shape}")

    print(f"There are {len(set(main_malf_presc['atc'].values))} ATC values in the dataset.")
    print(f"There are {len(set(main_malf_presc['CIP'].values))} CIP values in the dataset.")

    # Read Malformation table
    malfo_csv = os.path.join(root_db, 'malformation.csv')
    icd10_en_csv = os.path.join(root_db, 'thesaurus_icd10_en.csv')
    malfo_df = read_csv(malfo_csv, dtypes={'CODE_ICD': str, 'NIVEAU': int})
    print(f"Reading Malformation.csv file with shape: {malfo_df.shape}")
    icd10_df = read_csv(icd10_en_csv, dtypes={'CODE_ICD': str, 'INTITULE_ICD10': str})
    print(f"Reading thesaurus_icd_10.csv file with shape: {icd10_df.shape}")

    # Keep only MAJOR malformation and align with ICD table
    maj_malfo_df = malfo_df[malfo_df["NIVEAU"]==1]
    print(f"Selecting only MAJOR malformations, shape: {maj_malfo_df.shape}")
    maj_malfo_df = maj_malfo_df.merge(icd10_df, on='CODE_ICD', how='left')
    print(f"Merge and align ICD10 codes with major malformations: {maj_malfo_df.shape}")


    # Read demographic information
    geoprecarite_csv = os.path.join(root_db, 'indic_geo_precarite.csv')
    geoprecarite_dtypes = {
        'NUM_GROSSESSE': str, 'POP': str, 'DENSITE_GEO': 'Int64', 'FDEP': float, 'CMUACS': 'Int64',
    }
    geoprec_df = read_csv(geoprecarite_csv, geoprecarite_dtypes)
    print(f"Reading indc_geo_precarite.csv file with shape: {geoprec_df.shape}")
    geoprec_df = geoprec_df.drop_duplicates(subset='NUM_GROSSESSE', keep='last')

    # Add geo precarité informaton to main table
    main_df = main_df.merge(geoprec_df, on='NUM_GROSSESSE', how='left')
    return main_df, main_malf_presc, maj_malfo_df

def main():
    main_df, presc_df, malfo_type_df = preprocessing()
    all_valid_ids = set(main_df['NUM_GROSSESSE'].values)
    final_df = pd.DataFrame()

    for split in ['train', 'dev', 'test']:
        path_split = base_splits.format(split)
        df_csv = read_csv(path_split)
        to_filter = set(df_csv['NUM_GROSSESSE'].values)
        df_filtered = main_df[main_df['NUM_GROSSESSE'].isin(to_filter)]
        total_pos = len(df_filtered[df_filtered['MALFO_MAJEURE'] == 1])
        total_split = len(df_filtered)
        print(f"Split with {total_pos} ({100.0*total_pos/total_split}%) samples found.")
        # missing = to_filter - all_valid_ids
        # print(f"There are {len(missing)} filtered rows. Final shape {df_filtered.shape}")

        # Add split column and concatenate with final_df
        df_filtered = df_filtered.copy()
        df_filtered['split'] = split
        final_df = pd.concat([final_df, df_filtered], ignore_index=True)

    # Find missing values from all_valid_ids
    final_ids = set(final_df['NUM_GROSSESSE'].values)
    missing_from_final = all_valid_ids - final_ids

    print(f"\nFinal dataframe shape: {final_df.shape}")
    print(f"Missing NUM_GROSSESSE from all_valid_ids: {len(missing_from_final)}")

    write_csv(final_df, f"{processed_db}/pregnancies.csv", create_dirs=True, include_index=False)
    write_csv(malfo_type_df, f"{processed_db}/malformations.csv", create_dirs=True, include_index=False)

    # Add teratogene level to csv file
    teratogene_csv = read_csv(teratogene_flag)
    print(presc_df.shape)
    presc_df = presc_df.merge(
        teratogene_csv[['ATCLIB', 'TERATOGENE']],
        left_on='SPECIALITE',
        right_on='ATCLIB',
        how='left'
    )
    presc_df[['TERATOGENE']] = presc_df[['TERATOGENE']].fillna(0)
    write_csv(presc_df, f"{processed_db}/prescriptions.csv", create_dirs=True, include_index=False)


if __name__ == "__main__":
    main()