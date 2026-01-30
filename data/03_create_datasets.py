import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import yaml
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from collections import defaultdict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# We create simple datasets based on the splits created for the number-based data
# and using prescription config -1: prescriptions between -14, 97 days

base_data_path = '/deepia/inutero/efemeris/data/efemeris_text'
output_base_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/'
split_path = '/deepia/inutero/efemeris/data/efemeris_journal/pregnancies.csv'
easy_split_path = '/deepia/inutero/efemeris/data/efemeris_journal/pregnancies_easy.csv'
profiles_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_profilegeo_en.csv'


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

def create_dataset(my_df, namepath):
    # Create datasets for each split
    train_dataset = Dataset.from_pandas(
        my_df[my_df['split'] == 'train'].drop(columns=['split']))
    dev_dataset = Dataset.from_pandas(
        my_df[my_df['split'] == 'dev'].drop(columns=['split']))
    test_dataset = Dataset.from_pandas(
        my_df[my_df['split'] == 'test'].drop(columns=['split']))

    # Create DatasetDict
    dataset_dict = DatasetDict({
        'train': train_dataset,
        'val': dev_dataset,
        'test': test_dataset
    })

    # Print info
    print(dataset_dict)
    # Save to disk
    dataset_dict.save_to_disk(os.path.join(output_base_path, namepath))



def create_dataset_from_prescriptions(my_presc_path, label='all', skip_only=False):
    # Filter selected cases
    filtered_cases_df = read_csv(split_path)[['ID','NUM_MERE','NUM_GROSSESSE','split', 'MALFO_MAJEURE']]
    profile_info = read_csv(profiles_path)
    prescription_info = read_csv(my_presc_path)

    print("Prescription shape", prescription_info.shape)
    print("Profile shape", profile_info.shape)
    print("Selected cases shape", filtered_cases_df.shape)

    profile_filtered_df = pd.merge(filtered_cases_df, profile_info[['NUM_GROSSESSE', 'txt']], on="NUM_GROSSESSE")
    prescrition_filtered_df = pd.merge(filtered_cases_df, prescription_info, on="NUM_GROSSESSE",   how="left")  # keeps all rows from filtered_cases_df
    # Fill missing 'txt' values with a default string
    prescrition_filtered_df['txt'] = prescrition_filtered_df['txt'].fillna("No prescriptions found.")

    # update names
    profile_filtered_df.rename(columns={"txt": "text", "MALFO_MAJEURE": "labels"}, inplace=True)
    prescrition_filtered_df.rename(columns={"txt": "text", "MALFO_MAJEURE": "labels"}, inplace=True)
    prescrition_filtered_df['text'] = '# Prescriptions in chronological order\n'+prescrition_filtered_df['text']

    if not skip_only:
        # Save prescrition_filtered_df
        create_dataset(prescrition_filtered_df, f'ds_only_prescripton_{label}')

    # Concat profile_filtered_df 'text' with prescrition_filtered_df
    combined_df = profile_filtered_df.copy()
    combined_df['text'] = '# Patient profile\n'+profile_filtered_df['text'] + "\n"+prescrition_filtered_df['text']
    combined_df.to_csv(os.path.join(output_base_path,f'full_{label}.csv'), index=False)

    create_dataset(combined_df, f'ds_full_{label}')


def create_dataset_from_prescriptions_easy(my_presc_path, label='all', skip_only=False):
    # Filter selected cases
    filtered_cases_df = read_csv(easy_split_path)[['ID','NUM_MERE','NUM_GROSSESSE','split', 'MALFO_MAJEURE']]
    profile_info = read_csv(profiles_path)
    prescription_info = read_csv(my_presc_path)

    print("Prescription shape", prescription_info.shape)
    print("Profile shape", profile_info.shape)
    print("Selected cases shape", filtered_cases_df.shape)

    profile_filtered_df = pd.merge(filtered_cases_df, profile_info[['NUM_GROSSESSE', 'txt']], on="NUM_GROSSESSE", how="left")
    prescrition_filtered_df = pd.merge(filtered_cases_df, prescription_info, on="NUM_GROSSESSE",   how="left")  # keeps all rows from filtered_cases_df
    # Fill missing 'txt' values with a default string
    prescrition_filtered_df['txt'] = prescrition_filtered_df['txt'].fillna("No prescriptions found.")

    # update names
    profile_filtered_df.rename(columns={"txt": "text", "MALFO_MAJEURE": "labels"}, inplace=True)
    prescrition_filtered_df.rename(columns={"txt": "text", "MALFO_MAJEURE": "labels"}, inplace=True)
    prescrition_filtered_df['text'] = '# Prescriptions in chronological order\n'+prescrition_filtered_df['text']

    if not skip_only:
        # Save prescrition_filtered_df
        create_dataset(prescrition_filtered_df, f'ds_easy_only_prescripton_{label}')

    # Concat profile_filtered_df 'text' with prescrition_filtered_df
    combined_df = profile_filtered_df.copy()
    combined_df['text'] = '# Patient profile\n'+profile_filtered_df['text'] + "\n"+prescrition_filtered_df['text']
    combined_df.to_csv(os.path.join(output_base_path,f'full_{label}.csv'), index=False)
    create_dataset(combined_df, f'ds_easy_full_{label}')

def create_dataset_from_prescriptions_filtered(my_presc_path, label='all'):
    # Filter selected cases
    filtered_cases_df = read_csv(split_path)[['ID','NUM_MERE','NUM_GROSSESSE','split', 'MALFO_MAJEURE']]
    profile_info = read_csv(profiles_path)
    prescription_info = read_csv(my_presc_path)

    print("Prescription shape", prescription_info.shape)
    print("Profile shape", profile_info.shape)
    print("Selected cases shape", filtered_cases_df.shape)

    profile_filtered_df = pd.merge(filtered_cases_df, profile_info[['NUM_GROSSESSE', 'txt']], on="NUM_GROSSESSE")
    prescrition_filtered_df = pd.merge(filtered_cases_df, prescription_info, on="NUM_GROSSESSE", how="left")
    prescrition_filtered_df['txt'] = prescrition_filtered_df['txt'].fillna("No prescription information available.")


    # update names
    profile_filtered_df.rename(columns={"txt": "text", "MALFO_MAJEURE": "labels"}, inplace=True)
    prescrition_filtered_df.rename(columns={"txt": "text", "MALFO_MAJEURE": "labels"}, inplace=True)
    prescrition_filtered_df['text'] = '# Prescriptions in chronological order\n' + prescrition_filtered_df['text']

    # Save prescrition_filtered_df
    create_dataset(prescrition_filtered_df, f'ds_only_prescripton_{label}')

    # Concat profile_filtered_df 'text' with prescrition_filtered_df
    combined_df = profile_filtered_df.copy()
    combined_df['text'] = '# Patient profile\n' + profile_filtered_df['text'] + "\n" + prescrition_filtered_df['text']
    combined_df.to_csv(os.path.join(output_base_path,f'full_{label}.csv'), index=False)

    create_dataset(combined_df, f'ds_full_{label}')


# Here T1 means from windows -14 to 97 days
# prescriptions_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_prescriptions_t-1_en.csv'
# create_dataset_from_prescriptions(prescriptions_path, label='all_t1')
# prescriptions_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_prescriptions_t-2_en.csv'
# create_dataset_from_prescriptions_filtered(prescriptions_path, label='filter_t1')

# prescriptions_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_prescriptions_t-3_en.csv'
# create_dataset_from_prescriptions(prescriptions_path, label='all_t1_30')
# prescriptions_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_prescriptions_t-4_en.csv'
# create_dataset_from_prescriptions(prescriptions_path, label='filter_t1_30')


# # Datasets from window time-based:
#
# t0 = [-30, -14, -7, 0]
# tf = [0, 14, 56, 62, 69, 76, 83, 90, 97]
# counter = 40
#
# code_map = {}
# for t_ini in t0:
#     for t_end in tf:
#         if t_ini >= t_end:
#             continue
#         code_map[counter]= (t_ini, t_end)
#         counter +=1
#
# # Create new dataset with updated demographics
# for t in range(40, 75):
#     prescriptions_path = f'/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_prescriptions_t{t}_en.csv'
#     t_ini, t_end = code_map[t]
#     if t_ini==-30 and t_end==56:
#         create_dataset_from_prescriptions(prescriptions_path, label=f'eval_all_from_{t_ini}_to_{t_end}', skip_only=False)
#         break


# Datasets for 'easy' version

t0 = [-30, -14, -7, 0]
tf = [0, 14, 56, 62, 69, 76, 83, 90, 97]
counter = 40

code_map = {}
for t_ini in t0:
    for t_end in tf:
        if t_ini >= t_end:
            continue
        code_map[counter]= (t_ini, t_end)
        counter +=1

# Create new dataset with updated demographics
for t in range(40, 75):
    prescriptions_path = f'/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_prescriptions_t{t}_en.csv'
    t_ini, t_end = code_map[t]
    if (t_ini==-30 and t_end==56):
        create_dataset_from_prescriptions_easy(prescriptions_path, label=f'eval_all_from_{t_ini}_to_{t_end}', skip_only=False)



# Verifying if prescriptions shapes are correct

def verify():
    main_df = read_csv(split_path)

    # for i in [-1,1,-3]:
    for i in range(40,58):
        prescriptions_path = f'/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_prescriptions_t{i}_en.csv'
        profile_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_profilegeo_en.csv'
        print(read_csv(profile_path).shape)
        try:
            prescription_info = read_csv(prescriptions_path)
            print(prescription_info.shape)
        except:
            continue


# verify()



# Datasets from feature selection methods:

# feat_methods = ['mi_method', 'mrmr_method', 'rfe_method', 'variance_method']
# counter = 0
#
# for ft_method in feat_methods:
#     for i in range(1,10):
#         prescriptions_path = f'/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_prescriptions_t-3_en_ft_{ft_method}_{i}.csv'
#         create_dataset_from_prescriptions(prescriptions_path, label=f'all_{ft_method}_{i}', skip_only=True)


# def main():
#
#
# if __name__ == "__main__":
#     main()