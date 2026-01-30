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


# Explore prescriptions
def explore_prescription_frequency(my_df, presc_df):
    merged = my_df.merge(presc_df, on='NUM_GROSSESSE', how='left')
    # Count only once per prescription-pregnancy
    overall_rank = merged.drop_duplicates(subset=['NUM_GROSSESSE', 'atc'])['atc'].value_counts().reset_index()
    overall_rank.columns = ['atc', 'count']
    overall_rank['overall_rank'] = range(1, len(overall_rank) + 1)

    # Ranking when malfo_majeure=1
    t1_rank = merged[merged['MALFO_MAJEURE'] == 1]['atc'].value_counts().reset_index()
    t1_rank.columns = ['atc', 'count_t1']
    t1_rank['t1_rank'] = range(1, len(t1_rank) + 1)

    # Get atc values that appear when there is no malformation
    non_malformatio_presc = set(merged[merged['MALFO_MAJEURE'] == 0]['atc'].unique())

    # Merge rankings to show relative position
    final_rank = t1_rank.merge(overall_rank[['atc', 'overall_rank']], on='atc', how='left')
    print("Overall ranking:")
    print(overall_rank)
    print("\nRanking when Malformation (with overall position):")
    print(final_rank)
    print("Max position in ranking for ATC in malformation:",max(final_rank['overall_rank']))
    final_rank = final_rank[~final_rank['atc'].isin(non_malformatio_presc)]
    print(final_rank)
    print("Max position in ranking for ATC in malformation:",max(final_rank['overall_rank']))

def print_code_icd_distribution(df):
    # Calculate value counts and percentages
    code_distribution = df['CODE_ICD'].value_counts()
    percentages = (code_distribution / code_distribution.sum() * 100).round(2)

    # Create a mapping of CODE_ICD to INTITULE_ICD10 (first occurrence)
    code_to_intitule = df.groupby('CODE_ICD')['INTITULE_ICD10'].first()

    # Print summary statistics
    print("\n=== CODE_ICD Distribution Summary ===")
    print(f"Total rows: {len(df)}")
    print(f"Unique CODE_ICD values: {df['CODE_ICD'].nunique()}")
    print(f"\nCODE_ICD    | INTITULE_ICD10                          | Frequency | Percentage | Bar")
    print("-" * 110)

    # Find max frequency for scaling the bar
    max_freq = code_distribution.max()
    max_items = 30
    # Print top codes (you can adjust the number)
    for code, freq in code_distribution.head(max_items).items():  # Show top 20
        pct = percentages[code]
        intitule = str(code_to_intitule[code])[:40]  # Truncate to 40 chars
        # Create a simple text bar (scaled to 40 characters max)
        bar_length = int((freq / max_freq) * 40)
        bar = '█' * bar_length
        print(f"{str(code):11s} | {intitule:40s} | {freq:9d} | {pct:9.2f}% | {bar}")

    if len(code_distribution) > max_items:
        print(f"... and {len(code_distribution) - max_items} more CODE_ICD values")

    print("-" * 110)
    print(f"\nMean frequency per CODE: {code_distribution.mean():.2f}")
    print(f"Median frequency per CODE: {code_distribution.median():.0f}")
    print(f"Max frequency: {code_distribution.max()} (CODE: {code_distribution.idxmax()})")
    print(f"Min frequency: {code_distribution.min()}")

    return code_distribution, percentages


def print_code_icd_distribution_png(df, save_path=None):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    # Calculate value counts and percentages
    code_distribution = df['CODE_ICD'].value_counts()
    percentages = (code_distribution / code_distribution.sum() * 100).round(2)

    # Unique malformations - Filter for counts equal to 1 ( = 84)
    single_occurrences = code_distribution[code_distribution == 1]
    code_distribution = code_distribution[code_distribution > 1]

    # Create a mapping of CODE_ICD to INTITULE_ICD10 (first occurrence)
    code_to_intitule = df.groupby('CODE_ICD')['INTITULE_ICD10'].first()

    # Print summary statistics
    print("\n=== CODE_ICD Distribution Summary ===")
    print(f"Total rows: {len(df)}")
    print(f"Unique CODE_ICD values: {df['CODE_ICD'].nunique()}")
    # Print TOP 5
    print("\n" + "=" * 110)
    print("TOP 5 MOST FREQUENT ICD-10 CODES")
    print("=" * 110)
    print(f"{'Rank':<6} | {'CODE_ICD':<11} | {'INTITULE_ICD10':<60} | {'Frequency':<10} | {'Percentage'}")
    print("-" * 110)
    for rank, (code, freq) in enumerate(code_distribution.head(5).items(), 1):
        pct = percentages[code]
        intitule = str(code_to_intitule[code])[:60]
        print(f"{rank:<6} | {str(code):11s} | {intitule:60s} | {freq:<10d} | {pct:6.2f}%")

    # Print BOTTOM 5
    print("\n" + "=" * 110)
    print("BOTTOM 5 LEAST FREQUENT ICD-10 CODES")
    print("=" * 110)
    print(f"{'Rank':<6} | {'CODE_ICD':<11} | {'INTITULE_ICD10':<60} | {'Frequency':<10} | {'Percentage'}")
    print("-" * 110)
    bottom_5 = code_distribution.tail(5).sort_values(ascending=True)
    for rank, (code, freq) in enumerate(bottom_5.items(), 1):
        pct = percentages[code]
        intitule = str(code_to_intitule[code])[:60]
        print(f"{rank:<6} | {str(code):11s} | {intitule:60s} | {freq:<10d} | {pct:6.2f}%")

    # Print full table (top 10)
    print("\n" + "=" * 110)
    print("TOP 10 ICD-10 CODE DISTRIBUTION")
    print("=" * 110)
    print(f"CODE_ICD    | INTITULE_ICD10                          | Frequency | Percentage | Bar")
    print("-" * 110)

    # Find max frequency for scaling the bar
    max_freq = code_distribution.max()
    max_items = 10

    # Print top codes
    for code, freq in code_distribution.head(max_items).items():
        pct = percentages[code]
        intitule = str(code_to_intitule[code])[:40]
        bar_length = int((freq / max_freq) * 40)
        bar = '█' * bar_length
        print(f"{str(code):11s} | {intitule:40s} | {freq:9d} | {pct:9.2f}% | {bar}")

    if len(code_distribution) > max_items:
        print(f"... and {len(code_distribution) - max_items} more CODE_ICD values")

    print("-" * 110)
    print(f"\nMean frequency per CODE: {code_distribution.mean():.2f}")
    print(f"Median frequency per CODE: {code_distribution.median():.0f}")
    print(f"Max frequency: {code_distribution.max()} (CODE: {code_distribution.idxmax()})")
    print(f"Min frequency: {code_distribution.min()}")

    # Create publication-quality figure
    top_40 = code_distribution.head(40)

    # Set publication style
    plt.style.use('seaborn-v0_8-paper')
    fig, ax = plt.subplots(figsize=(16, 8), dpi=300)

    # Create bar plot with professional color palette
    x_pos = range(len(top_40))
    bars = ax.bar(x_pos, top_40.values,
                  color='#2E86AB',  # Professional blue
                  edgecolor='#1A1A1A',
                  linewidth=0.8,
                  alpha=0.85,
                  width=0.85)  # Reduce bar width to minimize gaps

    # Set x-axis labels (ICD codes)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(top_40.index, rotation=45, ha='right', fontsize=8, fontfamily='serif')

    # Labels and title with professional formatting
    ax.set_xlabel('ICD-10 Code', fontsize=12, fontweight='bold', fontfamily='serif')
    ax.set_ylabel('Frequency (n)', fontsize=12, fontweight='bold', fontfamily='serif')
    ax.set_title('Distribution of Top 40 ICD-10 Codes for Major Malformations',
                 fontsize=14, fontweight='bold', fontfamily='serif', pad=20)

    # Add grid for readability (subtle)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)

    # Format y-axis
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
    ax.tick_params(axis='both', which='major', labelsize=10)

    # Remove extra margins and set tight x-axis limits
    ax.set_xlim(-0.5, len(top_40) - 0.5)
    ax.margins(x=0.01, y=0.05)

    # Add text annotation with total - positioned on the RIGHT
    total_cases = top_40.sum()
    total_pct = (total_cases / len(df) * 100)
    ax.text(0.98, 0.98, f'Top 40 codes:\n{total_cases:,} cases\n({total_pct:.1f}% of total)',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3, pad=0.5),
            fontfamily='serif')

    # Adjust layout to prevent label cutoff with minimal padding
    plt.tight_layout(pad=0.5)

    # Save figure if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.1)
        print(f"\nFigure saved to: {save_path}")

    plt.show()

    return code_distribution, percentages, fig



def print_count_distribution(grouped_df):
    # Calculate value counts and percentages
    count_distribution = grouped_df['count'].value_counts().sort_index()
    percentages = (count_distribution / count_distribution.sum() * 100).round(2)

    # Print summary statistics
    print("\n=== Count Distribution Summary ===")
    print(f"Total unique IDs: {len(grouped_df)}")
    print(f"Total rows represented: {grouped_df['count'].sum()}")
    print(f"\nCount Value | Frequency | Percentage | Bar")
    print("-" * 60)

    # Find max frequency for scaling the bar
    max_freq = count_distribution.max()

    for count_val, freq in count_distribution.items():
        pct = percentages[count_val]
        # Create a simple text bar (scaled to 50 characters max)
        bar_length = int((freq / max_freq) * 50)
        bar = '█' * bar_length
        print(f"{count_val:11d} | {freq:9d} | {pct:9.2f}% | {bar}")

    print("-" * 60)
    print(f"\nMean count per ID: {grouped_df['count'].mean():.2f}")
    print(f"Median count per ID: {grouped_df['count'].median():.0f}")
    print(f"Max count per ID: {grouped_df['count'].max()}")
    print(f"Min count per ID: {grouped_df['count'].min()}")

    return count_distribution, percentages


def print_count_distribution_png(grouped_df, save_path=None):
    import matplotlib.pyplot as plt

    # Calculate value counts and percentages
    count_distribution = grouped_df['count'].value_counts().sort_index()
    percentages = (count_distribution / count_distribution.sum() * 100).round(2)

    # Print summary statistics
    print("\n=== Count Distribution Summary ===")
    print(f"Total unique IDs: {len(grouped_df)}")
    print(f"Total rows represented: {grouped_df['count'].sum()}")
    print(f"\nCount Value | Frequency | Percentage | Bar")
    print("-" * 60)

    # Find max frequency for scaling the bar
    max_freq = count_distribution.max()

    for count_val, freq in count_distribution.items():
        pct = percentages[count_val]
        # Create a simple text bar (scaled to 50 characters max)
        bar_length = int((freq / max_freq) * 50)
        bar = '█' * bar_length
        print(f"{count_val:11d} | {freq:9d} | {pct:9.2f}% | {bar}")

    print("-" * 60)
    print(f"\nMean count per ID: {grouped_df['count'].mean():.2f}")
    print(f"Median count per ID: {grouped_df['count'].median():.0f}")
    print(f"Max count per ID: {grouped_df['count'].max()}")
    print(f"Min count per ID: {grouped_df['count'].min()}")

    # Create publication-quality figure
    plt.style.use('seaborn-v0_8-paper')
    fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

    # Create bar plot with professional color palette
    x_pos = count_distribution.index
    bars = ax.bar(x_pos, count_distribution.values,
                  color='#2E86AB',  # Professional blue
                  edgecolor='#1A1A1A',
                  linewidth=0.8,
                  alpha=0.85,
                  width=0.7)

    # Highlight the mode (most common value)
    mode_value = count_distribution.idxmax()
    mode_idx = list(x_pos).index(mode_value)
    # bars[mode_idx].set_color('#A23B72')
    # bars[mode_idx].set_alpha(0.9)

    # Set x-axis
    ax.set_xlabel('Number of Malformations per Fetus', fontsize=12, fontweight='bold', fontfamily='serif')
    ax.set_ylabel('Frequency (n)', fontsize=12, fontweight='bold', fontfamily='serif')
    ax.set_title('Distribution of Number of Malformations per Fetus',
                 fontsize=14, fontweight='bold', fontfamily='serif', pad=20)

    # Set x-axis ticks to show all count values
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_pos, fontsize=10, fontfamily='serif')

    # Add grid for readability (subtle)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)

    # Format y-axis
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
    ax.tick_params(axis='both', which='major', labelsize=10)

    # Remove extra margins
    ax.set_xlim(x_pos.min() - 0.5, x_pos.max() + 0.5)
    ax.margins(x=0.01, y=0.05)

    # Add text annotation with statistics - positioned on the RIGHT
    mean_val = grouped_df['count'].mean()
    median_val = grouped_df['count'].median()
    total_ids = len(grouped_df)

    # stats_text = f'Total fetuses: {total_ids:,}\n'
    # stats_text += f'Mean: {mean_val:.2f}\n'
    # stats_text += f'Median: {median_val:.0f}\n'
    # stats_text += f'Mode: {mode_value} (highlighted)'

    # ax.text(0.98, 0.98, stats_text,
    #         transform=ax.transAxes, fontsize=10, verticalalignment='top',
    #         horizontalalignment='right',
    #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3, pad=0.5),
    #         fontfamily='serif')

    # Add percentage labels on top of bars for better readability
    for i, (bar, pct) in enumerate(zip(bars, percentages.values)):
        height = bar.get_height()
        if height > 0:  # Only show label if bar has height
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{pct:.1f}%',
                    ha='center', va='bottom', fontsize=8, fontfamily='serif')

    # Adjust layout to prevent label cutoff with minimal padding
    plt.tight_layout(pad=0.5)

    # Save figure if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.1)
        print(f"\nFigure saved to: {save_path}")

    plt.show()

    return count_distribution, percentages, fig


# Usage:


def print_malformation_analysis(df, columns_to_analyze):
    """
    Analyze distribution of variables for rows where MALFO_MAJEURE=1

    Parameters:
    df: DataFrame with the data
    columns_to_analyze: list of column names to analyze
    """
    # Filter for malformations
    malfo_df = df[df['MALFO_MAJEURE'] == 1].copy()

    # Create binned FDEP column if FDEP is in the columns to analyze
    if 'FDEP' in columns_to_analyze:
        # Create bins with range of 1
        fdep_min = malfo_df['FDEP'].min()
        fdep_max = malfo_df['FDEP'].max()
        bins = range(int(fdep_min), int(fdep_max) + 2)  # +2 to include the last value
        labels = [f"[{i},{i + 1})" for i in bins[:-1]]
        malfo_df['FDEP_binned'] = pd.cut(malfo_df['FDEP'], bins=bins, labels=labels, right=False, include_lowest=True)

    print("\n" + "=" * 80)
    print(f"MALFORMATION ANALYSIS (MALFO_MAJEURE=1)")
    print("=" * 80)
    print(f"Total rows with malformation: {len(malfo_df)}")
    print(f"Total rows in dataset: {len(df)}")
    print(f"Malformation rate: {(len(malfo_df) / len(df) * 100):.2f}%")
    print("=" * 80)

    for col in columns_to_analyze:
        if col not in df.columns:
            print(f"\nWarning: Column '{col}' not found in dataframe, skipping...")
            continue

        # Use binned version for FDEP
        col = 'FDEP_binned' if col == 'FDEP' else col
        print(f"\n{'=' * 80}")
        print(f"Distribution of: {col}")
        print('=' * 80)

        # Calculate value counts and percentages
        value_counts = malfo_df[col].value_counts().sort_index()
        percentages = (value_counts / value_counts.sum() * 100).round(2)

        # Handle missing values
        missing_count = malfo_df[col].isna().sum()
        if missing_count > 0:
            missing_pct = (missing_count / len(malfo_df) * 100)
            print(f"Missing values: {missing_count} ({missing_pct:.2f}%)\n")

        print(f"Unique values: {malfo_df[col].nunique()}")
        print(f"\nValue       | Frequency | Percentage | Bar")
        print("-" * 70)

        # Find max frequency for scaling
        max_freq = value_counts.max() if len(value_counts) > 0 else 1

        # Print distribution
        for value, freq in value_counts.items():
            pct = percentages[value]
            bar_length = int((freq / max_freq) * 40)
            bar = '█' * bar_length
            print(f"{str(value):11s} | {freq:9d} | {pct:9.2f}% | {bar}")

        print("-" * 70)

        # Additional statistics for numeric columns
        if malfo_df[col].dtype in ['int64', 'float64']:
            print(f"\nStatistics:")
            print(f"  Mean: {malfo_df[col].mean():.2f}")
            print(f"  Median: {malfo_df[col].median():.2f}")
            print(f"  Std Dev: {malfo_df[col].std():.2f}")
            print(f"  Min: {malfo_df[col].min()}")
            print(f"  Max: {malfo_df[col].max()}")




def main():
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
    print(main_df.head())

    explore_prescription_frequency(main_df, main_malf_presc)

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

    # print_code_icd_distribution(maj_malfo_df)
    code_dist, pcts, fig = print_code_icd_distribution_png(maj_malfo_df, save_path='icd10_distribution.png')

    # Group multiple malformations from patients into single row
    maj_malfo_df['count'] = 1
    maj_malfo_df = maj_malfo_df.groupby('ID').agg({
        'CODE_ICD': lambda x: '| '.join(x.astype(str)),
        'INTITULE_ICD10': lambda x: '| '.join(x.astype(str)),
        'NIVEAU': 'first',
        'count': 'sum'  # This will sum all the 1's, giving you the total count
    }).reset_index()

    print(f"Grouping multiple malformations from same pregnancy: {maj_malfo_df.shape}")

    print_count_distribution(maj_malfo_df)
    count_dist, pcts, fig = print_count_distribution_png(maj_malfo_df, save_path='malformation_count_distribution.png')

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
    print(main_df.shape)

    # Analyze main malformation variable
    print(main_df.head())
    print(maj_malfo_df.head())

    # print(main_df.columns)
    # Usage:
    columns_to_analyze = [ 'AGE', 'ECHO', 'CAT_AGE', 'ALCOOL', 'TABAC',
                          'ATCD_DIABETE',  'GESTITE', 'HTA_TOT','POP', 'DENSITE_GEO', 'FDEP', 'CMUACS']


    print_malformation_analysis(main_df, columns_to_analyze)



if __name__ == "__main__":
    main()