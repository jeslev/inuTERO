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
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SplittingConfig:
    """Configuration class for EFEMERIS data splitting and analysis."""
    root_db: str = '/deepia/inutero/efemeris/data/EFEMERIS IRIT'
    root_new_db: str = '/deepia/inutero/efemeris/data/efemeris_text'

    # Splitting parameters
    test_size: float = 0.2
    dev_ratio: float = 0.5  # ratio of temp data to use for dev (rest goes to test)
    random_state: int = 42
    stratify_column: str = 'MALFO_MAJ'

    # Language and trimester settings
    languages: List[str] = field(default_factory=lambda: ['en'])
    trimesters: List[int] = field(default_factory=lambda: [1, 3])

    # File paths
    files: Dict[str, str] = field(default_factory=lambda: {
        'malformation': 'malformation.csv',
        'profile': 'txt_profilegeo_{lang}.csv',
        'prescription_t{trim}': 'cleaned_txt_prescriptions_t{trim}_{lang}.csv',
        'hospitalization_t{trim}': 'cleaned_txt_hosp_t{trim}_{lang}.csv'
    })

    # CSV reading parameters
    csv_params: Dict[str, Any] = field(default_factory=lambda: {
        'sep': ';',
        'encoding': 'ISO-8859-1',
        'decimal': ','
    })

    # Output configurations
    variation_names: List[str] = field(default_factory=lambda: ['all', 'only_hosp'])
    output_formats: List[str] = field(default_factory=lambda: ['txt_presc_t{trim}', 'txt_presc_hosp_t{trim}'])

    @classmethod
    def from_yaml(cls, filepath: str) -> 'SplittingConfig':
        """Load configuration from YAML file."""
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)


class BaseDataHandler(ABC):
    """Abstract base class for data handlers."""

    def __init__(self, config: SplittingConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def read_csv(self, filename: str, dtypes: Optional[Dict] = None) -> pd.DataFrame:
        """Read CSV file with error handling and validation."""
        if not os.path.isabs(filename):
            filepath = Path(self.config.root_new_db) / filename
        else:
            filepath = Path(filename)

        if not filepath.exists():
            # Try parent directory of root_new_db as fallback
            parent_path = Path(self.config.root_new_db).parent / Path(filename).name
            if parent_path.exists():
                filepath = parent_path
            else:
                # Try root_db as final fallback
                root_db_path = Path(self.config.root_db) / Path(filename).name
                if root_db_path.exists():
                    filepath = root_db_path

        if not filepath.exists():
            # Try root_db as fallback
            filepath = Path(self.config.root_db) / Path(filename).name



        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filename}")

        try:
            df = pd.read_csv(
                filepath,
                dtype=dtypes,
                **self.config.csv_params
            )
            self.logger.info(f"Successfully loaded {filename}: {df.shape}")
            return df
        except Exception as e:
            self.logger.error(f"Error reading {filename}: {e}")
            raise


class MalformationProcessor(BaseDataHandler):
    """Processor for malformation data."""

    def __init__(self, config: SplittingConfig):
        super().__init__(config)
        self.dtypes = {
            'ID': 'Int64',
            'CODE_ICD': str,
            'NIVEAU': 'Int64'
        }

    def process(self) -> pd.DataFrame:
        """Process malformation data."""
        df = self.read_csv(self.config.files['malformation'], self.dtypes)

        # Group by ID and take max level (major malformation takes precedence)
        df_grouped = df.groupby('ID').max()

        # Convert minor malformations (level 2) to no malformation (level 0)
        df_grouped.loc[df_grouped['NIVEAU'] == 2, 'NIVEAU'] = 0

        # Rename column for clarity
        df_grouped.rename(columns={'NIVEAU': 'MALFO_MAJ'}, inplace=True)
        df_grouped.drop(columns=['CODE_ICD'], inplace=True, errors='ignore')

        self.logger.info(f"Processed malformation data: {df_grouped.shape}")
        return df_grouped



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
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SplittingConfig:
    """Configuration class for EFEMERIS data splitting and analysis."""
    root_db: str = '/deepia/inutero/efemeris/data/EFEMERIS IRIT'
    root_new_db: str = '/deepia/inutero/efemeris/data/efemeris_text'

    # Splitting parameters
    test_size: float = 0.2
    dev_ratio: float = 0.5  # ratio of temp data to use for dev (rest goes to test)
    random_state: int = 42
    stratify_column: str = 'MALFO_MAJ'

    # Language and trimester settings
    languages: List[str] = field(default_factory=lambda: ['en'])
    trimesters: List[int] = field(default_factory=lambda: [1, 3])

    # File paths
    files: Dict[str, str] = field(default_factory=lambda: {
        'malformation': 'malformation.csv',
        'profile': 'txt_profilegeo_{lang}.csv',
        'prescription_t{trim}': 'cleaned_txt_prescriptions_t{trim}_{lang}.csv',
        'hospitalization_t{trim}': 'cleaned_txt_hosp_t{trim}_{lang}.csv'
    })

    # CSV reading parameters
    csv_params: Dict[str, Any] = field(default_factory=lambda: {
        'sep': ';',
        'encoding': 'ISO-8859-1',
        'decimal': ','
    })

    # Output configurations
    variation_names: List[str] = field(default_factory=lambda: ['all', 'only_hosp'])
    output_formats: List[str] = field(default_factory=lambda: ['txt_presc_t{trim}', 'txt_presc_hosp_t{trim}'])

    @classmethod
    def from_yaml(cls, filepath: str) -> 'SplittingConfig':
        """Load configuration from YAML file."""
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)


class BaseDataHandler(ABC):
    """Abstract base class for data handlers."""

    def __init__(self, config: SplittingConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def read_csv(self, filename: str, dtypes: Optional[Dict] = None) -> pd.DataFrame:
        """Read CSV file with error handling and validation."""
        if not os.path.isabs(filename):
            filepath = Path(self.config.root_new_db) / filename
        else:
            filepath = Path(filename)

        # Fixed: Improved file path resolution logic
        if not filepath.exists():
            # Try parent directory of root_new_db as fallback
            parent_path = Path(self.config.root_new_db).parent / Path(filename).name
            if parent_path.exists():
                filepath = parent_path
            else:
                # Try root_db as final fallback
                root_db_path = Path(self.config.root_db) / Path(filename).name
                if root_db_path.exists():
                    filepath = root_db_path
                else:
                    raise FileNotFoundError(f"File not found: {filename}")

        try:
            df = pd.read_csv(
                filepath,
                dtype=dtypes,
                **self.config.csv_params
            )
            self.logger.info(f"Successfully loaded {filename}: {df.shape}")
            return df
        except Exception as e:
            self.logger.error(f"Error reading {filename}: {e}")
            raise


class MalformationProcessor(BaseDataHandler):
    """Processor for malformation data."""

    def __init__(self, config: SplittingConfig):
        super().__init__(config)
        self.dtypes = {
            'ID': 'Int64',
            'CODE_ICD': str,
            'NIVEAU': 'Int64'
        }

    def process(self) -> pd.DataFrame:
        """Process malformation data."""
        df = self.read_csv(self.config.files['malformation'], self.dtypes)

        # Group by ID and take max level (major malformation takes precedence)
        df_grouped = df.groupby('ID').max()

        # Convert minor malformations (level 2) to no malformation (level 0)
        df_grouped.loc[df_grouped['NIVEAU'] == 2, 'NIVEAU'] = 0

        # Rename column for clarity
        df_grouped.rename(columns={'NIVEAU': 'MALFO_MAJ'}, inplace=True)
        df_grouped.drop(columns=['CODE_ICD'], inplace=True, errors='ignore')

        self.logger.info(f"Processed malformation data: {df_grouped.shape}")
        return df_grouped


class ProfileProcessor(BaseDataHandler):
    """Processor for profile data."""

    def process(self, language: str = 'en') -> pd.DataFrame:
        """Process profile data for a specific language."""
        filename = self.config.files['profile'].format(lang=language)
        df = self.read_csv(filename)

        # Select relevant columns
        columns_to_keep = ['ID', 'NUM_GROSSESSE', 'txt']
        available_columns = [col for col in columns_to_keep if col in df.columns]
        df = df[available_columns]

        # Fixed: Consistent data type handling
        if 'NUM_GROSSESSE' in df.columns:
            df['NUM_GROSSESSE'] = df['NUM_GROSSESSE'].astype(str).str.strip()
        if 'ID' in df.columns:
            df['ID'] = df['ID'].astype('Int64')

        return df


class PrescriptionProcessor(BaseDataHandler):
    """Processor for prescription data."""

    def process(self, language: str = 'en', trimester: int = 3) -> pd.DataFrame:
        """Process prescription data for a specific language and trimester."""
        filename = self.config.files['prescription_t{trim}'].format(trim=trimester, lang=language)
        df = self.read_csv(filename)

        if 'NUM_GROSSESSE' in df.columns:
            df['NUM_GROSSESSE'] = df['NUM_GROSSESSE'].astype(str).str.strip()
            df.set_index('NUM_GROSSESSE', inplace=True)

        return df


class HospitalizationProcessor(BaseDataHandler):
    """Processor for hospitalization data."""

    def process(self, language: str = 'en', trimester: int = 3) -> pd.DataFrame:
        """Process hospitalization data for a specific language and trimester."""
        filename = self.config.files['hospitalization_t{trim}'].format(trim=trimester, lang=language)
        df = self.read_csv(filename)

        if 'NUM_GROSSESSE' in df.columns:
            df['NUM_GROSSESSE'] = df['NUM_GROSSESSE'].astype(str).str.strip()
            df.set_index('NUM_GROSSESSE', inplace=True)

        return df


class DatasetSplitter:
    """Handles dataset splitting with stratification."""

    def __init__(self, config: SplittingConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def create_stratified_splits(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create stratified train/dev/test splits."""
        stratify_col = df[self.config.stratify_column]

        # Split into train (60%) and temp (20%) with stratification
        train, temp = train_test_split(
            df,
            test_size=self.config.test_size,
            stratify=stratify_col,
            random_state=self.config.random_state
        )

        # Split temp into dev (50% of temp) and test (50% of temp) with stratification
        dev, test = train_test_split(
            temp,
            test_size=self.config.dev_ratio,
            stratify=temp[self.config.stratify_column],
            random_state=self.config.random_state
        )

        # Log split statistics
        self._log_split_statistics(train, dev, test)

        return train, dev, test

    def _log_split_statistics(self, train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame):
        """Log statistics about the splits."""
        self.logger.info("Train label proportions:")
        self.logger.info(train[self.config.stratify_column].value_counts(normalize=True))
        self.logger.info("Dev label proportions:")
        self.logger.info(dev[self.config.stratify_column].value_counts(normalize=True))
        self.logger.info("Test label proportions:")
        self.logger.info(test[self.config.stratify_column].value_counts(normalize=True))


class TextDataProcessor:
    """Processes and combines text data for different modalities."""

    def __init__(self, config: SplittingConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def fix_smoking_inconsistency(self, profile_table: pd.DataFrame, language: str = 'en') -> pd.DataFrame:
        """Fix smoking information inconsistency based on hospitalization data."""
        try:
            hosp_processor = HospitalizationProcessor(self.config)
            hosp_t3_table = hosp_processor.process(language, 3)

            # Find patients mentioned as smoking in hospital records
            smoking_indices = hosp_t3_table[
                hosp_t3_table['txt'].str.contains('tobacco', case=False, na=False)
            ].index

            # Update profile information
            mask = profile_table['NUM_GROSSESSE'].isin(smoking_indices)
            profile_table.loc[mask, 'txt'] = (
                profile_table.loc[mask, 'txt']
                .str.replace(
                    "The patient declares she does not smoke.",
                    "The patient smokes.",
                    regex=False
                )
            )

            self.logger.info(f"Fixed smoking inconsistency for {mask.sum()} patients")

        except Exception as e:
            self.logger.warning(f"Could not fix smoking inconsistency: {e}")

        return profile_table

    def add_prescription_text(self, df: pd.DataFrame, prescription_df: pd.DataFrame) -> pd.DataFrame:
        """Add prescription text to the dataset."""
        tmp_table = df.join(prescription_df, on='NUM_GROSSESSE')

        # Count missing prescriptions
        missing_count = tmp_table[tmp_table['txt'].isnull()].shape[0]
        self.logger.info(f"Patients with missing prescriptions: {missing_count}")

        # Fill missing prescriptions
        tmp_table['txt'] = tmp_table['txt'].fillna("").astype(str).apply(
            lambda x: ("\nThe registered prescriptions are: " + x) if x.strip()
            else "\nNo prescriptions available."
        )

        return tmp_table

    def add_hospitalization_text(self, df: pd.DataFrame, hospitalization_df: pd.DataFrame) -> pd.DataFrame:
        """Add hospitalization text to the dataset."""
        tmp_table = df.join(hospitalization_df, on='NUM_GROSSESSE', rsuffix='_right')

        tmp_table['txt'] = tmp_table.apply(
            lambda row: row['txt'] + (
                "\nThe registered hospitalizations are: " + row['txt_right']
                if pd.notna(row['txt_right'])
                else "\nNo hospitalizations registered."
            ),
            axis=1
        )

        tmp_table.drop(columns=['txt_right'], inplace=True, errors='ignore')
        return tmp_table


class EfemerisDatasetPipeline:
    """Main pipeline for EFEMERIS dataset splitting and analysis."""

    def __init__(self, config: SplittingConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize processors
        self.malformation_processor = MalformationProcessor(config)
        self.profile_processor = ProfileProcessor(config)
        self.prescription_processor = PrescriptionProcessor(config)
        self.hospitalization_processor = HospitalizationProcessor(config)

        # Initialize other components
        self.splitter = DatasetSplitter(config)
        self.text_processor = TextDataProcessor(config)

        # Ensure output directories exist
        self._create_output_directories()

    def _create_output_directories(self):
        """Create necessary output directories."""
        for variation in self.config.variation_names:
            for language in self.config.languages:
                for split in ['train', 'dev', 'test']:
                    output_dir = Path(self.config.root_new_db) / variation / f"{language}_random_{split}"
                    output_dir.mkdir(parents=True, exist_ok=True)

    def prepare_main_table(self) -> pd.DataFrame:
        """Prepare the main table with profile and malformation data."""
        # Load and process profile data
        profile_table = self.profile_processor.process(self.config.languages[0])

        # Load and process malformation data
        malformation_table = self.malformation_processor.process()

        # Merge profile with malformation data
        main_table = profile_table.set_index('ID').join(malformation_table)
        main_table['MALFO_MAJ'] = main_table['MALFO_MAJ'].fillna(0).astype(int)

        self.logger.info(f"Prepared main table: {main_table.shape}")
        return main_table

    def create_random_splits_all(self, main_table: pd.DataFrame, trimester: int):
        """Create random splits for all patients with prescriptions."""
        # Filter patients with prescriptions
        presc_table = self.prescription_processor.process(self.config.languages[0], trimester)
        # breakpoint()
        # filtered_table = main_table.join(presc_table, on='NUM_GROSSESSE')
        # filtered_table = filtered_table[~filtered_table['txt'].isnull()]
        # filtered_table.drop(columns=['txt'], inplace=True)
        filtered_table = main_table.merge(presc_table, left_on='NUM_GROSSESSE', right_index=True, how='inner')
        filtered_table.drop(columns=['txt_y'], inplace=True, errors='ignore')
        if 'txt_x' in filtered_table.columns:
            filtered_table.rename(columns={'txt_x': 'txt'}, inplace=True)

        # Keep only patients with non-empty prescriptions
        filtered_table = filtered_table[filtered_table['txt'].notna() & (filtered_table['txt'].str.strip() != "")]
        self.logger.info(f"Filtered table with prescriptions: {filtered_table.shape}")

        # Create splits
        return self._create_and_save_splits(filtered_table, trimester, 'all')

    def create_random_splits_hosp_only(self, main_table: pd.DataFrame, trimester: int):
        """Create random splits for patients with both prescriptions and hospitalizations."""
        # Filter patients with prescriptions
        presc_table = self.prescription_processor.process(self.config.languages[0], trimester)
        filtered_table = main_table.merge(presc_table, left_on='NUM_GROSSESSE', right_index=True, how='inner')
        filtered_table.drop(columns=['txt_y'], inplace=True, errors='ignore')
        if 'txt_x' in filtered_table.columns:
            filtered_table.rename(columns={'txt_x': 'txt'}, inplace=True)

        hosp_table = self.hospitalization_processor.process(self.config.languages[0], trimester)
        filtered_table = filtered_table.merge(hosp_table, left_on='NUM_GROSSESSE', right_index=True, how='inner')
        filtered_table.drop(columns=['txt_y'], inplace=True, errors='ignore')
        if 'txt_x' in filtered_table.columns:
            filtered_table.rename(columns={'txt_x': 'txt'}, inplace=True)

        # Keep only patients with non-empty hospitalizations
        filtered_table = filtered_table[filtered_table['txt'].notna() & (filtered_table['txt'].str.strip() != "")]
        self.logger.info(f"Filtered table with hospitalizations: {filtered_table.shape}")

        # Create splits
        return self._create_and_save_splits(filtered_table, trimester, 'only_hosp')

    def _create_and_save_splits(self, table: pd.DataFrame, trimester: int, variation_name: str):
        """Create and save train/dev/test splits for a given variation."""
        train, dev, test = self.splitter.create_stratified_splits(table)

        # Initialize summary tracking
        summary_stats = {
            'variation': variation_name,
            'languages': {},
            'total_original': len(table)
        }

        for language in self.config.languages:
            # Load profile information
            profile_table = self.profile_processor.process(language)
            profile_table = self.text_processor.fix_smoking_inconsistency(profile_table, language)
            profile_table.rename(columns={'txt': 'profile'}, inplace=True)
            profile_table = profile_table[['NUM_GROSSESSE', 'profile']]

            summary_stats['languages'][language] = {}

            for split_name, split_data in zip(['train', 'dev', 'test'], [train, dev, test]):
                self.logger.info(f"Processing {variation_name} - {split_name} - {language}")

                summary_stats['languages'][language][split_name] = {
                    'original_count': len(split_data),
                    'trimesters': {}
                }

                # Create prescription-only variant
                presc_count = self._create_prescription_variant(
                    split_data, profile_table, language, trimester,
                    variation_name, split_name
                )

                # Create prescription + hospitalization variant
                combined_count = self._create_combined_variant(
                    split_data, profile_table, language, trimester,
                    variation_name, split_name
                )

                summary_stats['languages'][language][split_name]['trimesters'][trimester] = {
                    'prescription_only': presc_count,
                    'prescription_hosp': combined_count
                }

        # Print summary for this variation
        self._print_variation_summary(summary_stats)
        return summary_stats

    def _create_prescription_variant(self, split_data: pd.DataFrame, profile_table: pd.DataFrame,
                                     language: str, trimester: int, variation_name: str, split_name: str):
        """Create prescription-only variant of the dataset."""
        # Load prescription data
        presc_table = self.prescription_processor.process(language, trimester)

        # Merge data - use merge since presc_table has NUM_GROSSESSE as index
        tmp_table = split_data.merge(presc_table, left_on='NUM_GROSSESSE', right_index=True, how='inner')

        tmp_table.drop(columns=['txt_x'], inplace=True, errors='ignore')
        if 'txt_y' in tmp_table.columns:
            tmp_table.rename(columns={'txt_y': 'txt'}, inplace=True)

        # Filter out patients with no prescriptions
        tmp_table = tmp_table[tmp_table['txt'].notna() & (tmp_table['txt'].str.strip() != "")]

        # Add prescription text header
        tmp_table['txt'] = tmp_table['txt'].apply(
            lambda x: "\nThe registered prescriptions are: " + x
        )

        # Add profile information
        tmp_table = tmp_table.merge(profile_table, on='NUM_GROSSESSE', how='inner')
        tmp_table['txt'] = tmp_table['profile'] + tmp_table['txt']
        tmp_table.drop(columns=['profile'], inplace=True)

        # Save to file
        output_file = Path(
            self.config.root_new_db) / variation_name / f"{language}_random_{split_name}" / f"txt_presc_t{trimester}.csv"
        tmp_table.to_csv(output_file, index=True, sep=';')
        self.logger.info(f"Saved prescription variant: {output_file}, samples: {tmp_table.shape[0]}")

        return tmp_table.shape[0]  # Return count for summary

    def _create_combined_variant(self, split_data: pd.DataFrame, profile_table: pd.DataFrame,
                                 language: str, trimester: int, variation_name: str, split_name: str):
        """Create prescription + hospitalization variant of the dataset."""
        # Load prescription data
        presc_table = self.prescription_processor.process(language, trimester)

        # Merge with prescription data - use merge since presc_table has NUM_GROSSESSE as index
        tmp_table = split_data.merge(presc_table, left_on='NUM_GROSSESSE', right_index=True, how='inner')

        tmp_table.drop(columns=['txt_x'], inplace=True, errors='ignore')
        if 'txt_y' in tmp_table.columns:
            tmp_table.rename(columns={'txt_y': 'txt'}, inplace=True)

        # Filter out patients with no prescriptions
        tmp_table = tmp_table[tmp_table['txt'].notna() & (tmp_table['txt'].str.strip() != "")]

        # Add prescription text header
        tmp_table['prescription_txt'] = tmp_table['txt'].apply(
            lambda x: "\nThe registered prescriptions are: " + x
        )
        tmp_table = tmp_table.drop(columns=['txt'])

        # Add profile information
        tmp_table = tmp_table.merge(profile_table, on='NUM_GROSSESSE', how='inner')

        # Load and add hospitalization data
        hosp_table = self.hospitalization_processor.process(language, trimester)
        tmp_table = tmp_table.merge(hosp_table, left_on='NUM_GROSSESSE', right_index=True, how='left')
        # breakpoint()
        # Fixed: Cleaner text combination
        tmp_table['txt'] = tmp_table['profile'] + tmp_table['prescription_txt']

        # Handle hospitalization text
        tmp_table['txt'] = tmp_table.apply(
            lambda row: row['txt'] + (
                "\nThe registered hospitalizations are: " + row['txt_hosp']
                if pd.notna(row.get('txt_hosp')) and str(row.get('txt_hosp')).strip()
                else "\nNo hospitalizations registered."
            ),
            axis=1
        )

        # Clean up columns
        tmp_table = tmp_table[['NUM_GROSSESSE', 'MALFO_MAJ', 'txt']]

        # Save to file
        output_file = Path(
            self.config.root_new_db) / variation_name / f"{language}_random_{split_name}" / f"txt_presc_hosp_t{trimester}.csv"
        tmp_table.to_csv(output_file, index=True, sep=';')
        self.logger.info(f"Saved combined variant: {output_file}, samples: {tmp_table.shape[0]}")

        return tmp_table.shape[0]

    def _print_variation_summary(self, summary_stats: Dict):
        """Print summary statistics for a variation."""
        variation = summary_stats['variation']
        self.logger.info(f"\n{'=' * 60}")
        self.logger.info(f"SUMMARY FOR VARIATION: {variation.upper()}")
        self.logger.info(f"{'=' * 60}")
        self.logger.info(f"Original dataset size: {summary_stats['total_original']:,} patients")

        for language, lang_data in summary_stats['languages'].items():
            self.logger.info(f"\nLanguage: {language.upper()}")
            self.logger.info(f"{'-' * 40}")

            for split_name, split_data in lang_data.items():
                self.logger.info(f"\n{split_name.upper()}:")
                self.logger.info(f"  Original split size: {split_data['original_count']:,} patients")

                for trimester, trim_data in split_data['trimesters'].items():
                    presc_count = trim_data['prescription_only']
                    combined_count = trim_data['prescription_hosp']

                    presc_pct = (presc_count / split_data['original_count'] * 100) if split_data['original_count'] > 0 else 0
                    combined_pct = (combined_count / split_data['original_count'] * 100) if split_data['original_count'] > 0 else 0

                    self.logger.info(f"    Trimester {trimester}:")
                    self.logger.info(f"      Prescription-only: {presc_count:,} ({presc_pct:.1f}%)")
                    self.logger.info(f"      Prescription+Hosp: {combined_count:,} ({combined_pct:.1f}%)")

    def _print_final_summary(self, all_summaries: List[Dict]):
        """Print final summary across all variations."""
        self.logger.info(f"\n{'=' * 80}")
        self.logger.info(f"FINAL SUMMARY - ALL VARIATIONS")
        self.logger.info(f"{'=' * 80}")

        for summary in all_summaries:
            variation = summary['variation']
            self.logger.info(f"\nVariation: {variation}")

            for language, lang_data in summary['languages'].items():
                # Calculate totals across all trimesters for this language
                train_total = sum(
                    [trim_data['prescription_only'] for trim_data in lang_data['train']['trimesters'].values()])
                dev_total = sum(
                    [trim_data['prescription_only'] for trim_data in lang_data['dev']['trimesters'].values()])
                test_total = sum(
                    [trim_data['prescription_only'] for trim_data in lang_data['test']['trimesters'].values()])

                grand_total = train_total + dev_total + test_total

                if grand_total > 0:
                    train_pct = (train_total / grand_total * 100)
                    dev_pct = (dev_total / grand_total * 100)
                    test_pct = (test_total / grand_total * 100)

                    self.logger.info(f"  {language.upper()} - Prescription-only datasets:")
                    self.logger.info(f"    Total samples: {grand_total:,}")
                    self.logger.info(f"    Train: {train_total:,} ({train_pct:.1f}%)")
                    self.logger.info(f"    Dev:   {dev_total:,} ({dev_pct:.1f}%)")
                    self.logger.info(f"    Test:  {test_total:,} ({test_pct:.1f}%)")

                # Calculate totals for combined datasets
                train_combined = sum(
                    [trim_data['prescription_hosp'] for trim_data in lang_data['train']['trimesters'].values()])
                dev_combined = sum(
                    [trim_data['prescription_hosp'] for trim_data in lang_data['dev']['trimesters'].values()])
                test_combined = sum(
                    [trim_data['prescription_hosp'] for trim_data in lang_data['test']['trimesters'].values()])

                grand_combined = train_combined + dev_combined + test_combined

                if grand_combined > 0:
                    train_pct_c = (train_combined / grand_combined * 100)
                    dev_pct_c = (dev_combined / grand_combined * 100)
                    test_pct_c = (test_combined / grand_combined * 100)

                    self.logger.info(f"  {language.upper()} - Prescription+Hospitalization datasets:")
                    self.logger.info(f"    Total samples: {grand_combined:,}")
                    self.logger.info(f"    Train: {train_combined:,} ({train_pct_c:.1f}%)")
                    self.logger.info(f"    Dev:   {dev_combined:,} ({dev_pct_c:.1f}%)")
                    self.logger.info(f"    Test:  {test_combined:,} ({test_pct_c:.1f}%)")

        self.logger.info(f"\n{'=' * 80}")
        self.logger.info(f"DATASET GENERATION COMPLETED SUCCESSFULLY!")
        self.logger.info(f"{'=' * 80}")


    def run_complete_pipeline(self):
        """Run the complete pipeline for dataset splitting."""
        self.logger.info("Starting EFEMERIS dataset splitting pipeline...")

        try:
            # Prepare main table
            main_table = self.prepare_main_table()
            all_summaries = []
            # breakpoint()
            # Create random splits for all patients
            self.logger.info("Creating random splits for all patients...")
            summary1 = self.create_random_splits_all(main_table, trimester=1)
            all_summaries.append(summary1)
            summary2 = self.create_random_splits_all(main_table, trimester=3)
            all_summaries.append(summary2)

            self._print_final_summary(all_summaries)

            # Create random splits for hospitalization-only patients
            # self.logger.info("Creating random splits for hospitalization-only patients...")
            # self.create_random_splits_hosp_only(main_table, trimester=1)

            self.logger.info("Dataset splitting pipeline completed successfully!")

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise


def main():
    # Create configuration
    config = SplittingConfig()
    # Initialize pipeline
    pipeline = EfemerisDatasetPipeline(config)
    # Run complete splitting pipeline
    pipeline.run_complete_pipeline()

    # Custom configuration
    config_custom = SplittingConfig(
        root_new_db='/deepia/inutero/efemeris/data/efemeris_text/simple',
        languages=['en'],
        trimesters=[1, 3],
        test_size=0.2,

    )
    config_custom.files['profile'] = 'simple_txt_profilegeo_{lang}.csv'
    config_custom.files['prescription_t{trim}'] = 'simple_txt_prescriptions_t{trim}_{lang}.csv'
    pipeline_custom = EfemerisDatasetPipeline(config_custom)
    pipeline_custom.run_complete_pipeline()


if __name__ == '__main__':
    main()

