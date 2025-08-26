import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import yaml
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import AutoTokenizer
from collections import defaultdict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig:
    """Configuration class for dataset creation and analysis."""
    # Base paths
    base_data_path: str = '/path/to/text_efemeris'
    output_base_path: str = '/path/to/datasets'

    # Dataset settings
    variation: str = 'all'  # 'all' or 'only_hosp'
    language: str = 'en'
    trimester: int = 1
    dataset_type: str = 'txt_presc'  # 'txt_presc' or 'txt_presc_hosp'

    # CSV reading parameters
    csv_params: Dict[str, Any] = field(default_factory=lambda: {
        'sep': ';',
        'encoding': 'utf-8'
    })

    # Column mapping
    column_mapping: Dict[str, str] = field(default_factory=lambda: {
        'NUM_GROSSESSE': 'id',
        'MALFO_MAJ': 'labels',
        'txt': 'text'
    })

    # Analysis settings
    tokenizer_name: str = 'bert-base-uncased'
    token_length_thresholds: List[int] = field(default_factory=lambda: [128, 256, 512, 1024])
    percentiles: List[float] = field(default_factory=lambda: [25, 75, 90, 95, 99])
    recommendation_percentile: float = 95.0

    @classmethod
    def from_yaml(cls, filepath: str) -> 'DatasetConfig':
        """Load configuration from YAML file."""
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def get_dataset_name(self) -> str:
        """Generate dataset name based on configuration."""
        return f"{self.variation}_{self.dataset_type}_t{self.trimester}_{self.language}"

    def get_file_pattern(self) -> str:
        """Generate file pattern for CSV files."""
        return f"{self.dataset_type}_t{self.trimester}.csv"


class BaseDatasetHandler(ABC):
    """Abstract base class for dataset handlers."""

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def read_csv(self, filepath: Path) -> pd.DataFrame:
        """Read CSV file with error handling and validation."""
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        try:
            df = pd.read_csv(filepath, **self.config.csv_params)
            self.logger.info(f"Successfully loaded {filepath.name}: {df.shape}")
            return df
        except Exception as e:
            self.logger.error(f"Error reading {filepath}: {e}")
            raise

    def validate_dataframe(self, df: pd.DataFrame, required_columns: List[str]) -> bool:
        """Validate that dataframe has required columns."""
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            self.logger.error(f"Missing required columns: {missing_columns}")
            return False
        return True


class DatasetCreator(BaseDatasetHandler):
    """Handles creation of HuggingFace datasets from CSV files."""

    def __init__(self, config: DatasetConfig):
        super().__init__(config)
        self.required_columns = list(self.config.column_mapping.keys())

    def process_csv_file(self, filepath: Path) -> Dataset:
        """Process a single CSV file and return a Dataset with renamed columns."""
        df = self.read_csv(filepath)

        if not self.validate_dataframe(df, self.required_columns):
            raise ValueError(f"Invalid dataframe structure in {filepath}")

        # Rename columns according to mapping
        df = df.rename(columns=self.config.column_mapping)

        # Select only the required columns (in case there are extra columns)
        target_columns = list(self.config.column_mapping.values())
        df = df[target_columns]

        # Basic data validation
        self._validate_data_quality(df, filepath)

        # Convert to Dataset
        dataset = Dataset.from_pandas(df)
        self.logger.info(f"Created dataset from {filepath.name}: {len(dataset)} samples")

        return dataset

    def _validate_data_quality(self, df: pd.DataFrame, filepath: Path):
        """Validate data quality and log warnings for potential issues."""
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.any():
            self.logger.warning(f"Missing values in {filepath.name}: {missing_counts.to_dict()}")

        # Check for empty text
        if 'text' in df.columns:
            empty_text = df['text'].isna() | (df['text'].str.strip() == '')
            if empty_text.any():
                self.logger.warning(f"Empty text entries in {filepath.name}: {empty_text.sum()}")

        # Check label distribution
        if 'labels' in df.columns:
            label_dist = df['labels'].value_counts()
            self.logger.info(f"Label distribution in {filepath.name}: {label_dist.to_dict()}")

    def create_dataset_dict(self, train_path: Path, val_path: Path, test_path: Path) -> DatasetDict:
        """Create a DatasetDict from three CSV files."""
        self.logger.info("Creating DatasetDict from CSV files...")

        # Process each CSV file
        train_dataset = self.process_csv_file(train_path)
        val_dataset = self.process_csv_file(val_path)
        test_dataset = self.process_csv_file(test_path)

        # Create DatasetDict
        dataset_dict = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })

        # Print summary
        total_samples = len(train_dataset) + len(val_dataset) + len(test_dataset)
        self.logger.info(f"Dataset created successfully!")
        self.logger.info(f"Train samples: {len(train_dataset)}")
        self.logger.info(f"Validation samples: {len(val_dataset)}")
        self.logger.info(f"Test samples: {len(test_dataset)}")
        self.logger.info(f"Total samples: {total_samples}")

        return dataset_dict

    def save_dataset(self, dataset_dict: DatasetDict, output_path: Path):
        """Save DatasetDict to disk."""
        self.logger.info(f"Saving DatasetDict to {output_path}...")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dataset_dict.save_to_disk(str(output_path))
        self.logger.info(f"Dataset saved successfully to {output_path}")


class TokenLengthAnalyzer(BaseDatasetHandler):
    """Analyzes token lengths in datasets."""

    def __init__(self, config: DatasetConfig):
        super().__init__(config)
        self.tokenizer = None
        self._load_tokenizer()

    def _load_tokenizer(self):
        """Load the tokenizer."""
        try:
            self.logger.info(f"Loading tokenizer: {self.config.tokenizer_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_name)
        except Exception as e:
            self.logger.error(f"Failed to load tokenizer {self.config.tokenizer_name}: {e}")
            raise

    def analyze_split(self, dataset: Dataset, split_name: str) -> Dict[str, Any]:
        """Analyze token lengths for a single dataset split."""
        self.logger.info(f"Analyzing {split_name} split...")

        token_lengths = []
        total_samples = len(dataset)

        for i, example in enumerate(dataset):
            if i % 1000 == 0 and i > 0:
                self.logger.info(f"  Processed {i}/{total_samples} examples...")

            try:
                # Tokenize the text
                text = str(example.get('text', ''))
                tokens = self.tokenizer.tokenize(text)
                token_lengths.append(len(tokens))
            except Exception as e:
                self.logger.warning(f"Error tokenizing example {i}: {e}")
                token_lengths.append(0)

        return self._calculate_statistics(token_lengths, split_name)

    def _calculate_statistics(self, token_lengths: List[int], split_name: str) -> Dict[str, Any]:
        """Calculate comprehensive statistics for token lengths."""
        token_lengths = np.array(token_lengths)

        # Basic statistics
        stats = {
            'count': len(token_lengths),
            'mean': float(np.mean(token_lengths)),
            'median': float(np.median(token_lengths)),
            'std': float(np.std(token_lengths)),
            'min': int(np.min(token_lengths)),
            'max': int(np.max(token_lengths)),
        }

        # Percentiles
        for percentile in self.config.percentiles:
            stats[f'percentile_{int(percentile)}'] = float(np.percentile(token_lengths, percentile))

        # Threshold analysis
        for threshold in self.config.token_length_thresholds:
            above_threshold = np.sum(token_lengths > threshold)
            stats[f'above_{threshold}_tokens'] = int(above_threshold)
            stats[f'above_{threshold}_tokens_pct'] = float((above_threshold / len(token_lengths)) * 100)

        # Log statistics
        self._log_statistics(stats, split_name)

        return {
            'statistics': stats,
            'token_lengths': token_lengths
        }

    def _log_statistics(self, stats: Dict[str, Any], split_name: str):
        """Log statistics in a formatted way."""
        self.logger.info(f"\n{split_name.upper()} SPLIT STATISTICS:")
        self.logger.info(f"  Sample count: {stats['count']:,}")
        self.logger.info(f"  Mean length: {stats['mean']:.1f} tokens")
        self.logger.info(f"  Median length: {stats['median']:.1f} tokens")
        self.logger.info(f"  Std deviation: {stats['std']:.1f}")
        self.logger.info(f"  Min length: {stats['min']} tokens")
        self.logger.info(f"  Max length: {stats['max']} tokens")

        for percentile in self.config.percentiles:
            value = stats[f'percentile_{int(percentile)}']
            self.logger.info(f"  {percentile}th percentile: {value:.1f} tokens")

        self.logger.info(f"\n  Texts above common thresholds:")
        for threshold in self.config.token_length_thresholds:
            count = stats[f'above_{threshold}_tokens']
            pct = stats[f'above_{threshold}_tokens_pct']
            self.logger.info(f"    > {threshold} tokens: {count:,} ({pct:.1f}%)")

    def analyze_dataset(self, dataset_dict: DatasetDict) -> Dict[str, Any]:
        """Analyze token lengths across all splits in the dataset."""
        results = {}

        for split_name, dataset in dataset_dict.items():
            results[split_name] = self.analyze_split(dataset, split_name)

        return results


class DatasetRecommendationEngine:
    """Provides recommendations based on token length analysis."""

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def get_recommended_max_length(self, analysis_results: Dict[str, Any]) -> int:
        """Get recommended maximum sequence length based on percentile across all splits."""
        all_lengths = []
        for split_data in analysis_results.values():
            all_lengths.extend(split_data['token_lengths'])

        recommended_length = int(np.percentile(all_lengths, self.config.recommendation_percentile))

        self.logger.info(f"\nRECOMMENDATIONS:")
        self.logger.info(f"Based on {self.config.recommendation_percentile}th percentile across all splits:")
        self.logger.info(f"  Recommended max_length: {recommended_length}")

        # Show how much data would be truncated at different lengths
        self._analyze_coverage(all_lengths)

        return recommended_length

    def _analyze_coverage(self, all_lengths: List[int]):
        """Analyze data coverage at common max_length values."""
        self.logger.info(f"\nData coverage at common max_length values:")

        for length in self.config.token_length_thresholds:
            coverage = (np.sum(np.array(all_lengths) <= length) / len(all_lengths)) * 100
            truncated = 100 - coverage
            self.logger.info(f"  max_length={length}: {coverage:.1f}% coverage, {truncated:.1f}% truncated")

    def generate_report(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a comprehensive analysis report."""
        recommended_length = self.get_recommended_max_length(analysis_results)

        # Aggregate statistics across splits
        total_samples = sum(split_data['statistics']['count'] for split_data in analysis_results.values())

        all_lengths = []
        all_labels = []
        for split_data in analysis_results.values():
            all_lengths.extend(split_data['token_lengths'])
            if 'labels' in split_data:
                all_labels.extend(split_data['labels'])

        # Calculate global class distribution
        global_class_stats = {}
        if all_labels:
            # Remove None values
            valid_labels = [label for label in all_labels if label is not None]
            if valid_labels:
                unique_labels, counts = np.unique(valid_labels, return_counts=True)
                total_valid = len(valid_labels)

                global_class_distribution = {}
                global_class_proportions = {}

                for label, count in zip(unique_labels, counts):
                    global_class_distribution[str(label)] = int(count)
                    global_class_proportions[str(label)] = float(count / total_valid * 100)

                global_class_stats = {
                    'class_distribution': global_class_distribution,
                    'class_proportions': global_class_proportions,
                    'missing_labels': len(all_labels) - len(valid_labels)
                }

        global_stats = {
            'total_samples': total_samples,
            'global_mean': float(np.mean(all_lengths)),
            'global_median': float(np.median(all_lengths)),
            'global_std': float(np.std(all_lengths)),
            'recommended_max_length': recommended_length,
            **global_class_stats
        }

        return {
            'global_statistics': global_stats,
            'split_statistics': {split: data['statistics'] for split, data in analysis_results.items()},
            'recommendations': {
                'max_length': recommended_length,
                'coverage_analysis': self._get_coverage_analysis(all_lengths)
            }
        }

    def _get_coverage_analysis(self, all_lengths: List[int]) -> Dict[int, Dict[str, float]]:
        """Get coverage analysis for different thresholds."""
        coverage_analysis = {}
        for length in self.config.token_length_thresholds:
            coverage = (np.sum(np.array(all_lengths) <= length) / len(all_lengths)) * 100
            coverage_analysis[length] = {
                'coverage_pct': coverage,
                'truncated_pct': 100 - coverage
            }
        return coverage_analysis


class DatasetPipeline:
    """Main pipeline for dataset creation and analysis."""

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize components
        self.creator = DatasetCreator(config)
        self.analyzer = TokenLengthAnalyzer(config)
        self.recommender = DatasetRecommendationEngine(config)

    def get_file_paths(self) -> Tuple[Path, Path, Path]:
        """Get file paths for train, validation, and test sets.

        Note: Only train split uses the configured trimester, dev and test always use t1.
        """
        base_path = Path(self.config.base_data_path)

        # Train uses the configured trimester
        train_file_pattern = f"{self.config.dataset_type}_t{self.config.trimester}.csv"
        # Dev and test always use t1
        dev_test_file_pattern = f"{self.config.dataset_type}_t1.csv"

        train_path = base_path / self.config.variation / f"{self.config.language}_random_train" / train_file_pattern
        val_path = base_path / self.config.variation / f"{self.config.language}_random_dev" / dev_test_file_pattern
        test_path = base_path / self.config.variation / f"{self.config.language}_random_test" / dev_test_file_pattern

        return train_path, val_path, test_path

    def get_output_path(self) -> Path:
        """Get output path for the dataset."""
        dataset_name = self.config.get_dataset_name()
        return Path(self.config.output_base_path) / dataset_name

    def create_dataset(self, save: bool = True) -> DatasetDict:
        """Create dataset from CSV files."""
        self.logger.info("Starting dataset creation pipeline...")

        try:
            # Get file paths
            train_path, val_path, test_path = self.get_file_paths()

            # Validate that all files exist
            missing_files = [path for path in [train_path, val_path, test_path] if not path.exists()]
            if missing_files:
                raise FileNotFoundError(f"Missing files: {[str(p) for p in missing_files]}")

            # Create dataset
            dataset_dict = self.creator.create_dataset_dict(train_path, val_path, test_path)

            # Save if requested
            if save:
                output_path = self.get_output_path()
                self.creator.save_dataset(dataset_dict, output_path)

            return dataset_dict

        except Exception as e:
            self.logger.error(f"Dataset creation failed: {e}")
            raise

    def load_dataset(self) -> DatasetDict:
        """Load existing dataset from disk."""
        output_path = self.get_output_path()
        if not output_path.exists():
            raise FileNotFoundError(f"Dataset not found at {output_path}")

        self.logger.info(f"Loading dataset from {output_path}")
        return load_from_disk(str(output_path))

    def analyze_dataset(self, dataset_dict: Optional[DatasetDict] = None) -> Dict[str, Any]:
        """Analyze token lengths in the dataset."""
        if dataset_dict is None:
            dataset_dict = self.load_dataset()

        self.logger.info("Starting token length analysis...")
        analysis_results = self.analyzer.analyze_dataset(dataset_dict)

        # Generate recommendations
        report = self.recommender.generate_report(analysis_results)

        return report

    def run_complete_pipeline(self, force_recreate: bool = False) -> Tuple[DatasetDict, Dict[str, Any]]:
        """Run the complete pipeline: create dataset and analyze it."""
        self.logger.info("Starting complete dataset pipeline...")

        try:
            # Check if dataset already exists
            output_path = self.get_output_path()

            if output_path.exists() and not force_recreate:
                self.logger.info(f"Dataset already exists at {output_path}, loading...")
                dataset_dict = self.load_dataset()
            else:
                if force_recreate and output_path.exists():
                    self.logger.info("Force recreating dataset...")
                dataset_dict = self.create_dataset(save=True)

            # Analyze the dataset
            analysis_report = self.analyze_dataset(dataset_dict)

            self.logger.info("Pipeline completed successfully!")
            return dataset_dict, analysis_report

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise


def main():
    """Example usage of the dataset pipeline."""

    config_t1 = DatasetConfig(
        base_data_path='/path/to/text_efemeris',
        output_base_path='/path/to/datasets',
        variation='all',
        language='en',
        trimester=1,
        dataset_type='txt_presc',
        tokenizer_name='answerdotai/ModernBERT-base'
    )

    # Create and run pipeline
    pipeline_t1 = DatasetPipeline(config_t1)

    try:
        # Run complete pipeline
        dataset, analysis = pipeline_t1.run_complete_pipeline(force_recreate=True)

        # Print first example
        print("\nFirst training example:")
        print(dataset['train'][0])

        # Print recommendations
        print(f"\nRecommended max_length: {analysis['recommendations']['max_length']}")

    except Exception as e:
        logger.error(f"Main execution failed: {e}")
        raise

    # Configuration for trimester 3 prescription data
    config_t3 = DatasetConfig(
        base_data_path='/path/to/text_efemeris',
        output_base_path='/path/to/datasets',
        variation='all',
        language='en',
        trimester=3,
        dataset_type='txt_presc',
        tokenizer_name='answerdotai/ModernBERT-base'
    )

    # Create and run pipeline for trimester 3
    pipeline_t3 = DatasetPipeline(config_t3)

    try:
        dataset_t3, analysis_t3 = pipeline_t3.run_complete_pipeline(force_recreate=True)
        print(f"\nTrimester 3 recommended max_length: {analysis_t3['recommendations']['max_length']}")

    except Exception as e:
        logger.error(f"Trimester 3 pipeline failed: {e}")


if __name__ == "__main__":
    main()