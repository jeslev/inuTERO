"""
Transformer encoder models pipeline for text classification.

This module provides training pipelines for transformer-based models with
customizable training strategies and evaluation.

This version use Batches with at least one positive sample (oversampling)
"""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset as TorchDataset, DataLoader, Sampler
from datasets import Dataset, load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    IntervalStrategy,
)
from tqdm import tqdm
import sys
from evaluation_utils import (
    BaseConfig, BootstrapEvaluator, ResultsManager,
    DatasetUtils, MetricsComputer
)

# Disable tokenizer parallelism to avoid warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"


@dataclass
class EncoderConfig(BaseConfig):
    """Configuration for transformer encoder pipeline."""
    dataset_name: str = ""
    model_name: str = "bert-base-uncased"
    text_column: str = "text"
    label_column: str = "label"
    max_length: int = 512
    learning_rate: float = 5e-5
    num_epochs: int = 3
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    fp16: bool = True
    bf16: bool = False
    trainer_type: str = "default"
    early_stopping_patience: int = 3
    eval_steps_ratio: float = 0.5
    save_total_limit: int = 2
    resume_from_checkpoint: bool = True
    balance_data: bool = False
    balance_method: str = "undersample"


class EncoderDataset(TorchDataset):
    """Dataset that works with variable-length sequences."""

    def __init__(self, tokenized_data: List[Dict[str, Any]], labels: List[int]):
        self.tokenized_data = tokenized_data
        self.labels = labels

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Get the tokenized data for this example
        item = {
            'input_ids': torch.tensor(self.tokenized_data[idx]['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(self.tokenized_data[idx]['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

        # Add token_type_ids if present
        if 'token_type_ids' in self.tokenized_data[idx]:
            item['token_type_ids'] = torch.tensor(self.tokenized_data[idx]['token_type_ids'], dtype=torch.long)

        return item

    def __len__(self) -> int:
        return len(self.labels)



class DataProcessor:
    """Simplified data loading and preprocessing."""

    def __init__(self, config: EncoderConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)#, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def fast_tokenize(self, texts: List[str], labels: np.ndarray, split_name: str) -> EncoderDataset:
        """Fast tokenization using datasets library."""
        print(f"Tokenizing {len(texts)} {split_name} samples...")

        # Create temporary dataset
        temp_dataset = Dataset.from_dict({
            self.config.text_column: texts,
            self.config.label_column: labels.tolist()
        })

        def tokenize_function(examples):
            return self.tokenizer(
                examples[self.config.text_column],
                truncation=True,
                max_length=self.config.max_length,
                # No padding here - let data collator handle it
            )

        # Fast parallel tokenization
        tokenized = temp_dataset.map(
            tokenize_function,
            batched=True,
            batch_size=1000,
            num_proc=16,  # Use multiple cores
            desc=f"Tokenizing {split_name}",
            remove_columns=[self.config.text_column]  # Remove text, keep labels
        )

        # Convert to list of dictionaries (don't convert to tensors yet)
        tokenized_data = []
        for i in range(len(tokenized)):
            item = {
                'input_ids': tokenized[i]['input_ids'],
                'attention_mask': tokenized[i]['attention_mask']
            }
            # Add token_type_ids if present
            if 'token_type_ids' in tokenized.column_names:
                item['token_type_ids'] = tokenized[i]['token_type_ids']
            tokenized_data.append(item)

        labels_list = tokenized[self.config.label_column]
        return EncoderDataset(tokenized_data, labels_list)


    def load_and_prepare_data(self) -> Dict[str, EncoderDataset]:
        """Load and prepare datasets."""
        print(f"Loading dataset: {self.config.dataset_name}")
        dataset = load_from_disk(self.config.dataset_name)

        prepared_data = {}
        dataset_utils = DatasetUtils()

        for split in ['train', 'val', 'test']:
            if split not in dataset:
                continue

            split_dataset = dataset[split]
            # texts = list(split_dataset[self.config.text_column])

            # Check for none
            texts = [text if text is not None else "No prescriptions."
                     for text in split_dataset[self.config.text_column]]

            labels = np.array(split_dataset[self.config.label_column])

            # Balance training data if requested
            if split == 'train' and self.config.balance_data:
                print(f"Balancing training data using {self.config.balance_method}")
                texts, labels = dataset_utils.balance_dataset(
                    texts, labels, method=self.config.balance_method,
                    random_state=self.config.random_state
                )
                print(f"After balancing: {len(texts)} samples")

            # Create dataset
            prepared_data[split] = self.fast_tokenize(texts, labels, split)

            # Print dataset info
            print(f"{split} set: {len(labels)} samples, {np.sum(labels)} positive")

            # Print sample for verification (train only)
            if split == 'train':
                sample_text = self.tokenizer.decode(
                    prepared_data[split].tokenized_data[0]['input_ids'][:100],
                    skip_special_tokens=True
                )
                print(f"Sample text: {sample_text}...")

        return prepared_data

    def get_data_collator(self) -> DataCollatorWithPadding:
        """Get data collator for dynamic padding."""
        return DataCollatorWithPadding(self.tokenizer)


class AtLeastOnePositiveBatchSampler(Sampler):
    """
    Batch sampler that guarantees at least one positive example per batch.
    Works with any dataset that has 'labels' as a list or np.ndarray.
    """
    def __init__(self, labels, batch_size: int, random_state: int = 42):
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.random_state = random_state

        # Indices for positives and negatives
        self.pos_indices = np.where(self.labels == 1)[0]
        self.neg_indices = np.where(self.labels == 0)[0]

        if len(self.pos_indices) == 0:
            raise ValueError("No positive samples found in labels!")

        np.random.seed(self.random_state)

    def __iter__(self):
        pos_indices = np.random.permutation(self.pos_indices)
        neg_indices = np.random.permutation(self.neg_indices)
        pos_ptr, neg_ptr = 0, 0

        while neg_ptr < len(neg_indices):
            # Always take one positive
            batch_pos = [pos_indices[pos_ptr % len(pos_indices)]]
            pos_ptr += 1

            # Fill the rest of the batch with negatives
            batch_neg_count = self.batch_size - len(batch_pos)
            batch_neg = neg_indices[neg_ptr:neg_ptr + batch_neg_count].tolist()
            neg_ptr += batch_neg_count

            # Combine and shuffle
            batch = batch_pos + batch_neg
            np.random.shuffle(batch)
            yield batch

    def __len__(self):
        return int(np.ceil(len(self.labels) / self.batch_size))


class MyTrainerBatch(Trainer):
    def get_train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_sampler=AtLeastOnePositiveBatchSampler(
                labels=self.train_dataset.labels,
                batch_size=self.args.train_batch_size
            ),
            collate_fn=self.data_collator
        )



class TransformerTrainer:
    """Main trainer class for transformer models."""

    def __init__(self, config: EncoderConfig):
        self.config = config
        config.output_dir = config.output_dir+"_batch"
        self.data_processor = DataProcessor(config)
        self.results_manager = ResultsManager(config.output_dir)
        self.evaluator = BootstrapEvaluator(random_state=config.random_state)

        # Set random seeds
        torch.manual_seed(config.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.random_state)

    def _create_compute_metrics_fn(self):
        """Create metrics computation function for trainer."""
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
            metrics = MetricsComputer.compute_basic_metrics(predictions, labels)
            return {
                "auroc": metrics['auroc'],
                "auprc": metrics['auprc'],
                "f1": metrics['f1'],
                "accuracy": metrics['accuracy']
            }
        return compute_metrics

    def _setup_training_args(self, train_dataset_size: int) -> TrainingArguments:
        """Setup training arguments."""
        steps_per_epoch = train_dataset_size // (
                self.config.batch_size * self.config.gradient_accumulation_steps
        )
        eval_steps = max(int(steps_per_epoch * self.config.eval_steps_ratio), 1)

        model_name_safe = self.config.model_name.replace("/", "_")

        output_dir = Path(self.config.output_dir) / "checkpoints" / f"{model_name_safe}_lr_{str(self.config.learning_rate)}_bs_{str(self.config.batch_size)}_data_{self.config.dataset_name.split('/')[-1]}"

        return TrainingArguments(
            output_dir=str(output_dir),
            eval_strategy=IntervalStrategy.STEPS,
            eval_steps=eval_steps,
            save_steps=eval_steps,
            save_total_limit=self.config.save_total_limit,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size * 2,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            num_train_epochs=self.config.num_epochs,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            logging_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="auprc",
            greater_is_better=True,
            report_to="tensorboard",
            dataloader_num_workers=16,
            dataloader_pin_memory=True,
        )

    def _create_trainer(self, model, train_dataset, eval_dataset, training_args) -> Trainer:
        """Create trainer."""
        compute_metrics_fn = self._create_compute_metrics_fn()
        data_collator = self.data_processor.get_data_collator()
        callbacks = [EarlyStoppingCallback(early_stopping_patience=self.config.early_stopping_patience)]

        return MyTrainerBatch(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics_fn,
            data_collator=data_collator,
            callbacks=callbacks,
        )

    def train_model(self, datasets: Dict[str, EncoderDataset]) -> Tuple[Trainer, Dict[str, Any]]:
        """Train the transformer model."""
        print(f"Loading model: {self.config.model_name}")

        if "modernbert" in self.config.model_name.lower():
            model = AutoModelForSequenceClassification.from_pretrained(
                self.config.model_name,
                num_labels=2,
                attn_implementation="flash_attention_2",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                # local_files_only=True
            )
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                self.config.model_name,
                num_labels=2,
                # local_files_only=True
            )


        # Setup training
        training_args = self._setup_training_args(len(datasets['train']))
        trainer = self._create_trainer(
            model, datasets['train'], datasets['val'], training_args
        )

        # Print training info
        print(f"Training info:")
        print(f"  Total training samples: {len(datasets['train'])}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Epochs: {self.config.num_epochs}")

        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name()}")

        # Train model
        print("Starting training...")
        train_result = trainer.train(resume_from_checkpoint=self.config.resume_from_checkpoint)
        trainer.save_model(training_args.output_dir)

        return trainer, train_result.metrics

    def evaluate_model(self, trainer: Trainer, datasets: Dict[str, EncoderDataset]) -> Tuple[
        Dict[str, Any], pd.DataFrame]:
        """Evaluate model with bootstrap metrics."""
        print("Evaluating model...")
        results = {}
        predictions_data = {}

        for split in ['val', 'test']:
            if split not in datasets:
                continue

            print(f"Evaluating on {split} set...")
            predictions = trainer.predict(datasets[split])
            logits = predictions.predictions
            y_pred = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
            y_true = np.array(datasets[split].labels)


            predictions_data[split] = {
                'predictions': y_pred,
                'labels': y_true
            }

            results[split] = self.evaluator.evaluate_single_task(y_pred, y_true)
            metrics = results[split]['point_estimates']
            print(f"  {split} - AUC-ROC: {metrics['auroc']:.4f}, "
                  f"AUC-PRC: {metrics['auprc']:.4f}, F1: {metrics['f1']:.4f}")

        # Create predictions DataFrame
        dataset_utils = DatasetUtils()
        predictions_df = dataset_utils.create_predictions_dataframe(
            predictions_data, model_name=f"{self.config.model_name}_encoder"
        )

        return results, predictions_df

    def run(self) -> Dict[str, Any]:
        """Run the complete encoder training pipeline."""
        print(f"Starting Transformer Encoder Pipeline")
        print(f"Config: {self.config}")

        # Load and prepare data
        datasets = self.data_processor.load_and_prepare_data()

        # Train model
        trainer, train_metrics = self.train_model(datasets)

        # Evaluate model
        eval_results, predictions_df = self.evaluate_model(trainer, datasets)

        # Create experiment name
        # experiment_name = self.results_manager.create_experiment_name(
        #     self.config,
        #     f"{self.config.model_name.replace('/', '_')}_encoder",
        #     self.config.dataset_name
        # )

        # Prepare results
        results_data = {
            'config': self.config.to_dict(),
            'train_metrics': train_metrics,
            'evaluation_results': eval_results,
            'model_type': 'transformer_encoder',
            'model_name': self.config.model_name
        }

        # Save results
        model_data = {
            'model_path': trainer.args.output_dir,
            'tokenizer': self.data_processor.tokenizer,
            'config': self.config
        }

        # model_path = self.results_manager.save_model(model_data, experiment_name)
        predictions_path = self.results_manager.save_predictions(predictions_df,  trainer.args.output_dir)
        results_path = self.results_manager.save_results(results_data,  trainer.args.output_dir)

        # Print results summary
        print(f"\n=== Results Summary ===")
        for split, split_results in eval_results.items():
            bootstrap_stats = split_results['bootstrap_stats']
            print(f"\n{split.upper()} Set:")
            for metric, stats in bootstrap_stats.items():
                print(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f} "
                      f"[{stats['ci_lower']:.4f}, {stats['ci_upper']:.4f}]")

        print(f"\nFiles saved:")
        print(f"  Model: {trainer.args.output_dir}")
        print(f"  Predictions: {predictions_path}")
        print(f"  Results: {results_path}")

        return results_data


class EncoderPredictor:
    """Make predictions with trained encoder models."""

    def __init__(self, model_path: str, config: EncoderConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)#, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)#, local_files_only=True)
        self.model.eval()

        if torch.cuda.is_available():
            self.model.cuda()

    def predict(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Make predictions on new texts."""
        predictions = []

        for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
            batch_texts = texts[i:i + batch_size]

            encodings = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=self.config.max_length,
                return_tensors='pt'
            )

            if torch.cuda.is_available():
                encodings = {k: v.cuda() for k, v in encodings.items()}

            with torch.no_grad():
                outputs = self.model(**encodings)
                probs = torch.softmax(outputs.logits, dim=1)[:, 1]
                predictions.extend(probs.cpu().numpy())

        return np.array(predictions)


def load_config_from_yaml(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file with proper type conversion."""
    import yaml

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if config_path.suffix.lower() not in ['.yml', '.yaml']:
        raise ValueError(f"Config file must be YAML format (.yml or .yaml), got: {config_path.suffix}")

    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    # Validate required fields
    if 'dataset_name' not in config_dict or not config_dict['dataset_name']:
        raise ValueError("'dataset_name' must be specified in the config file")

    # Ensure proper type conversion for numeric fields
    numeric_fields = {
        'learning_rate': float,
        'warmup_ratio': float,
        'weight_decay': float,
        'eval_steps_ratio': float,
        'max_length': int,
        'num_epochs': int,
        'batch_size': int,
        'gradient_accumulation_steps': int,
        'early_stopping_patience': int,
        'save_total_limit': int,
        'random_state': int
    }

    for field, field_type in numeric_fields.items():
        if field in config_dict:
            try:
                config_dict[field] = field_type(config_dict[field])
            except (ValueError, TypeError) as e:
                raise ValueError(f"Invalid value for {field}: {config_dict[field]}. Expected {field_type.__name__}.")

    # Boolean fields
    boolean_fields = ['fp16', 'bf16', 'resume_from_checkpoint', 'balance_data']
    for field in boolean_fields:
        if field in config_dict:
            if isinstance(config_dict[field], str):
                config_dict[field] = config_dict[field].lower() in ['true',  '1', 'yes', 'on']
            else:
                config_dict[field] = bool(config_dict[field])

    return config_dict


def create_config_from_yaml(config_path: str) -> EncoderConfig:
    """Create EncoderConfig from YAML file."""
    config_dict = load_config_from_yaml(config_path)

    # Validate trainer_type
    if 'trainer_type' in config_dict:
        valid_trainer_types = ['default', 'weighted']
        if config_dict['trainer_type'] not in valid_trainer_types:
            raise ValueError(f"trainer_type must be one of {valid_trainer_types}, got: {config_dict['trainer_type']}")

    # Validate balance_method
    if 'balance_method' in config_dict:
        valid_balance_methods = ['undersample', 'oversample']
        if config_dict['balance_method'] not in valid_balance_methods:
            raise ValueError(
                f"balance_method must be one of {valid_balance_methods}, got: {config_dict['balance_method']}")

    return EncoderConfig(**config_dict)


def save_example_config(output_path: str = "config/encoder_config_example.yaml"):
    """Save an example configuration file for encoder models."""
    import yaml

    example_config = {
        # Dataset configuration
        'dataset_name': 'your_dataset_name_or_path',
        'text_column': 'text',
        'label_column': 'label',

        # Model configuration
        'model_name': 'bert-base-uncased',
        'max_length': 512,

        # Training configuration
        'learning_rate': 2e-5,
        'num_epochs': 3,
        'batch_size': 16,
        'gradient_accumulation_steps': 1,
        'warmup_ratio': 0.1,
        'weight_decay': 0.01,
        'fp16': True,
        'bf16': False,

        # Trainer configuration
        'trainer_type': 'default',
        'early_stopping_patience': 3,
        'eval_steps_ratio': 0.5,
        'save_total_limit': 2,
        'resume_from_checkpoint': True,

        # Data preprocessing
        'balance_data': False,
        'balance_method': 'undersample',

        # Output configuration
        'output_dir': 'results/encoder_models',
        'random_state': 42
    }

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(example_config, f, default_flow_style=False, indent=2)

    print(f"Example encoder configuration saved to: {output_path}")

def main():
    """Main function with YAML configuration support."""

    # Handle different ways the script might be called

    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        # No config provided, show help and create example
        print("Encoder Models Training Pipeline")
        print("=" * 40)
        print("Usage: python encoder_models.py <config_file.yaml>")
        print("\nCreating example configuration file...")
        save_example_config()
        print("\nEdit the example configuration file and run:")
        print("  python encoder_models.py encoder_config_example.yaml")
        return


    # Load and validate configuration
    print(f"Loading configuration from: {config_path}")
    config = create_config_from_yaml(config_path)
    # Print configuration
    print("\nConfiguration loaded successfully:")
    print("-" * 50)
    config_dict = config.to_dict()
    for section, params in [
        ("Dataset", ["dataset_name", "text_column", "label_column"]),
        ("Model", ["model_name", "max_length"]),
        ("Training", ["learning_rate", "num_epochs", "batch_size", "gradient_accumulation_steps"]),
        ("Trainer", ["trainer_type", "early_stopping_patience", "eval_steps_ratio"]),
        ("Data", ["balance_data", "balance_method"]),
        ("Output", ["output_dir", "random_state"])
    ]:
        print(f"\n{section}:")
        for param in params:
            if param in config_dict:
                print(f"  {param}: {config_dict[param]}")
    print("-" * 50)

    # Run pipeline
    print("\nStarting encoder training pipeline...")
    trainer = TransformerTrainer(config)
    results = trainer.run()

    print("\nTraining completed successfully!")



if __name__ == "__main__":
    main()
