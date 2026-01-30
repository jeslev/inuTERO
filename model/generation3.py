"""
Generative LLM models pipeline for text classification using LoRA/QLoRA.

This module provides training pipelines for large language models with
LoRA and QLoRA fine-tuning for classification tasks.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset as TorchDataset, Sampler, DataLoader
from datasets import Dataset, load_from_disk, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType
import sys

from evaluation_utils import (
    BaseConfig, BootstrapEvaluator, ResultsManager,
    DatasetUtils, MetricsComputer
)

# Disable tokenizer parallelism
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

# Global configuration
RANDOM_STATE = 42
access_token = ...

@dataclass
class GenerativeConfig(BaseConfig):
    """Configuration for generative LLM pipeline."""
    dataset_name: str = ""
    model_name: str = "meta-llama/Llama-3.1-8B"
    text_column: str = "text"
    label_column: str = "label"
    max_length: int = 4096

    # Training parameters
    learning_rate: float = 1e-5
    num_epochs: int = 3
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    fp16: bool = True
    bf16: bool = False

    # Model configuration
    num_labels: int = 2
    trust_remote_code: bool = True

    # Quantization
    use_quantization: bool = True
    quantization_type: str = "none"  # "4bit", "8bit", "none"

    # PEFT configuration
    use_peft: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        # "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "down_proj", "up_proj"
        "q_proj", "v_proj"
    ])

    # Training strategy
    use_focal_loss: bool = True
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0

    # Data processing
    balance_data: bool = False
    balance_method: str = None

    # Early stopping
    early_stopping_patience: int = 3
    eval_steps_ratio: float = 0.25
    save_total_limit: int = 2


class FocalLoss(nn.Module):
    """Simple Focal Loss implementation."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class GenerativeDataset(TorchDataset):
    """Simple dataset for generative models."""

    def __init__(self, encodings: Dict[str, torch.Tensor], labels: torch.Tensor):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item

    def __len__(self) -> int:
        return len(self.labels)



class GenerativeDataProcessor:
    """Simplified data processing for generative models."""

    def __init__(self, config: GenerativeConfig):
        self.config = config
        self.tokenizer = self._load_tokenizer()

    def _load_tokenizer(self) -> AutoTokenizer:
        """Load and configure tokenizer."""
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            token=access_token,
            trust_remote_code=self.config.trust_remote_code
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        tokenizer.model_max_length = self.config.max_length
        return tokenizer

    def fast_tokenize(self, texts: List[str], labels: np.ndarray, split_name: str) -> GenerativeDataset:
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
                padding='max_length',
            )

        # Fast parallel tokenization
        tokenized = temp_dataset.map(
            tokenize_function,
            batched=True,
            batch_size=1000,
            num_proc=16,
            desc=f"Tokenizing {split_name}",
            remove_columns=[self.config.text_column]
        )

        # Convert to tensors
        encodings = {
            'input_ids': torch.tensor(tokenized['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(tokenized['attention_mask'], dtype=torch.long)
        }

        if 'token_type_ids' in tokenized.column_names:
            encodings['token_type_ids'] = torch.tensor(tokenized['token_type_ids'], dtype=torch.long)

        labels_tensor = torch.tensor(tokenized[self.config.label_column], dtype=torch.long)
        return GenerativeDataset(encodings, labels_tensor)

    def load_and_prepare_data(self) -> Dict[str, GenerativeDataset]:
        """Load and prepare datasets."""
        print(f"Loading dataset: {self.config.dataset_name}")
        dataset = load_from_disk(self.config.dataset_name)
        # dataset = sample_dataset(dataset)  # To sample
        prepared_data = {}
        dataset_utils = DatasetUtils()



        for split in ['train', 'val', 'test']:
            if split not in dataset:
                continue

            split_dataset = dataset[split]
            texts = list(split_dataset[self.config.text_column])
            labels = np.array(split_dataset[self.config.label_column])

            # Balance training data if requested
            if split == 'train' and self.config.balance_data:
                print(f"Balancing training data using {self.config.balance_method}")
                texts, labels = dataset_utils.balance_dataset(
                    texts, labels, method=self.config.balance_method,
                    random_state=self.config.random_state
                )
                print(f"After balancing: {len(texts)} samples")

            # Create dataset with fast tokenization
            prepared_data[split] = self.fast_tokenize(texts, labels, split)

            # Print dataset info
            print(f"{split} set: {len(labels)} samples, {np.sum(labels)} positive")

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


class BalancedPositiveRatioBatchSampler(Sampler):
    """
    Batch sampler that maintains a target ratio of positive samples per batch.
    Falls back to at least one positive if ratio would result in 0 positives.
    """

    def __init__(self, labels, batch_size: int, positive_ratio: float = None,
                 random_state: int = 42):
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.random_state = random_state

        # Indices for positives and negatives
        self.pos_indices = np.where(self.labels == 1)[0]
        self.neg_indices = np.where(self.labels == 0)[0]

        if len(self.pos_indices) == 0:
            raise ValueError("No positive samples found in labels!")

        # Calculate positive ratio if not provided
        if positive_ratio is None:
            # Use dataset ratio, but cap it reasonably
            dataset_ratio = len(self.pos_indices) / len(self.labels)
            self.positive_ratio = min(dataset_ratio * 2, 0.5)  # 2x dataset ratio, max 50%
        else:
            self.positive_ratio = positive_ratio

        # Calculate number of positives per batch
        self.n_pos_per_batch = max(1, int(self.batch_size * self.positive_ratio))
        self.n_neg_per_batch = self.batch_size - self.n_pos_per_batch

        print(f"Batch sampler: {self.n_pos_per_batch} positives + "
              f"{self.n_neg_per_batch} negatives per batch "
              f"({self.positive_ratio * 100:.1f}% positive ratio)")

        np.random.seed(self.random_state)

    def __iter__(self):
        pos_indices = np.random.permutation(self.pos_indices)
        neg_indices = np.random.permutation(self.neg_indices)
        pos_ptr, neg_ptr = 0, 0

        while neg_ptr < len(neg_indices):
            # Take n_pos_per_batch positives (with wrapping)
            batch_pos = []
            for _ in range(self.n_pos_per_batch):
                batch_pos.append(pos_indices[pos_ptr % len(pos_indices)])
                pos_ptr += 1

            # Take n_neg_per_batch negatives
            batch_neg = neg_indices[neg_ptr:neg_ptr + self.n_neg_per_batch].tolist()
            neg_ptr += len(batch_neg)

            # If we don't have enough negatives for a full batch, stop
            if len(batch_neg) < self.n_neg_per_batch:
                break

            # Combine and shuffle
            batch = batch_pos + batch_neg
            np.random.shuffle(batch)
            yield batch

    def __len__(self):
        return len(self.neg_indices) // self.n_neg_per_batch

class MyTrainerBatch(Trainer):
    def get_train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_sampler=BalancedPositiveRatioBatchSampler(
                labels=self.train_dataset.labels,
                batch_size=self.args.train_batch_size,
                # positive_ratio=0.024,
                positive_ratio=0.2,
            ),
            collate_fn=self.data_collator
        )


class GenerativeModelLoader:
    """Handle model loading with quantization and PEFT."""

    def __init__(self, config: GenerativeConfig):
        self.config = config

    def _get_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Create quantization configuration."""
        if not self.config.use_quantization or self.config.quantization_type == "none":
            return None

        if self.config.quantization_type == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif self.config.quantization_type == "8bit":
            return BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError(f"Unknown quantization type: {self.config.quantization_type}")

    def _get_peft_config(self) -> Optional[LoraConfig]:
        """Create PEFT configuration."""
        if not self.config.use_peft:
            return None

        return LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            target_modules=self.config.target_modules,
        )

    def load_model_and_tokenizer(self) -> Tuple[Any, AutoTokenizer]:
        """Load model and tokenizer with configurations."""
        print(f"Loading model: {self.config.model_name}")

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code
        )

        if tokenizer.pad_token is None:
            if tokenizer.unk_token is not None:
                tokenizer.pad_token = tokenizer.unk_token
                tokenizer.pad_token_id = tokenizer.unk_token_id
            else:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id



        # Model loading arguments
        model_kwargs = {
            'num_labels': self.config.num_labels,
            'trust_remote_code': self.config.trust_remote_code,
            'torch_dtype': torch.bfloat16,
            'device_map': "auto",
        }

        # Add quantization
        quantization_config = self._get_quantization_config()
        if quantization_config is not None:
            model_kwargs['quantization_config'] = quantization_config

        # Load model
        model = AutoModelForSequenceClassification.from_pretrained(
            self.config.model_name,
            attn_implementation="flash_attention_2",
            token=access_token,
            # trust_remote_code=True,
            # local_files_only=True
            **model_kwargs
        )
        model.config.pad_token_id = tokenizer.pad_token_id

        # Apply PEFT
        if self.config.use_peft:
            peft_config = self._get_peft_config()
            model = get_peft_model(model, peft_config)
            # model.enable_input_require_grads()
            model.gradient_checkpointing_enable()
            model.config.use_cache = False

            print(f"Applied LoRA configuration")
            if hasattr(model, 'print_trainable_parameters'):
                model.print_trainable_parameters()

        return model, tokenizer


class FocalLossTrainer(Trainer):
    """Trainer with optional Focal Loss."""

    def __init__(self, use_focal_loss: bool = False, focal_alpha: float = 0.25,
                 focal_gamma: float = 2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_focal_loss = use_focal_loss
        if use_focal_loss:
            self.focal_loss = FocalLoss(focal_alpha, focal_gamma)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)

        if self.use_focal_loss and labels is not None:
            loss = self.focal_loss(outputs.logits, labels)
        else:
            loss = outputs.loss

        return (loss, outputs) if return_outputs else loss


def sample_dataset(dataset, n_samples: int = 1000):
    sampled_dataset = {}

    for split_name, split_data in dataset.items():
        if len(split_data) <= n_samples:
            sampled_dataset[split_name] = split_data
        else:
            np.random.seed(42)
            indices = np.random.choice(len(split_data), n_samples, replace=False)
            sampled_dataset[split_name] = split_data.select(indices)

    return DatasetDict(sampled_dataset)

class GenerativeTrainer:
    """Main trainer class for generative models."""

    def __init__(self, config: GenerativeConfig):
        self.config = config
        self.data_processor = GenerativeDataProcessor(config)
        self.model_loader = GenerativeModelLoader(config)
        self.results_manager = ResultsManager(config.output_dir)
        self.evaluator = BootstrapEvaluator(random_state=config.random_state)

        # Set random seeds
        torch.manual_seed(config.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.random_state)

    def _create_compute_metrics_fn(self):
        """Create metrics computation function."""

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
        output_dir = Path(self.config.output_dir) / "checkpoints" / f"{model_name_safe}_lr_{self.config.learning_rate}"

        return TrainingArguments(
            output_dir=str(output_dir),
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_steps=eval_steps,
            save_total_limit=None, #self.config.save_total_limit,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            num_train_epochs=self.config.num_epochs,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            # fp16=self.config.fp16,
            bf16=True,
            logging_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="auprc",
            greater_is_better=True,
            report_to=[],
            dataloader_num_workers=8,
            dataloader_pin_memory=True,
            gradient_checkpointing=True,
        )

    def train_model(self, datasets: Dict[str, GenerativeDataset]) -> Tuple[Trainer, Dict[str, Any]]:
        """Train the generative model."""
        print(f"Loading model: {self.config.model_name}")
        model, tokenizer = self.model_loader.load_model_and_tokenizer()

        # Update tokenizer in data processor
        self.data_processor.tokenizer = tokenizer
        # Setup training
        training_args = self._setup_training_args(len(datasets['train']))

        # Create trainer
        compute_metrics_fn = self._create_compute_metrics_fn()
        data_collator = self.data_processor.get_data_collator()
        callbacks = [EarlyStoppingCallback(early_stopping_patience=self.config.early_stopping_patience)]

        # trainer = FocalLossTrainer(
        #     use_focal_loss=self.config.use_focal_loss,
        #     focal_alpha=self.config.focal_alpha,
        #     focal_gamma=self.config.focal_gamma,
        #     model=model,
        #     args=training_args,
        #     train_dataset=datasets['train'],
        #     eval_dataset=datasets['val'] if 'val' in datasets else None,
        #     compute_metrics=compute_metrics_fn,
        #     data_collator=data_collator,
        #     callbacks=callbacks,
        # )

        trainer = MyTrainerBatch(
            model=model,
            args=training_args,
            train_dataset=datasets['train'],
            eval_dataset=datasets['val'] if 'val' in datasets else None,
            compute_metrics=compute_metrics_fn,
            data_collator=data_collator,
            callbacks=callbacks,
        )

        # Print training info
        print(f"Training configuration:")
        print(f"  Model: {self.config.model_name}")
        print(f"  PEFT: {'LoRA' if self.config.use_peft else 'None'}")
        print(f"  Quantization: {self.config.quantization_type if self.config.use_quantization else 'None'}")
        print(f"  Focal Loss: {self.config.use_focal_loss}")
        print(f"  Samples: {len(datasets['train'])}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Epochs: {self.config.num_epochs}")

        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name()}")

        # Train model
        print("Starting training...")
        train_result = trainer.train()
        trainer.save_model(training_args.output_dir)
        tokenizer.save_pretrained(training_args.output_dir)

        return trainer, train_result.metrics

    def evaluate_model(self, trainer: Trainer, datasets: Dict[str, GenerativeDataset]) -> Tuple[
        Dict[str, Any], pd.DataFrame]:
        """Evaluate model with bootstrap metrics."""
        print("Evaluating model...")
        results = {}
        predictions_data = {}

        for split in ['test']:
            if split not in datasets:
                continue

            print(f"Evaluating on {split} set...")
            predictions = trainer.predict(datasets[split])
            logits = predictions.predictions
            y_pred = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
            y_true = datasets[split].labels.numpy()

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
            predictions_data, model_name=f"{self.config.model_name}_generative"
        )

        return results, predictions_df

    def run(self) -> Dict[str, Any]:
        """Run the complete generative training pipeline."""
        print(f"Starting Generative LLM Pipeline")
        print(f"Config: {self.config}")

        # Load and prepare data
        datasets = self.data_processor.load_and_prepare_data()

        # Train model
        trainer, train_metrics = self.train_model(datasets)

        # Evaluate model
        eval_results, predictions_df = self.evaluate_model(trainer, datasets)

        # Create experiment name
        experiment_name = self.results_manager.create_experiment_name(
            self.config,
            f"{self.config.model_name.replace('/', '_')}_{'lora' if self.config.use_peft else 'full'}",
            self.config.dataset_name
        )

        # Prepare results
        results_data = {
            'config': self.config.to_dict(),
            'train_metrics': train_metrics,
            'evaluation_results': eval_results,
            'model_type': 'generative_llm',
            'model_name': self.config.model_name
        }

        # Save results
        model_data = {
            'model_path': trainer.args.output_dir,
            'tokenizer': self.data_processor.tokenizer,
            'config': self.config
        }

        model_path = self.results_manager.save_model(model_data, experiment_name)
        predictions_path = self.results_manager.save_predictions(predictions_df, experiment_name)
        results_path = self.results_manager.save_results(results_data, experiment_name)

        # Print results summary
        print(f"\n=== Results Summary ===")
        for split, split_results in eval_results.items():
            bootstrap_stats = split_results['bootstrap_stats']
            print(f"\n{split.upper()} Set:")
            for metric, stats in bootstrap_stats.items():
                print(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f} "
                      f"[{stats['ci_lower']:.4f}, {stats['ci_upper']:.4f}]")

        print(f"\nFiles saved:")
        print(f"  Model: {model_path}")
        print(f"  Predictions: {predictions_path}")
        print(f"  Results: {results_path}")

        return results_data


def load_config_from_yaml(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file with proper type conversion."""
    import yaml

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    if 'dataset_name' not in config_dict or not config_dict['dataset_name']:
        raise ValueError("'dataset_name' must be specified in the config file")

    # Type conversion for numeric fields
    numeric_fields = {
        'learning_rate': float,
        'warmup_ratio': float,
        'weight_decay': float,
        'eval_steps_ratio': float,
        'focal_alpha': float,
        'focal_gamma': float,
        'lora_dropout': float,
        'max_length': int,
        'num_epochs': int,
        'batch_size': int,
        'gradient_accumulation_steps': int,
        'early_stopping_patience': int,
        'save_total_limit': int,
        'random_state': int,
        'num_labels': int,
        'lora_r': int,
        'lora_alpha': int,
    }

    for field, field_type in numeric_fields.items():
        if field in config_dict:
            try:
                config_dict[field] = field_type(config_dict[field])
            except (ValueError, TypeError):
                raise ValueError(f"Invalid value for {field}: {config_dict[field]}. Expected {field_type.__name__}.")

    # Boolean fields
    boolean_fields = ['fp16', 'bf16', 'trust_remote_code', 'use_quantization',
                      'use_peft', 'use_focal_loss', 'balance_data']
    for field in boolean_fields:
        if field in config_dict:
            if isinstance(config_dict[field], str):
                config_dict[field] = config_dict[field].lower() in ['true', '1', 'yes', 'on']
            else:
                config_dict[field] = bool(config_dict[field])

    return config_dict


def create_config_from_yaml(config_path: str) -> GenerativeConfig:
    """Create GenerativeConfig from YAML file."""
    config_dict = load_config_from_yaml(config_path)
    return GenerativeConfig(**config_dict)


def save_example_config(output_path: str = "config/generative_config_example.yaml"):
    """Save an example configuration file for generative models."""
    import yaml

    example_config = {
        # Dataset configuration
        'dataset_name': 'your_dataset_name_or_path',
        'text_column': 'text',
        'label_column': 'label',

        # Model configuration
        'model_name': 'meta-llama/Llama-3.1-8B',
        'max_length': 4096,
        'num_labels': 2,
        'trust_remote_code': True,

        # Training configuration
        'learning_rate': 1e-5,
        'num_epochs': 3,
        'batch_size': 2,
        'gradient_accumulation_steps': 8,
        'warmup_ratio': 0.1,
        'weight_decay': 0.01,
        'fp16': True,
        'bf16': False,

        # Quantization
        'use_quantization': True,
        'quantization_type': '4bit',  # '4bit', '8bit', 'none'

        # PEFT configuration
        'use_peft': True,
        'lora_r': 16,
        'lora_alpha': 32,
        'lora_dropout': 0.05,
        'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'down_proj', 'up_proj'],

        # Loss configuration
        'use_focal_loss': True,
        'focal_alpha': 0.75,
        'focal_gamma': 2.0,

        # Data preprocessing
        'balance_data': False,
        'balance_method': 'undersample',

        # Training strategy
        'early_stopping_patience': 3,
        'eval_steps_ratio': 0.25,
        'save_total_limit': 2,

        # Output configuration
        'output_dir': 'results/generative_models',
        'random_state': 42
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(example_config, f, default_flow_style=False, indent=2)

    print(f"Example generative configuration saved to: {output_path}")


def main():
    """Main function with YAML configuration support."""
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        print("Generative LLM Training Pipeline")
        print("=" * 40)
        print("Usage: python generative_models.py <config_file.yaml>")
        print("\nCreating example configuration file...")
        save_example_config()
        print("\nEdit the example configuration file and run:")
        print("  python generative_models.py config/generative_config_example.yaml")
        return None

    try:
        print(f"Loading configuration from: {config_path}")
        config = create_config_from_yaml(config_path)

        print("\nConfiguration loaded successfully:")
        print("-" * 50)
        config_dict = config.to_dict()
        for section, params in [
            ("Dataset", ["dataset_name", "text_column", "label_column"]),
            ("Model", ["model_name", "max_length"]),
            ("Training", ["learning_rate", "num_epochs", "batch_size"]),
            ("PEFT", ["use_peft", "lora_r", "lora_alpha"]),
            ("Quantization", ["use_quantization", "quantization_type"]),
            ("Output", ["output_dir", "random_state"])
        ]:
            print(f"\n{section}:")
            for param in params:
                if param in config_dict:
                    print(f"  {param}: {config_dict[param]}")
        print("-" * 50)

        print("\nStarting generative training pipeline...")
        trainer = GenerativeTrainer(config)
        results = trainer.run()

        print("\nTraining completed successfully!")
        return results

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()