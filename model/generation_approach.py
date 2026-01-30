"""
This script generates rewrites using the LLM Patient Rewriter
1. It first creates rewrites for train/val/test, after finetuning the LLM Patient Rewriter with DRW (filtered with ORACLE Classifier)
2. Then, it generates rewrites for test, after finetuning the LLM with KL.
"""
# module load pytorch-gpu/py3/2.5.0
# source ../../../venvs/vllm_py312/bin/activate
import os

# os.environ['HF_DATASETS_OFFLINE']="1"
# os.environ['TRANSFORMERS_CACHE']="/lustre/fswork/projects/rech/cfh/uwe77wt/.transformers_cache2025"
# os.environ['HF_HOME']="/lustre/fswork/projects/rech/cfh/uwe77wt/.transformers_cache2025"
# os.environ['HF_DATASETS_CACHE']="/lustre/fswork/projects/rech/cfh/uwe77wt/.datasets_cache2025"
os.environ['HF_EVALUATE_OFFLINE'] = "1"
os.environ["HF_TOKEN"] = ...

import pandas as pd
import json
import argparse
from tqdm import tqdm
from typing import List, Dict, Any, Tuple
import torch
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import argparse
from transformers import AutoTokenizer
from datasets import load_dataset, Dataset, load_from_disk


# llm_model = "Qwen/Qwen2.5-7B-Instruct"
# llm_model = "meta-llama/Llama-3.1-8B-Instruct"

llm_model = 'meta-llama/Llama-3.2-3B-Instruct'
llm_model = 'Qwen/Qwen3-1.7B'


# Load chat template from file
with open("tool_chat_template_llama3.2_pythonic.jinja", "r", encoding="utf-8") as f:
    chat_template = f.read()

# llm_model = 'Qwen/Qwen3-4B'

access_token = ...
MAX_INPUT_LEN = 1024
MAX_OUTPUT_LEN = 1024  # 8192

fixed_prompt = """You are an experienced clinical professional specializing in maternal and fetal health.
You will receive a patient profile for a pregnant individual containing: demographic information and a chronologically ordered list of prescriptions with drug name, CIP code, specialty, and other details.

Your task is to rewrite the profile to:
1. Summarize medications by category and highlight high-risk/teratogenic drugs
2. Add relevant missing details for medication indications, underlying conditions and malformation risks

Focus on information critical for detecting fetal malformations. Make it clear and concise for analysis.
Do not repeat words or phrases. If information is missing, state it briefly once and move on.
"""


def get_prompt(text):
    prompt = [
        {'role': 'system', 'content': fixed_prompt},
        {'role': 'user', 'content': text}
    ]
    return prompt


def preprocess_entries(entries, _ids, tokenizer, max_input_len, labels=None):
    # Convert entries to a Hugging Face Dataset
    if labels is None:
        dataset = Dataset.from_dict({'contents': [f"{e}" for e in entries], 'id': _ids})
    else:
        dataset = Dataset.from_dict({'contents': [f"{e}" for e in entries], 'id': _ids, 'labels': labels})

    # Define preprocessing function
    def truncate_content(example):
        tokens = tokenizer.encode(example["contents"], add_special_tokens=False)
        if len(tokens) > max_input_len:
            example["contents"] = tokenizer.decode(tokens[:max_input_len], skip_special_tokens=True)
        return example

    # Apply preprocessing in parallel across all examples
    processed_dataset = dataset.map(
        truncate_content,
        num_proc=16,  # Adjust based on your CPU cores
        desc="Tokenizing and truncating inputs"
    )

    return processed_dataset.to_list()


def read_jsonl(path):
    """Reads a JSON Lines (.jsonl) file and returns a list of dictionaries."""
    data = []
    ids = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # skip empty lines
                tmp = json.loads(line)
                data.append(tmp['messages'][1]['content'])  # Assuming the content is in the second message
                ids.append(tmp['id'])
    return ids, data


def write_jsonl(data: List[Dict[str, Any]], file_path: str) -> None:
    """Write a list of dictionaries to a jsonl file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')



def process_file_dataset(
        input_path,
        split: str,
        output_path: str,
        lora_path: str,
        batch_size: int = 16,
        default_max_gen: int = MAX_OUTPUT_LEN,
        num_rewrites: int = 1,
):
    # Stream-read all entries
    _ds = load_from_disk(input_path)[split]
    # all_ids, all_entries = read_jsonl(input_path)
    _ids = list(_ds['ID'])
    entries = list(_ds['text'])
    labels = list(_ds['labels'])

    ##### Load previous run if done ####
    tokenizer = AutoTokenizer.from_pretrained(llm_model, token=access_token)
    num_processed = 0
    print("Checking if previous run exists")
    if os.path.isfile(f"{output_path}.partial"):
        with open(f"{output_path}.partial", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():  # Skip empty lines
                    num_processed += 1
        print(f"Loaded {num_processed} previously computed phrases. Skipping them.")
        # Skip already processed entries
        entries = entries[num_processed:]
        _ids = _ids[num_processed:]
        labels = labels[num_processed:]

    # If nothing left to process, we're done
    if len(entries) == 0:
        print("All entries already processed!")
        # Rename partial to final if not already done
        if os.path.isfile(f"{output_path}.partial") and not os.path.isfile(output_path):
            os.rename(f"{output_path}.partial", output_path)
        return entries

    iterations = 0
    model_name, model_max_len = llm_model, 2048

    # Pre-process all entries in parallel (this is the key optimization)
    # Truncate to max_input_len and then decode
    max_input_len = MAX_INPUT_LEN
    print("Preparing inputs or vLLM")
    preprocessed_entries = preprocess_entries(entries, _ids, tokenizer, max_input_len, labels=labels)

    if lora_path is None:
        current_model = LLM(
            model=model_name,
            tensor_parallel_size=torch.cuda.device_count(),
            gpu_memory_utilization=0.9,
            max_model_len=model_max_len,
            dtype='bfloat16',
            enforce_eager=False,
        )
    else:
        current_model = LLM(
            model=model_name,
            tensor_parallel_size=torch.cuda.device_count(),
            gpu_memory_utilization=0.9,
            max_model_len=model_max_len,
            dtype='bfloat16',
            enforce_eager=False,
            # for LORA
            trust_remote_code=True,
            enable_lora=True,
        )

    # Set up sampling parameters
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=default_max_gen,
        n=num_rewrites,
    )

    # Setup LORA
    lora_request = None
    if lora_path is not None:
        lora_request = LoRARequest("my_adapter", 1, lora_path)

    # Open file in append mode for streaming writes
    with open(f"{output_path}.partial", "a", encoding="utf-8") as out_file:

        with tqdm(total=len(preprocessed_entries)) as pbar:
            i = 0
            while i < len(preprocessed_entries):
                # Determine appropriate chunk size based on upcoming data
                current_chunk = preprocessed_entries[i:i + batch_size]
                # Prepare batch for current chunk
                prompts = [get_prompt(item['contents']) for item in current_chunk]
                ids = [item["id"] for item in current_chunk]
                labels = [item["labels"] for item in current_chunk]
                outputs = current_model.chat(prompts, sampling_params, lora_request=lora_request, use_tqdm=False,
                                             chat_template_kwargs={"enable_thinking": False},) # Qwen only

                # Process outputs
                for j, output in enumerate(outputs):
                    current_id = ids[j]
                    current_label = labels[j]
                    current_item = next(item for item in current_chunk if item["id"] == current_id)
                    rewrites = [choice.text.strip() for choice in output.outputs]

                    result = {
                        "id": current_id,
                        "labels": current_label,
                        "contents": current_item["contents"],
                        "rephrase": rewrites,  # output.outputs[0].text.strip()
                    }
                    out_file.write(json.dumps(result) + "\n")

                # Flush to disk periodically
                iterations += 1
                if iterations % 5 == 0:
                    out_file.flush()
                    os.fsync(out_file.fileno())  # Force write to disk
                iterations += 1
                # Update progress
                pbar.update(len(current_chunk))
                i += len(current_chunk)

    # Write final results
    # Rename partial to final output
    os.rename(f"{output_path}.partial", output_path)
    print(f"\nProcessing complete. Results saved to {output_path}")

    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")

    # model_basepath = "/deepia/inutero/efemeris/expes/llm_retop/qwen2.5_7B_lora_t0.25_lr_2e-4"

    # PARAMS to run with full version of EFEMERIS, to rewrite with off-the-shelf LLM
    dataset_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/ds_full_all_from_-30_to_56'
    num_rewrites = 1
    for split in ['train', 'val', 'test']:
        process_file_dataset(
            # process_file_simple( # This function is only to select some samples for a quicktest
            input_path=dataset_path,
            split=split,
            # output_path=f"/deepia/inutero/efemeris/data/efemeris_text_journal/selfgen/llama3.2_all_en/{split}_rewrites.jsonl",
            output_path=f"/deepia/inutero/efemeris/data/efemeris_text_journal/selfgen/qwen3_all_en/{split}_rewrites.jsonl",
            lora_path=None,
            batch_size=4,
            default_max_gen=MAX_OUTPUT_LEN,
            num_rewrites=num_rewrites,
        )

