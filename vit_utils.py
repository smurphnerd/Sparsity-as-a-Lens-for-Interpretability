import torch
import random
import pickle
import os
from transformers import AutoModelForImageClassification, ViTImageProcessor
from tqdm.auto import tqdm
from typing import Literal
from datasets import load_dataset
from huggingface_hub.constants import HF_HOME
import math

model_name = "google/vit-large-patch16-224"

vit_model = AutoModelForImageClassification.from_pretrained(model_name)
processor = ViTImageProcessor.from_pretrained(model_name)

def _preprocess_batch(examples):
    imgs = [img.convert("RGB") for img in examples["image"]]
    out = processor(images=imgs, return_tensors="np")
    return {
        "pixel_values": out["pixel_values"],
        "labels": examples["label"],
    }

def collate_fn(batch):
    pixel_values = torch.stack([example["pixel_values"] for example in batch])
    labels = torch.tensor([example["labels"] for example in batch])
    return pixel_values, labels

def _get_class_indices(dataset, cache_file):
    """
    Create and cache a dictionary mapping class indices to sample indices.

    Args:
        dataset: The dataset to process
        cache_file: Path to cache file

    Returns:
        Dictionary mapping class_idx -> list of sample indices
    """
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    class_to_indices = {}
    for idx, sample in tqdm(
        enumerate(dataset), total=len(dataset), desc="Creating class indices dictionary"
    ):
        label = sample["label"]
        if label not in class_to_indices:
            class_to_indices[label] = []
        class_to_indices[label].append(idx)

    with open(cache_file, "wb") as f:
        pickle.dump(class_to_indices, f)

    return class_to_indices


def get_filtered_dataset_for_class(
    dataset_name: str,
    split: Literal["train", "validation"],
    target_class: int,
    true_class_proportion: float,   # desired fraction of target_class in the final set (0<p<=1)
    seed=None
):
    rng = random.Random(seed)

    dataset = load_dataset(dataset_name, split=split)
    class_indices_path = f"{HF_HOME}/datasets/{dataset_name}/{split}_class_indices.pkl"

    class_to_indices = _get_class_indices(dataset, class_indices_path)

    target_indices = list(class_to_indices[target_class])
    T = len(target_indices)

    other_indices = []
    for class_idx, indices in class_to_indices.items():
        if class_idx != target_class:
            other_indices.extend(indices)

    # How many "other" samples are needed to make T / (T + X) ~= p ?
    # Total desired = ceil(T / p). Then X_needed = total_desired - T.
    total_desired = math.ceil(T / true_class_proportion)
    X_needed = max(0, total_desired - T)

    selected_others = rng.sample(other_indices, X_needed)

    final_indices = target_indices + selected_others
    rng.shuffle(final_indices)

    dataset = dataset.select(final_indices)
    dataset = dataset.map(_preprocess_batch, batched=True, num_proc=4, batch_size=32)
    dataset = dataset.remove_columns(["image", "label"])
    dataset = dataset.with_format("torch", columns=["pixel_values", "labels"])
    return dataset
