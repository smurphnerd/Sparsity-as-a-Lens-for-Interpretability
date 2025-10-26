"""
Simple demo script showing how to discover a class-specific subnetwork.

This script demonstrates the basic workflow:
1. Load a pretrained ViT model
2. Configure masking strategy
3. Train to discover sparse subnetwork
4. Evaluate results

Example usage:
    python demo.py --class_idx 232  # Border collie
    python demo.py --class_idx 281  # Tabby cat
"""

import torch
import argparse
from masked_transformer import MaskedTransformerConfig, MaskedTransformer
from vit_utils import vit_model, get_filtered_dataset_for_class, collate_fn
from training import train_single_class_gd, GDTrainingConfig
from eval import compute_class_acc
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(
        description="Discover class-specific sparse subnetworks in Vision Transformers"
    )
    parser.add_argument(
        "--class_idx",
        type=int,
        default=232,
        help="ImageNet class index (0-999). Examples: 232=Border collie, 281=Tabby cat",
    )
    parser.add_argument(
        "--masking_strategy",
        type=str,
        default="full",
        choices=["layerwise", "blockwise", "full"],
        help="Masking granularity (full=unit-wise recommended)",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=100,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for training",
    )

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Discovering Sparse Subnetwork for Class {args.class_idx}")
    print(f"{'='*60}\n")

    # Setup device and model
    device = torch.device(args.device)
    model = vit_model.to(device)

    # Get class name for display
    class_name = model.config.id2label.get(args.class_idx, f"class_{args.class_idx}")
    print(f"Target class: {class_name} (index {args.class_idx})")
    print(f"Masking strategy: {args.masking_strategy}")
    print(f"Device: {device}\n")

    # Configure masked transformer
    masked_config = MaskedTransformerConfig(
        hidden_size=model.config.hidden_size,
        num_layers=model.config.num_hidden_layers,
        num_heads=model.config.num_attention_heads,
        intermediate_size=model.config.intermediate_size,
        layers_path="vit.encoder.layer",
        attention_path="attention.attention",
        intermediate_path="intermediate",
        masking_strategy=args.masking_strategy,
        device=device,
    )

    # Configure training
    training_config = GDTrainingConfig(
        num_epochs=args.num_epochs,
        w_utility=0.1,  # Weight for classification loss
        w_sparsity=0.9,  # Weight for sparsity (higher = sparser)
        batch_size=32,
        true_class_proportion=0.5,
        class_idx=args.class_idx,
        project_name="vit-subnetwork-demo",
        run_name=f"class_{args.class_idx}_demo",
        random_seed=9,
        logging=False,  # Set to True to enable wandb logging
        patience=10,
        use_pareto_logging=False,
    )

    # Compute baseline accuracy
    print("Loading validation dataset...")
    val_dataset = get_filtered_dataset_for_class(
        "imagenet-1k",
        "validation",
        args.class_idx,
        true_class_proportion=0.5,
        seed=9,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn,
    )

    baseline_acc = compute_class_acc(model, val_loader, args.class_idx)
    print(f"Baseline accuracy: {baseline_acc:.4f}\n")

    print("Training sparse subnetwork...")
    print(f"(This will take a few minutes on GPU, longer on CPU)\n")

    # Train to discover subnetwork
    train_single_class_gd(model, masked_config, training_config)

    print(f"\n{'='*60}")
    print("Training complete!")
    print(f"{'='*60}\n")
    print("To view results with wandb logging, run with:")
    print(f"  python demo.py --class_idx {args.class_idx} --enable-wandb")
    print("\nFor more control, see run_gd.py and run_nsga2.py")


if __name__ == "__main__":
    main()
