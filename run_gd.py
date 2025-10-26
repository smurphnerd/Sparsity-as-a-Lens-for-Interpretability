import torch
import argparse
from masked_transformer import MaskedTransformerConfig
from vit_utils import (
    vit_model,
)
from training import train_single_class_gd, GDTrainingConfig

# Configuration variables
NUM_EPOCHS = 500
PATIENCE = 500
BATCH_SIZE = 32
TRUE_CLASS_PROPORTION = 0.5
RANDOM_SEED = 9
PROJECT_NAME = "vit-subnetwork-pareto_blockwise"
W_UTILITY = 0.1
W_SPARSITY = 0.9
MASKING_STRATEGY = "blockwise"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--w_utility", type=float, required=True, help="Utility weight")
    parser.add_argument(
        "--w_sparsity", type=float, required=True, help="Sparsity weight"
    )
    parser.add_argument(
        "--class_idx", type=int, required=True, help="Target class index"
    )
    parser.add_argument(
        "--masking_strategy", type=str, required=True, help="Masking strategy"
    )

    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA not available"
    device = torch.device("cuda")
    model = vit_model.to(device)

    config = MaskedTransformerConfig(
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

    trainer_config = GDTrainingConfig(
        num_epochs=NUM_EPOCHS,
        w_utility=args.w_utility,
        w_sparsity=args.w_sparsity,
        batch_size=BATCH_SIZE,
        true_class_proportion=TRUE_CLASS_PROPORTION,
        class_idx=args.class_idx,
        project_name=f"{PROJECT_NAME}",
        run_name=f"{args.class_idx}",
        random_seed=RANDOM_SEED,
        logging=True,
        patience=PATIENCE,
        use_pareto_logging=True,
    )

    train_single_class_gd(model, config, trainer_config)
