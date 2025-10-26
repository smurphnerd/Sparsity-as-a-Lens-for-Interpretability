import torch
import argparse
from masked_transformer import MaskedTransformerConfig
from vit_utils import vit_model
from training import EvoTrainingConfig, train_single_class_evo

# Configuration variables - modify these to change training parameters
NUM_EPOCHS = 500
POPULATION_SIZE = 25
MUTATION_RATE = 0.1
CROSSOVER_PROB = 0.9
DATASET = "imagenet-1k"
TRUE_CLASS_PROPORTION = 0.5
INITIAL_SPARSITY = 0.5
BATCH_SIZE = 128
PROJECT_NAME = "vit-subnetwork-pareto_blockwise"
RANDOM_SEED = 9

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--class_idx", type=int, required=True, help="Target class index"
    )
    parser.add_argument(
        "--masking_strategy",
        type=str,
        required=True,
        choices=["layerwise", "full", "blockwise"],
        help="Masking strategy to use",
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

    trainer_config = EvoTrainingConfig(
        num_epochs=NUM_EPOCHS,
        pop_size=POPULATION_SIZE,
        mutation_rate=MUTATION_RATE,
        crossover_prob=CROSSOVER_PROB,
        class_idx=args.class_idx,
        true_class_proportion=TRUE_CLASS_PROPORTION,
        batch_size=BATCH_SIZE,
        project_name=f"{PROJECT_NAME}",
        run_name=f"{args.class_idx}_evo",
        random_seed=RANDOM_SEED,
        logging=True,
    )

    train_single_class_evo(model, config, trainer_config)
