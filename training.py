from pymoo.operators.sampling.rnd import BinaryRandomSampling
from masked_transformer import (
    MaskedTransformer,
    MaskedTransformerEvo,
    MaskedTransformerConfig,
)
import wandb
from eval import compute_class_acc, utility_loss, sparsity_loss
from dataclasses import dataclass
import torch
from vit_utils import get_filtered_dataset_for_class, collate_fn
from torch.utils.data import DataLoader
import torch.nn as nn
import numpy as np
from pymoo.core.callback import Callback
from nsga2_problem import MaskingProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize


@dataclass
class GDTrainingConfig:
    num_epochs: int
    w_utility: float
    w_sparsity: float
    batch_size: int
    true_class_proportion: float
    class_idx: int
    project_name: str
    run_name: str
    random_seed: int = 9
    optimizer: type = torch.optim.Adam
    logging: bool = False
    patience: int = 10
    use_pareto_logging: bool = True


def train_single_class_gd(
    model,
    masked_model_config,
    training_config: GDTrainingConfig,
):
    torch.manual_seed(training_config.random_seed)
    np.random.seed(training_config.random_seed)

    class_idx = training_config.class_idx
    logging = training_config.logging

    dataset = get_filtered_dataset_for_class(
        "imagenet-1k",
        "train",
        class_idx,
        training_config.true_class_proportion,
        seed=training_config.random_seed,
    )
    split_dataset = dataset.train_test_split(
        test_size=0.1, seed=training_config.random_seed, shuffle=True
    )

    train_dataset = split_dataset["train"]
    val_dataset = split_dataset["test"]

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Get class name
    class_name = (
        model.config.id2label[class_idx]
        if hasattr(model.config, "id2label")
        else f"class_{class_idx}"
    )

    baseline_acc = compute_class_acc(model, val_dataloader, training_config.class_idx)

    masked_model = MaskedTransformer(model, masked_model_config)
    masked_model.eval()

    if logging:
        # Initialize wandb
        wandb.init(
            entity="ailecs-lab-students",
            project=training_config.project_name,
            name=training_config.run_name,
            config={
                "class_idx": class_idx,
                "class_name": class_name,
                "num_epochs": training_config.num_epochs,
                "w_utility": training_config.w_utility,
                "w_sparsity": training_config.w_sparsity,
                "batch_size": training_config.batch_size,
                "dataset_size": len(train_dataloader.dataset),
                "random_seed": training_config.random_seed,
                "class_name": class_name,
                "patience": training_config.patience,
                "pareto_logging": training_config.use_pareto_logging,
                "baseline_accuracy": baseline_acc,
            },
        )

        wandb.watch(masked_model.mask_module)

    # Setup optimizer (only optimize mask weights)
    optimizer = training_config.optimizer(masked_model.mask_module.parameters())

    device = masked_model.device

    prev_metrics = []
    pareto_masks = []  # Store (accuracy, sparsity, mask, total_loss) tuples
    best_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(training_config.num_epochs):
        epoch_utility_loss, epoch_sparsity_loss, epoch_total = 0.0, 0.0, 0

        for batch_x, batch_y in train_dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()

            outputs = masked_model(batch_x)

            # TODO note this doesn't have a 0-1 range since CE loss is being used
            util_loss = (
                utility_loss(outputs, batch_y, class_idx) * training_config.w_utility
            )
            sparse_loss = (
                sparsity_loss(masked_model.get_binary_mask())
                * training_config.w_sparsity
            )

            total_loss = util_loss + sparse_loss

            total_loss.backward()
            optimizer.step()

            bs = batch_y.shape[0]
            epoch_utility_loss += util_loss.item() * bs
            epoch_sparsity_loss += sparse_loss.item() * bs
            epoch_total += bs

        # Log metrics
        total_train_loss = (epoch_utility_loss + epoch_sparsity_loss) / epoch_total
        metrics = {
            "train/utility_loss": epoch_utility_loss / epoch_total,
            "train/sparsity_loss": epoch_sparsity_loss / epoch_total,
            "train/total_loss": total_train_loss,
        }

        if logging:
            wandb.log(metrics, step=epoch + 1)
        else:
            print(f"(TRAIN) Epoch {epoch}", metrics)

        current_accuracy = compute_class_acc(masked_model, val_dataloader, class_idx)
        current_sparsity = 1 - sparsity_loss(masked_model.get_binary_mask())

        val_results = {
            "val/accuracy": current_accuracy,
            "val/sparsity": current_sparsity,
        }

        if logging:
            wandb.log(val_results, step=epoch + 1)
        else:
            print(f"(VAL) Epoch {epoch+1}", val_results)

        should_save = False

        # Early stopping based on training loss
        if total_train_loss < best_loss:
            best_loss = total_train_loss
            should_save = True
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= training_config.patience:
            if logging:
                wandb.log({"early_stop_epoch": epoch + 1})
            else:
                print(f"Early stopping triggered at epoch {epoch + 1}")
            break

        # Track Pareto frontier masks
        if training_config.use_pareto_logging:
            # Check if current solution is dominated
            is_dominated = False
            for acc, sps in prev_metrics:
                if acc >= current_accuracy and sps >= current_sparsity:
                    is_dominated = True
                    break

            if not is_dominated:
                # Remove dominated solutions from the frontier
                prev_metrics = [
                    (acc, sps)
                    for acc, sps in prev_metrics
                    if not (current_accuracy >= acc and current_sparsity >= sps)
                ]
                pareto_masks = [
                    (acc, sps, mask, loss)
                    for acc, sps, mask, loss in pareto_masks
                    if not (current_accuracy >= acc and current_sparsity >= sps)
                ]

                # Add current solution to the frontier
                prev_metrics.append((current_accuracy, current_sparsity))
                pareto_masks.append((
                    current_accuracy,
                    current_sparsity,
                    masked_model.mask_module.mask.clone().detach(),
                    total_train_loss
                ))

    # Log only Pareto frontier masks at the end
    if logging and training_config.use_pareto_logging:
        for accuracy, sparsity, mask, total_loss in pareto_masks:
            mask_path = "mask.pt"
            torch.save(mask, mask_path)

            mask_artifact = wandb.Artifact(
                f"mask",
                type="model",
                metadata={
                    "accuracy": accuracy,
                    "sparsity": sparsity,
                    "total_loss": total_loss,
                },
            )
            mask_artifact.add_file(mask_path)
            mask_artifact.save()

    if logging:
        wandb.finish()

    masked_model.clear_hooks()


class WandbCallback(Callback):
    def __init__(
        self,
        baseline_acc: float,
        masked_model: MaskedTransformerEvo,
        val_dataloader,
        class_idx: int,
    ):
        super().__init__()
        self.baseline_acc = baseline_acc
        self.model = masked_model
        self.val_dataloader = val_dataloader
        self.class_idx = class_idx
        self.best_individual = None
        self.prev_metrics = []

    def notify(self, algorithm):
        # Log every generation including generation 0 (initial population)
        pop = algorithm.pop
        F = pop.get("F")
        X = pop.get("X")

        acc_loss = F[:, 0]
        sps_loss = F[:, 1]

        if len(acc_loss) == 0 or len(sps_loss) == 0:
            return

        val_accuracies = np.zeros(len(X))
        val_sparsities = np.zeros(len(X))

        for i, x in enumerate(X):
            self.model.update_mask(torch.tensor(x, dtype=torch.bool))
            mask = self.model.get_binary_mask()

            accuracy = compute_class_acc(
                self.model, self.val_dataloader, self.class_idx
            )
            sparsity = 1 - sparsity_loss(mask)

            val_accuracies[i] = accuracy
            val_sparsities[i] = sparsity

            is_dominated = False
            for acc, sps in self.prev_metrics:
                if acc >= accuracy and sps >= sparsity:
                    is_dominated = True
                    break

            if not is_dominated:
                self.prev_metrics.append((accuracy, sparsity))
                mask_path = "mask.pt"
                torch.save(mask, mask_path)

                mask_artifact = wandb.Artifact(
                    f"mask",
                    type="model",
                    metadata={
                        "accuracy": accuracy,
                        "sparsity": sparsity,
                    },
                )
                mask_artifact.add_file(mask_path)
                mask_artifact.save()

        # Log statistics for this generation
        log_dict = {
            "train/mean_accuracy_loss": np.mean(acc_loss),
            "train/mean_sparsity_loss": np.mean(sps_loss),
            "val/mean_accuracy": np.mean(val_accuracies),
            "val/mean_sparsity": np.mean(val_sparsities),
        }

        wandb.log(log_dict, step=algorithm.n_gen)


@dataclass
class EvoTrainingConfig:
    num_epochs: int
    pop_size: int
    mutation_rate: float
    crossover_prob: float
    class_idx: int
    true_class_proportion: float
    batch_size: int
    project_name: str
    run_name: str
    random_seed: int = 9
    logging: bool = False


def train_single_class_evo(
    model,
    masked_model_config: MaskedTransformerConfig,
    config: EvoTrainingConfig,
):
    dataset = get_filtered_dataset_for_class(
        "imagenet-1k",
        "train",
        config.class_idx,
        config.true_class_proportion,
        seed=config.random_seed,
    )
    split_dataset = dataset.train_test_split(
        test_size=0.1, seed=config.random_seed, shuffle=True
    )
    train_dataset = split_dataset["train"]
    val_dataset = split_dataset["test"]

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Get class name
    class_name = (
        model.config.id2label[config.class_idx]
        if hasattr(model.config, "id2label")
        else f"class_{config.class_idx}"
    )

    baseline_acc = compute_class_acc(model, val_dataloader, config.class_idx)
    masked_model = MaskedTransformerEvo(model, masked_model_config)

    problem = MaskingProblem(
        masked_model,
        train_dataloader,
        config.class_idx,
        baseline_acc,
    )

    assert (
        config.num_epochs % config.pop_size == 0
    ), "num_epochs must be divisible by pop_size"
    num_generations = config.num_epochs // config.pop_size

    if config.logging:
        wandb.init(
            entity="ailecs-lab-students",
            project=config.project_name,
            name=f"{config.class_idx}",
            config={
                "class_idx": config.class_idx,
                "class_name": class_name,
                "baseline_accuracy": baseline_acc,
                "num_epochs": config.num_epochs,
                "population_size": config.pop_size,
                "generations": num_generations,
                "mutation_rate": config.mutation_rate,
                "crossover_prob": config.crossover_prob,
                "batch_size": config.batch_size,
                "dataset_size": len(train_dataloader.dataset),
                "random_seed": config.random_seed,
            },
        )

    callback = None
    if config.logging:
        callback = WandbCallback(
            baseline_acc,
            masked_model,
            val_dataloader,
            config.class_idx,
        )

    algorithm = NSGA2(
        pop_size=config.pop_size,
        sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(prob=config.crossover_prob),
        mutation=BitflipMutation(prob=config.mutation_rate),
        eliminate_duplicates=True,
    )

    minimize(
        problem,
        algorithm,
        ("n_gen", num_generations),
        seed=config.random_seed,
        verbose=config.logging,
        callback=callback,
    )

    if config.logging:
        wandb.finish()

    masked_model.clear_hooks()
