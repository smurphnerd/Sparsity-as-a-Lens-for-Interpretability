import torch
import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from masked_transformer import (
    MaskedTransformerEvo,
)
from eval import compute_class_acc, sparsity_loss


class MaskingProblem(ElementwiseProblem):
    def __init__(
        self,
        masked_model: MaskedTransformerEvo,
        loader,
        class_idx: int,
        base_acc: float,
    ):
        self.masked_model = masked_model
        self.config = masked_model.cfg
        self.loader = loader
        self.class_idx = class_idx
        self.base_acc = base_acc

        super().__init__(
            n_var=masked_model.num_params(),
            n_obj=2,
            n_constr=0,
            vtype=bool,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        mask = torch.tensor(x, dtype=torch.bool)

        # Reuse the existing model by updating its mask
        self.masked_model.update_mask(mask)

        current_acc = compute_class_acc(self.masked_model, self.loader, self.class_idx)
        acc_loss = 1 - (current_acc / self.base_acc)  # Lower is better
        sps_loss = sparsity_loss(mask)

        out["F"] = np.array([acc_loss.item(), sps_loss.item()])


class SparseBinarySampling(BinaryRandomSampling):
    def __init__(self, sparsity=0.95):
        super().__init__()
        self.sparsity = sparsity  # % of 0s in the mask

    def _do(self, problem, n_samples, **kwargs):
        val = np.random.random((n_samples, problem.n_var))
        return (val >= (self.sparsity)).astype(bool)
