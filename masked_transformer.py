import torch
import torch.nn as nn
from dataclasses import dataclass

from typing import Literal


@dataclass
class MaskedTransformerConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    layers_path: str
    attention_path: str
    intermediate_path: str
    masking_strategy: Literal["full", "layerwise", "blockwise"]
    device: torch.device


class StraightThroughEstimator(torch.autograd.Function):
    """
    Straight-through estimator for binary masks.
    Forward: compute binary mask from continuous weights
    Backward: pass gradients through unchanged
    """

    @staticmethod
    def forward(ctx, weights):
        binary_mask = (weights > 0.5).float()

        return binary_mask

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


# Module for wandb watching
class Mask(nn.Module):
    def __init__(self, cfg: MaskedTransformerConfig):
        super().__init__()
        eps = 1e-6
        if cfg.masking_strategy == "layerwise":
            self.mask = nn.Parameter(
                torch.normal(
                    mean=0.0,
                    std=eps,
                    size=(cfg.num_layers,),
                    device=cfg.device,
                )
            )
        elif cfg.masking_strategy == "blockwise":
            self.mask = nn.Parameter(
                torch.normal(
                    mean=0.0,
                    std=eps,
                    size=(cfg.num_layers, 2),
                    device=cfg.device,
                )
            )
        else:
            assert cfg.masking_strategy == "full", "Unknown masking strategy"
            self.mask = nn.Parameter(
                torch.normal(
                    mean=0.0,
                    std=eps,
                    size=(cfg.num_layers, cfg.num_heads + cfg.intermediate_size),
                    device=cfg.device,
                )
            )

    def forward(self):
        return self.mask


class BaseMaskedTransformer(nn.Module):
    def __init__(self, model, cfg: MaskedTransformerConfig):
        """
        Base class for masked transformers.

        Args:
            model: The model to be masked
            cfg: The config of the masked transformer
        """
        super().__init__()
        self.model = model
        for param in self.model.parameters():
            param.requires_grad = False
        self.cfg = cfg
        self.device = cfg.device

        self.mask = self._create_mask()
        self._hooks = []
        self._init_hooks()

    def _create_mask(self):
        """Override this method to customize mask creation."""
        raise NotImplementedError("Subclasses must implement _create_mask")

    def forward(self, *args, **kwargs):
        """
        Args:
            x: The input to the model
        Returns:
            The output of the model
        """
        return self.model(*args, **kwargs)  # e.g., pixel_values=...

    def get_binary_mask(self):
        """Override this method to customize how binary masks are obtained."""
        raise NotImplementedError("Subclasses must implement get_binary_mask")

    def _init_hooks(self):
        self.clear_hooks()

        blocks = self._get_submodule_from_path(self.model, self.cfg.layers_path)
        assert isinstance(
            blocks, (nn.ModuleList, nn.Sequential)
        ), "layers_path must be a ModuleList/Sequential"

        for i, layer in enumerate(blocks):
            # Attention hook
            attn = self._get_submodule_from_path(layer, self.cfg.attention_path)
            mlp = self._get_submodule_from_path(layer, self.cfg.intermediate_path)

            self._hooks += [
                attn.register_forward_hook(self._make_attn_hook(i)),
                mlp.register_forward_hook(self._make_intermediate_hook(i)),
            ]

    def _make_attn_hook(self, layer_idx: int):
        """
        Runs on output of shape [B, T, hidden_size].
        We expand the per-head mask [num_heads] to a channel mask [hidden_size] and multiply.
        """

        def hook(module, inputs, output):
            mask = self._get_attention_mask(layer_idx)

            if isinstance(output, tuple):
                context = output[0]
                tail = output[1:]
            else:
                context = output
                tail = ()

            if self.cfg.masking_strategy in ["layerwise", "blockwise"]:
                masked = context * mask.to(dtype=context.dtype)
            else:
                masked = context * mask.to(dtype=context.dtype).view(1, 1, -1)

            return (masked, *tail)

        return hook

    def _make_intermediate_hook(self, layer_idx: int):
        """
        Runs on output of shape [B, T, intermediate_size].
        We expand the per-head mask [num_heads] to a channel mask [hidden_size] and multiply.
        """

        def hook(module, inputs, output):
            mask = self._get_intermediate_mask(layer_idx)

            if self.cfg.masking_strategy in ["layerwise", "blockwise"]:
                return output * mask.to(dtype=output.dtype)
            else:
                return output * mask.to(dtype=output.dtype).view(1, 1, -1)

        return hook

    def _get_attention_mask(self, layer_idx: int):
        if self.cfg.masking_strategy == "layerwise":
            return self.get_binary_mask()[layer_idx]
        elif self.cfg.masking_strategy == "blockwise":
            return self.get_binary_mask()[layer_idx][0]

        num_heads = self.cfg.num_heads
        mask = self.get_binary_mask()[layer_idx][:num_heads]
        return mask.repeat_interleave(self.cfg.hidden_size // num_heads)

    def _get_intermediate_mask(self, layer_idx: int):
        if self.cfg.masking_strategy == "layerwise":
            return self.get_binary_mask()[layer_idx]
        elif self.cfg.masking_strategy == "blockwise":
            return self.get_binary_mask()[layer_idx][1]

        num_heads = self.cfg.num_heads
        mask = self.get_binary_mask()[layer_idx][num_heads:]
        return mask

    def _get_submodule_from_path(self, root, path):
        parts = path.split(".")
        mod = root
        for p in parts:
            mod = getattr(mod, p)
        return mod

    def __del__(self):
        self.clear_hooks()

    def clear_hooks(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def num_params(self):
        if self.cfg.masking_strategy == "layerwise":
            return self.cfg.num_layers
        elif self.cfg.masking_strategy == "blockwise":
            return self.cfg.num_layers * 2
        else:
            return self.cfg.num_layers * (
                self.cfg.num_heads + self.cfg.intermediate_size
            )


class MaskedTransformer(BaseMaskedTransformer):
    def _create_mask(self):
        self.mask_module = Mask(self.cfg)
        return self.mask_module.mask

    def get_binary_mask(self) -> torch.Tensor:
        mask_probs = torch.sigmoid(self.mask)
        return StraightThroughEstimator.apply(mask_probs)

    def update_mask(self, new_mask):
        self.mask_module.mask = new_mask
        self.mask = new_mask


class MaskedTransformerEvo(BaseMaskedTransformer):
    def get_binary_mask(self):
        return self.mask

    def _create_mask(self):
        return None

    def update_mask(self, new_mask):
        if self.cfg.masking_strategy == "layerwise":
            assert (
                new_mask.shape[0] == self.cfg.num_layers
            ), "mask must have shape [num_layers]"
        elif self.cfg.masking_strategy == "blockwise":
            if new_mask.ndim == 1:
                assert (
                    new_mask.shape[0] == self.cfg.num_layers * 2
                ), "mask must have shape [num_layers*2]"
                new_mask = new_mask.reshape(self.cfg.num_layers, 2)
            else:
                assert new_mask.shape == (
                    self.cfg.num_layers,
                    2,
                ), "mask must have shape [num_layers, 2]"
        else:
            assert self.cfg.masking_strategy == "full", "Unknown masking strategy"
            if new_mask.ndim == 1:
                assert new_mask.shape[0] == self.cfg.num_layers * (
                    self.cfg.num_heads + self.cfg.intermediate_size
                ), "mask must have shape [num_layers*(num_heads+intermediate_size)]"
                new_mask = new_mask.reshape(self.cfg.num_layers, -1)
            else:
                assert new_mask.shape == (
                    self.cfg.num_layers,
                    self.cfg.num_heads + self.cfg.intermediate_size,
                ), "mask must have shape [num_layers, num_heads+intermediate_size]"

        assert new_mask.dtype == torch.bool, "Mask must be boolean"
        self.mask = new_mask.to(self.device)
