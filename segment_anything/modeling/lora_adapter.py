"""
D1: Low-Rank Adaptation (LoRA) adapters for the (otherwise frozen) SAM image encoder.

Injects a trainable rank-r parallel branch (B @ A) into selected Linear layers of
the SAM ViT blocks, while every original SAM weight stays frozen. At init B = 0,
so the network behaves identically to vanilla SAM, then gradually learns
edge-task-specific adaptations as training proceeds.

Why this file exists
--------------------
SAUGE freezes SAM entirely, so the image-encoder features are generic segmentation
features -- this caps the whole model's ceiling. LoRA lifts that ceiling by making
the features edge-specialized at a tiny trainable-parameter cost, without
unfreezing (and breaking the strong SAM init of) the backbone.

Two things are required for the gradients to actually reach the LoRA params:
  1. The adapter params (lora_A / lora_B) have requires_grad=True  (handled here).
  2. The image-encoder forward runs under grad, not under @torch.no_grad()  -- this
     is handled by the gated `enable_grad` added to SamPredictor.set_torch_image.
If (2) is not done, blocks_outputs stay detached and LoRA never updates -- verify
by checking that the LoRA loss/grad is non-zero during training.

References
----------
- LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., ICLR 2022, arXiv 2106.09685)
- SAM-Adapter: Adapting Segment Anything Model for Underperformed Scenes (arXiv 2304.14901)
"""

import math
from typing import Iterable, Sequence, Union

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


class LoRALinear(nn.Module):
    """nn.Linear + parallel low-rank branch:  y = W x + (alpha / r) * B(A x).

    The wrapped base Linear is kept frozen; only lora_A and lora_B are trainable.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 4,
        alpha: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base = base_linear
        # belt-and-suspenders: never let the base weights train
        for p in self.base.parameters():
            p.requires_grad = False

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        self.r = r
        self.scale = alpha / r

        # A: in -> r   (Kaiming init, like a normal projection fan-in)
        # B: r -> out  (zero init => delta = B(Ax) = 0 at start => identity to SAM)
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scale


# Attribute path (relative to a Block) of each Linear we may adapt.
_MODULE_PATHS = {
    "qkv": ("attn", "qkv"),
    "proj": ("attn", "proj"),
    "mlp_fc1": ("mlp", "lin1"),
    "mlp_fc2": ("mlp", "lin2"),
}

# SAM ViT-L global-attention block indexes (depth=24; others use window attention).
# Matches segment_anything/build_sam.py build_sam_vit_l: encoder_global_attn_indexes=[5,11,17,23].
_VITL_GLOBAL_BLOCKS = (5, 11, 17, 23)


def _parse_blocks(spec: Union[str, Sequence[int], None], depth: int) -> list:
    if spec is None or spec == "all":
        return list(range(depth))
    if spec == "global":
        return list(_VITL_GLOBAL_BLOCKS)
    if isinstance(spec, (list, tuple)):
        return [int(i) for i in spec]
    return [int(s) for s in str(spec).split(",") if str(s).strip() != ""]


def _parse_modules(spec: Union[str, Iterable[str]]) -> list:
    if isinstance(spec, str):
        return [s.strip() for s in spec.split(",") if s.strip() != ""]
    return [s.strip() for s in spec]


def apply_lora_to_sam(
    sam,
    r: int = 4,
    alpha: int = 8,
    blocks: Union[str, Sequence[int], None] = "all",
    modules: Union[str, Iterable[str]] = ("qkv", "proj"),
    dropout: float = 0.0,
) -> dict:
    """Inject LoRA into `sam.image_encoder.blocks`.

    Call this AFTER loading the SAM checkpoint and AFTER freezing SAM params.
    Sets: SAM base requires_grad=False, LoRA A/B requires_grad=True.

    Returns a small stats dict (also printed-free, caller can log it).
    """
    encoder = sam.image_encoder
    depth = len(encoder.blocks)
    target_blocks = _parse_blocks(blocks, depth)
    target_modules = _parse_modules(modules)

    for mname in target_modules:
        if mname not in _MODULE_PATHS:
            raise ValueError(
                f"Unknown LoRA module '{mname}'. Choose from {list(_MODULE_PATHS)}."
            )

    n_adapted = 0
    for i in target_blocks:
        if i < 0 or i >= depth:
            raise IndexError(f"block index {i} out of range (depth={depth})")
        blk = encoder.blocks[i]
        for mname in target_modules:
            path = _MODULE_PATHS[mname]
            parent = blk
            for attr in path[:-1]:
                parent = getattr(parent, attr)
            base_linear = getattr(parent, path[-1])
            if isinstance(base_linear, LoRALinear):
                continue  # already adapted (idempotent)
            setattr(parent, path[-1], LoRALinear(base_linear, r=r, alpha=alpha, dropout=dropout))
            n_adapted += 1

    # make the grad state explicit & order-robust: freeze everything, unfreeze LoRA
    _set_grad_state(sam)

    return {
        "depth": depth,
        "blocks_adapted": len(target_blocks),
        "target_block_indexes": target_blocks,
        "modules": target_modules,
        "adapters_inserted": n_adapted,
        "rank": r,
        "alpha": alpha,
        "scale": alpha / r,
    }


def _set_grad_state(sam) -> None:
    """Freeze all SAM params, then enable grad only on LoRA A/B."""
    for p in sam.parameters():
        p.requires_grad = False
    for m in sam.modules():
        if isinstance(m, LoRALinear):
            for p in m.lora_A.parameters():
                p.requires_grad = True
            for p in m.lora_B.parameters():
                p.requires_grad = True


def count_params(module: nn.Module) -> dict:
    """Count total / trainable params of a module (used to verify LoRA budget)."""
    total = trainable = 0
    for p in module.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return {"total": total, "trainable": trainable}


def enable_encoder_grad(predictor) -> None:
    """Tell the SamPredictor to run the image encoder under grad (D1 requirement).

    Without this, generate() -> set_torch_image runs the encoder under
    @torch.no_grad() and the LoRA adapters receive no gradient.
    """
    predictor.encoder_grad = True


class _CheckpointedBlock(nn.Module):
    """Gradient-checkpointing wrapper for a SAM ViT block.

    Recomputes the block's forward during backward instead of retaining its
    activations. This is the memory lever for D1: LoRA forces the (otherwise
    frozen) image encoder to run under grad, and the encoder's global-attention
    blocks each materialize a ~1 GB decomposed-rel-pos tensor -- keeping all 24
    blocks' activations alive blows past a 24 GB card. Checkpointing drops the
    retained encoder activation memory by ~3-5x at a ~25-30% wall-clock cost.

    use_reentrant=False is mandatory here: the encoder input does not require
    grad (patch_embed is frozen), but the LoRA params inside the block do; the
    non-reentrant impl still routes grad to them.
    """

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Inference passthrough: with grad disabled (eval/no_grad) checkpointing saves
        # nothing and only adds overhead -- and on torch 2.x the non-reentrant
        # checkpoint + dynamo-disable path has triggered
        # "c10/cuda/driver_api.cpp INTERNAL ASSERT" crashes on some driver combos.
        # Numerically identical to the checkpointed path. Training (grad on) is
        # unaffected, and the wrapper module stays in place so state_dict keys
        # (image_encoder.blocks.<i>.block.*) are unchanged.
        if not torch.is_grad_enabled():
            return self.block(x)
        return _grad_checkpoint(self.block, x, use_reentrant=False)


def enable_encoder_checkpointing(sam) -> dict:
    """Wrap every image-encoder block in a gradient-checkpointing wrapper.

    Call this AFTER apply_lora_to_sam, so each LoRA-adapted Linear stays inside
    the wrapped block (checkpoint recomputes it during backward -> grad still
    reaches lora_A/lora_B). Idempotent.
    """
    encoder = sam.image_encoder
    blocks = encoder.blocks
    wrapped = 0
    for i, blk in enumerate(blocks):
        if isinstance(blk, _CheckpointedBlock):
            continue
        blocks[i] = _CheckpointedBlock(blk)
        wrapped += 1
    return {"blocks_checkpointed": wrapped}
