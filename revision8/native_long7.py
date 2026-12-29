#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""Private offline A3 research. This is NOT a server, trained DiT or benchmark certification.

Python 3.10+ and torch. A3 also needs torch_npu. Run one isolated process per
group of cases. The recorded model sources below include vLLM-Omni and SandAI
excerpts. See the accompanying LICENSE, MAGI-LICENSE and NOTICE. The adapter,
measurement harness and explicit import substitutions are local research code.
Nothing is downloaded. No packages are installed or repository files modified.

Use on an allocated A3 worker only.
    MAGI2_NATIVE_T=32068 python -B native_long7.py --device npu --cases native --pairs 12 --out-dir proof/long-32068

A = upstream post. B = A3-only 256-row tiles from T >= 8192. Both use the identical pre, same
random parameters and same tensors. MAGI2_MHC_FUSION=0 requests the existing
unfused path. CPU controls do not exercise the NPU optimization. Dense tests
run ONE layer with no MoE. Only native on NPU invokes score_v2. Portable runs
the original PyTorch attention code by choosing a different head dimension.
Unsupported native attention is reported, never silently replaced. Fullref is
a distinct full-size control explicitly selecting the upstream PyTorch attention
implementation for both arms. Only post differs between arms.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import statistics
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, cached_property, partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

UPSTREAM = "03fc5b510e571e8d39646fd071e219aad431ffb5"
UPSTREAM_MODEL_BLOB = "78fdd7a217bc7317c4a33110460daa723f099733"
EXPERIMENT_PATCH = "97f2a0e95f92cdc412c4403fabf58ff058252cc36ccb2b02c96e022c255e47e8"
METHOD_SHA256 = {
    "A": "fec7a807ba106b82f3e2d108740eafc9bc36e0a5d1ae5f33127c5a726a35cbdb",
    "B": "1c58b22529353c54b632c395bd37a74e225fac02e7c6bcf12099f7d942a567e4",
}
# Source files are relative to vllm_omni/diffusion/models/magi2 unless qualified.
# modeling.py is the private experimental blob. A is taken from upstream.
BLOBS = {
    "modeling.py": "6538e26ecdfbfc6434efe6e2028ad273ab1aa48c",
    "configuration.py": "568e7527c01663a5764bbf6d94ff49dcc0a35d42",
    "data_proxy.py": "69d15caeeb1be01508587173d7c400c4f78757b3",
    "parallel.py": "caada6a2d68ab148a8f5955c0181e15e760754ff",
    "attention_parallel.py": "cb19591ec6442a4f2d42cc58cb28dbac062e6fb5",
    "common_layers.py": "550ca4e75c5b560c892595cc7f1ae7f900b61adf",
    "references.py": "556c21bddb9fc28b213f5fd5dcad470638882fa6",
    "vllm_omni/platforms/npu/__init__.py": "481aeb61591f4151ad3be3e61e778d6a8c4d2fd2",
    "layers/__init__.py": "3441c451fa8f37a289417a36b6aec72df3f2e581",
    "layers/npu/normalization.py": "37028c7b7268e6ea517c68edb68157c0c7b7bbf0",
    "layers/npu/norm_rope.py": "1bc98dc1c7bf896e07ac7051e0b1f5887c7060ee",
    "layers/npu/attention_ops.py": "73851047eafb9f157565d3b12aa493dbb23ca1fb"
}


# --- Adapter. No framework registration, distributed groups, Triton or MUSA. ---
HAS_TRITON = False


class _Platform:
    @staticmethod
    def is_musa() -> bool:
        return False


current_omni_platform = _Platform()


@dataclass
class AttentionMetadata:
    extra: dict


class Attention(nn.Module):
    """Thin local adapter for the framework's custom attention call."""

    def __init__(self, *, custom_attention: nn.Module, **kwargs):
        super().__init__()
        if (kwargs["qkv_layout"], kwargs["causal"], kwargs["skip_sequence_parallel"],
            kwargs["disable_kv_quant"]) != ("THD", False, True, True):
            raise ValueError("Expected noncausal local THD attention without KV quantization")
        self.kernel = custom_attention

    def forward(self, q, k, v, metadata):
        return self.kernel(q, k, v, metadata)


# --- configuration.py 20-143 (1-based) ---
@dataclass(frozen=True)
class Magi2MoEConfig:
    """Multi-head MoE: the hidden is split into heads, each routed to ``top_k`` of its own experts."""

    num_heads: int = 16
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    layers: tuple[int, ...] = tuple(range(2, 38))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    # Width the hidden is projected to before the routed experts; None keeps hidden_size.
    split_merge_intermediate_size: int | None = 8192
    online_fp8: bool = False
    online_mxfp8: bool = False
    stage_experts_on_cpu: bool = False
    # Maximum rows per NPU expert call after head exchange. Zero disables chunking.
    chunk_rows: int = 250_000
    offline_fp8_block128: bool = False

    def __post_init__(self) -> None:
        if type(self.chunk_rows) is not int or self.chunk_rows < 0:
            raise ValueError("magi2_moe_chunk_rows must be a non-negative integer")
        if self.num_heads <= 0 or self.num_experts <= 0:
            raise ValueError("MAGI-2 MoE head and expert counts must be positive")
        if not 0 < self.top_k <= self.num_experts:
            raise ValueError("MAGI-2 MoE top_k must be in [1, num_experts]")


@dataclass(frozen=True)
class Magi2Config:
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    # Width of the dense SwiGLU MLPs (the layers outside ``moe.layers``).
    intermediate_size: int = 16384
    # Layers whose norms and projections keep one weight per modality (video, audio, text).
    multimodal_layers: tuple[int, ...] = (0, 1, 38, 39)
    # Positions carry a fourth, text-order axis next to (t, h, w).
    use_multimodal_rope: bool = True
    num_streams: int = 4
    sinkhorn_iterations: int = 20
    sinkhorn_epsilon: float = 1e-12
    moe: Magi2MoEConfig = field(default_factory=Magi2MoEConfig)

    @property
    def virtual_width(self) -> int:
        return self.hidden_size * self.num_streams

    @property
    def rope_dim(self) -> int:
        """Rotated features per head: ``rope_dim // 8`` bands on each of the four (or three) axes."""

        return self.hidden_size // self.num_heads_q

    @property
    def moe_width(self) -> int:
        return self.moe.split_merge_intermediate_size or self.hidden_size

    def validate(self) -> None:
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError(
                f"num_heads_q ({self.num_heads_q}) must be a multiple of num_heads_kv ({self.num_heads_kv})"
            )
        if self.moe_width % self.moe.num_heads:
            raise ValueError(f"MoE width {self.moe_width} does not split into {self.moe.num_heads} heads")
        axes = 4 if self.use_multimodal_rope else 3
        if 2 * axes * (self.rope_dim // 8) > self.head_dim:
            raise ValueError("RoPE features exceed the attention head dimension")
        layer_ids = set(range(self.num_layers))
        if not set(self.multimodal_layers).issubset(layer_ids):
            raise ValueError("multimodal layer index is outside the transformer")
        if not set(self.moe.layers).issubset(layer_ids):
            raise ValueError("MoE layer index is outside the transformer")


@dataclass(frozen=True)
class Magi2GenerationConfig:
    fps: float = 25.0
    default_seconds: float = 10.0
    # Euler on the shifted schedule, no classifier-free guidance.
    num_inference_steps: int = 16
    shift: float = 7.0
    audio_shift: float = 3.0
    video_vae_stride: tuple[int, int, int] = (4, 16, 16)
    video_latent_channels: int = 48
    audio_latent_channels: int = 64
    audio_sample_rate: int = 44_100
    audio_hop_length: int = 1024
    # Width of the sinusoidal diffusion-time features written over the first channels of every token.
    time_channel_dim: int = 64
    # The released ``configs/magi2.json`` rounds 44100 / 1024 to three decimals.
    audio_latent_fps: float = 43.066
    # RoPE time units per second of the shared video / audio time axis.
    time_pos_fps: float = 5.0
    default_seed: int = 42

    @property
    def tail_frames(self) -> int:
        """Only 25 fps clips end with a copy of the final decoded frame."""
        return 1 if self.fps == 25.0 else 0

    def decoded_frames(self, video_latents: int) -> int:
        return 1 + self.video_vae_stride[0] * (video_latents - 1)

    def output_frames(self, video_latents: int) -> int:
        return self.decoded_frames(video_latents) + self.tail_frames

    def latent_lengths(self, seconds: float) -> tuple[int, int]:
        """Smallest causal video grid covering the request and enough audio for the entire returned clip."""
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("the MAGI-2 duration must be positive and finite")
        frames = seconds * self.fps
        if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6):
            frames = round(frames)
        video = max(1, math.ceil((frames - 1 - self.tail_frames) / self.video_vae_stride[0]) + 1)
        clip = self.output_frames(video) / self.fps
        return video, max(1, math.ceil(clip * self.audio_sample_rate / self.audio_hop_length))


# --- parallel.py 33-72, 102-118, 150-201 (1-based) ---
@dataclass(frozen=True)
class Magi2ParallelGroup:
    """The small process-group surface needed by MAGI-2 kernels."""

    group: dist.ProcessGroup | None
    world_size: int
    rank: int
    replicated_sequence: bool = False


def _dist_group_info(group: dist.ProcessGroup | None) -> Magi2ParallelGroup:
    if group is None or not dist.is_available() or not dist.is_initialized():
        return Magi2ParallelGroup(None, 1, 0)
    return Magi2ParallelGroup(
        group=group,
        world_size=dist.get_world_size(group),
        rank=dist.get_rank(group),
    )


def get_magi2_ulysses_group() -> Magi2ParallelGroup:
    """Return vLLM-Omni's Ulysses subgroup, or a rank-local fallback.

    MAGI-2 does not support Ring or AllGather-KV attention.  The caller is
    expected to validate that ``ulysses_degree == sequence_parallel_size``.
    """

    if not dist.is_available() or not dist.is_initialized():
        return Magi2ParallelGroup(None, 1, 0)
    try:
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        coordinator = get_sp_group()
    except (AssertionError, RuntimeError):
        return Magi2ParallelGroup(None, 1, 0)
    return Magi2ParallelGroup(
        group=coordinator.ulysses_group,
        world_size=coordinator.ulysses_world_size,
        rank=coordinator.ulysses_rank,
    )


def get_magi2_tp_group() -> Magi2ParallelGroup:
    """Return vLLM's tensor-parallel group without an SP fallback."""

    if not dist.is_available() or not dist.is_initialized():
        return Magi2ParallelGroup(None, 1, 0, replicated_sequence=True)
    try:
        from vllm.distributed.parallel_state import get_tp_group

        coordinator = get_tp_group()
    except (AssertionError, RuntimeError):
        return Magi2ParallelGroup(None, 1, 0, replicated_sequence=True)
    return Magi2ParallelGroup(
        group=coordinator.device_group,
        world_size=coordinator.world_size,
        rank=coordinator.rank_in_group,
        replicated_sequence=True,
    )


def balanced_split_sizes(length: int, world_size: int) -> list[int]:
    """Split ``length`` contiguously, putting one extra token on early ranks."""

    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    base, remainder = divmod(length, world_size)
    return [base + int(rank < remainder) for rank in range(world_size)]


def shard_sequence(
    tensor: torch.Tensor,
    split_sizes: list[int] | None = None,
    group: Magi2ParallelGroup | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """Return this Ulysses rank's contiguous sequence slice.

    Inputs are replicated at the pipeline boundary, matching the diffusion
    runner contract, so no collective is needed for dispatch.
    """

    group = group or get_magi2_ulysses_group()
    split_sizes = split_sizes or balanced_split_sizes(tensor.shape[0], group.world_size)
    if len(split_sizes) != group.world_size or sum(split_sizes) != tensor.shape[0]:
        raise ValueError(
            f"split_sizes={split_sizes} do not partition sequence length "
            f"{tensor.shape[0]} across {group.world_size} ranks"
        )
    start = sum(split_sizes[: group.rank])
    return tensor.narrow(0, start, split_sizes[group.rank]).contiguous(), split_sizes


def gather_sequence(
    tensor: torch.Tensor,
    split_sizes: list[int],
    group: Magi2ParallelGroup | None = None,
) -> torch.Tensor:
    """Gather uneven contiguous sequence shards in rank order."""

    group = group or get_magi2_ulysses_group()
    if group.world_size == 1:
        return tensor
    if len(split_sizes) != group.world_size:
        raise ValueError("split_sizes length must equal the Ulysses world size")
    if tensor.shape[0] != split_sizes[group.rank]:
        raise ValueError(f"rank {group.rank} owns {tensor.shape[0]} tokens, expected {split_sizes[group.rank]}")
    output_shape = (sum(split_sizes), *tensor.shape[1:])
    output = torch.empty(output_shape, dtype=tensor.dtype, device=tensor.device)
    chunks = list(torch.split(output, split_sizes, dim=0))
    dist.all_gather(chunks, tensor.contiguous(), group=group.group)
    return output


# --- attention_parallel.py 40-42, 113-165, 231-292 (1-based) ---
_SINGLE = Magi2ParallelGroup(None, 1, 0)
AttentionFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor]
BlockFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class BaseParallel:
    """Reference existing process groups. Never create a private model group."""

    sp: Magi2ParallelGroup
    ulysses: Magi2ParallelGroup
    tp: Magi2ParallelGroup = _SINGLE
    outer: Magi2ParallelGroup = _SINGLE
    ring: bool = False
    advanced: bool = False
    copy_engine: bool = False
    overlap: int = 0

    @classmethod
    def resolve(cls, ulysses: Magi2ParallelGroup, cfg: DiffusionParallelConfig | None) -> BaseParallel:
        if cfg is None:
            return cls(ulysses, ulysses)
        sp = ulysses
        tp = get_magi2_tp_group()
        outer = _SINGLE
        ring = cfg.ring_degree > 1
        if ring or cfg.allgather_degree > 1:
            from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

            coordinator = get_sp_group()
            sp = Magi2ParallelGroup(coordinator.device_group, coordinator.world_size, coordinator.rank_in_group)
            outer_pg = coordinator.ring_group if ring else coordinator.allgather_group
            outer = Magi2ParallelGroup(outer_pg, dist.get_world_size(outer_pg), dist.get_rank(outer_pg))
            if sp.rank != outer.rank * ulysses.world_size + ulysses.rank:
                raise ValueError("MAGI-2 attention requires contiguous Ulysses subgroups in SP rank order")
        if (sp.world_size, tp.world_size, ulysses.world_size) != (
            cfg.sequence_parallel_size,
            cfg.tensor_parallel_size,
            cfg.ulysses_degree,
        ):
            raise ValueError("MAGI-2 configured TP/SP/Ulysses topology differs from the initialized groups")
        chunks = int(getattr(cfg, "ulysses_overlap_chunks", 0) or 0)
        advanced = cfg.ulysses_mode == "advanced_uaa"
        auto_copy_engine = not advanced and tp.world_size == outer.world_size == 1 and ulysses.world_size in (4, 8)
        backend = "copy_engine" if chunks else getattr(cfg, "ulysses_a2a_backend", "auto")
        ce = False
        if backend == "copy_engine" or (backend == "auto" and auto_copy_engine and current_omni_platform.is_cuda()):
            from vllm_omni.diffusion.distributed.ulysses_transport import select_transport

            if not current_omni_platform.is_cuda() or ulysses.group is None:
                raise ValueError("MAGI-2 copy-engine exchange requires a CUDA Ulysses group")
            ce = (
                select_transport(backend, ulysses.group, ulysses.world_size, cuda_graphs=False, strict_pure=True)
                == "copy_engine"
            )
        if ce and backend == "auto":
            ce = agree_enabled(ulysses, _copy_engine_ready())
        return cls(sp, ulysses, tp, outer, ring, advanced, ce, chunks)


def distributed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    layout: BaseParallel,
    attend: AttentionFn,
    block: BlockFn,
    *,
    overlap_key: tuple = (),
) -> torch.Tensor:
    """Map TP-local [rows, heads, width] through the SP attention groups."""
    group = layout.ulysses
    size = group.world_size
    splits = [q.shape[0]] * size
    orig_heads = q.shape[1]
    if layout.advanced and k.shape[1] % size:
        kv_pad = -k.shape[1] % size
        q_pad = kv_pad * (orig_heads // k.shape[1])
        q = F.pad(q, (0, 0, 0, q_pad))
        k = F.pad(k, (0, 0, 0, kv_pad))
        v = F.pad(v, (0, 0, 0, kv_pad))
        sinks = F.pad(sinks, (0, q_pad))
    if size > 1:
        sinks = sinks.chunk(size)[group.rank]
    if layout.copy_engine:
        from vllm_omni.diffusion.distributed.a2a_permute import ulysses_o_rev, ulysses_qkv_fwd_group

        assert group.group is not None
        name = group.group.group_name

        def plain_ce() -> torch.Tensor:
            qt, kt, vt = ulysses_qkv_fwd_group(q[None], k[None], v[None], name, size, zero_copy=True)
            output = attend(qt[0], kt[0], vt[0], sinks, valid)
            return ulysses_o_rev(output[None], name, size)[0]

        if not layout.overlap:
            return plain_ce()
        key = (
            name,
            "magi2_video",
            attend.__qualname__,
            execution_policy.deterministic(),
            tuple(q.shape),
            k.shape[1],
            q.dtype,
            valid,
            layout.overlap,
            overlap_key,
        )
        return _checked_overlap(group.group, key, plain_ce, lambda: _overlap(q, k, v, sinks, valid, layout, attend))

    if size > 1:
        q, k, v = scatter_heads_gather_seqlen((q, k, v), splits, group)
    if layout.outer.world_size > 1:
        output = _regional_attention(q, k, v, sinks, valid, layout, block)
    else:
        output = attend(q, k, v, sinks, valid)
    if size > 1:
        output = scatter_seqlen_gather_heads(output.contiguous(), splits, group)
    return output[:, :orig_heads]


# --- common_layers.py 43-224 (1-based) ---
class ModalityDispatcher:
    """Precompute stable modality grouping and inverse permutation metadata."""

    def __init__(self, modality_mapping: torch.Tensor, num_modalities: int) -> None:
        if modality_mapping.ndim != 1:
            raise ValueError("modality mapping must be a one-dimensional tensor")
        self.modality_mapping = modality_mapping
        self.num_modalities = num_modalities
        self.permute_mapping = torch.argsort(modality_mapping, stable=True)
        self.inv_permute_mapping = torch.argsort(self.permute_mapping)
        self.permuted_modality_mapping = modality_mapping.index_select(0, self.permute_mapping)
        self.group_size = torch.bincount(self.permuted_modality_mapping.long(), minlength=num_modalities).to(
            torch.int32
        )
        self.group_size_cpu = [int(value) for value in self.group_size.cpu().tolist()]
        self.cu_group_sizes = F.pad(torch.cumsum(self.group_size, dim=0), (1, 0))

    def dispatch(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(tensor, self.group_size_cpu, dim=0))

    @staticmethod
    def undispatch(*groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(groups, dim=0)

    def permute(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.permute_mapping)

    def inverse_permute(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.inv_permute_mapping)


class Magi2GroupedLinear(nn.Module):
    """Modality-grouped linear with the released flattened weight layout."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        num_experts: int = 1,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        parallel_mode: str | None = None,
        qkv_splits: tuple[int, int, int] | None = None,
        tp_group: Magi2ParallelGroup | None = None,
    ) -> None:
        super().__init__()
        if parallel_mode not in (None, "column", "row"):
            raise ValueError(f"unknown MAGI-2 linear parallel mode {parallel_mode!r}")
        if qkv_splits is not None and parallel_mode != "column":
            raise ValueError("segmented QKV slicing requires column parallelism")
        if qkv_splits is not None and sum(qkv_splits) != out_features:
            raise ValueError("QKV splits must sum to out_features")
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.parallel_mode = parallel_mode
        self.qkv_splits = qkv_splits
        self.tp_group = tp_group or get_magi2_tp_group()
        self.local_in_features = in_features
        self.local_out_features = out_features
        if parallel_mode == "column" and self.tp_group.world_size > 1:
            split_dims = qkv_splits or (out_features,)
            if any(size % self.tp_group.world_size for size in split_dims):
                raise ValueError(
                    f"column-parallel output dimensions {split_dims} must divide TP={self.tp_group.world_size}"
                )
            self.local_out_features = sum(size // self.tp_group.world_size for size in split_dims)
        elif parallel_mode == "row" and self.tp_group.world_size > 1:
            if in_features % self.tp_group.world_size:
                raise ValueError(f"row-parallel input {in_features} must divide TP={self.tp_group.world_size}")
            self.local_in_features = in_features // self.tp_group.world_size

        self.weight = nn.Parameter(
            torch.empty(
                num_experts * self.local_out_features,
                self.local_in_features,
                dtype=dtype,
                device=device,
            )
        )
        if bias:
            bias_features = self.local_out_features if parallel_mode == "column" else out_features
            self.bias = nn.Parameter(torch.empty(num_experts * bias_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)
        if self.tp_group.world_size > 1 and parallel_mode is not None:
            self.weight.checkpoint_weight_transform = self.shard_checkpoint_weight
            if self.bias is not None and parallel_mode == "column":
                self.bias.checkpoint_weight_transform = self.shard_checkpoint_bias

    def _column_slices(self) -> tuple[tuple[int, int], ...]:
        splits = self.qkv_splits or (self.out_features,)
        offsets: list[tuple[int, int]] = []
        base = 0
        for size in splits:
            local = size // self.tp_group.world_size
            start = base + self.tp_group.rank * local
            offsets.append((start, start + local))
            base += size
        return tuple(offsets)

    def shard_checkpoint_weight(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        """Convert the released grouped weight into this TP rank's shard."""

        if tuple(checkpoint_tensor.shape) == tuple(self.weight.shape):
            return checkpoint_tensor
        expected = (self.num_experts * self.out_features, self.in_features)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(
                f"grouped linear checkpoint has shape {tuple(checkpoint_tensor.shape)}, expected {expected}"
            )
        grouped = checkpoint_tensor.view(self.num_experts, self.out_features, self.in_features)
        if self.parallel_mode == "column":
            shards = [grouped[:, start:end] for start, end in self._column_slices()]
            return torch.cat(shards, dim=1).reshape(self.num_experts * self.local_out_features, self.in_features)
        if self.parallel_mode == "row":
            start = self.tp_group.rank * self.local_in_features
            return grouped[:, :, start : start + self.local_in_features].reshape(
                self.num_experts * self.out_features,
                self.local_in_features,
            )
        return checkpoint_tensor

    def shard_checkpoint_bias(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        if self.bias is None:
            raise ValueError("cannot load bias into a bias-free grouped linear")
        if tuple(checkpoint_tensor.shape) == tuple(self.bias.shape):
            return checkpoint_tensor
        expected = (self.num_experts * self.out_features,)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(f"grouped linear bias has shape {tuple(checkpoint_tensor.shape)}, expected {expected}")
        grouped = checkpoint_tensor.view(self.num_experts, self.out_features)
        shards = [grouped[:, start:end] for start, end in self._column_slices()]
        return torch.cat(shards, dim=1).reshape(-1)

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        weight = self.weight.view(self.num_experts, self.local_out_features, self.local_in_features)
        bias_features = self.local_out_features if self.parallel_mode == "column" else self.out_features
        bias = self.bias.view(self.num_experts, bias_features) if self.bias is not None else None
        linear_bias = None if self.parallel_mode == "row" else bias
        if self.num_experts == 1:
            output = F.linear(tensor, weight[0], None if linear_bias is None else linear_bias[0])
        else:
            if modality_dispatcher is None:
                raise ValueError("modality_dispatcher is required for grouped linear")
            if modality_dispatcher.num_modalities != self.num_experts:
                raise ValueError("grouped linear expert count does not match modality dispatcher")
            perm_mod = getattr(modality_dispatcher, "permuted_modality_mapping", None)
            if perm_mod is not None and tensor.ndim >= 2 and self.local_out_features * self.num_experts <= 128:
                all_out = F.linear(
                    tensor,
                    self.weight,
                    None if linear_bias is None else linear_bias.reshape(-1),
                )
                shaped = all_out.view(*tensor.shape[:-1], self.num_experts, self.local_out_features)
                idx_shape = (perm_mod.shape[0], *([1] * (tensor.ndim - 2)), 1, 1)
                idx = perm_mod.long().view(*idx_shape).expand(*tensor.shape[:-1], 1, self.local_out_features)
                output = shaped.gather(-2, idx).squeeze(-2)
            else:
                inputs = modality_dispatcher.dispatch(tensor)
                outputs = [
                    F.linear(part, weight[index], None if linear_bias is None else linear_bias[index])
                    for index, part in enumerate(inputs)
                ]
                output = torch.cat(outputs, dim=0)

        if self.parallel_mode == "row" and self.tp_group.world_size > 1:
            dist.all_reduce(output, group=self.tp_group.group)
        if self.parallel_mode == "row" and bias is not None:
            if self.num_experts == 1:
                output = output + bias[0]
            else:
                assert modality_dispatcher is not None
                outputs = [part + bias[index] for index, part in enumerate(modality_dispatcher.dispatch(output))]
                output = torch.cat(outputs, dim=0)
        return output


# --- references.py 41-41 (1-based) ---
REFERENCE_VIDEO_FPS = 12.5


# --- data_proxy.py 28-301 (1-based) ---
# Width of the latent rows handed to the transformer (the wider of the video and audio latents).
LATENT_ROW_CHANNELS = 64


@dataclass
class Magi2References:
    """Reference latents of a request, in slot order per kind.

    ``audio_parents[k]`` is the index of the video whose track audio k is, or
    -1 for a standalone audio.
    """

    audios: list[torch.Tensor] = field(default_factory=list)  # [T, 64]
    images: list[torch.Tensor] = field(default_factory=list)  # [C, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)  # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)


def tokens(latent: torch.Tensor) -> torch.Tensor:
    """``[C, T, H, W]`` -> ``[T * H * W, C]``."""

    return latent.flatten(1).transpose(0, 1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def get_coords(
    shape: tuple[int, int, int],
    ref_shape: tuple[int, int, int],
    time_positions: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``[T * H * W, 9]`` coords (t, h, w, T, H, W, ref_T, ref_H, ref_W) of a (T, H, W) grid.

    ``time_positions`` ``[T]`` replace ``arange(T)`` on the time axis.
    """

    t_size, h_size, w_size = shape
    t = torch.arange(t_size, device=device, dtype=torch.float32) if time_positions is None else time_positions.float()
    grid = torch.meshgrid(
        t,
        torch.arange(h_size, device=device, dtype=torch.float32),
        torch.arange(w_size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([t_size, h_size, w_size, *ref_shape], device=device, dtype=torch.float32)
    return torch.cat([flat, meta.expand(flat.shape[0], -1)], dim=-1)


def to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, zero_thw: bool = False) -> torch.Tensor:
    """Prepend the text-order axis to 9-dim coords; text rows sit on that axis alone (``zero_thw``)."""

    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords[:, 3:]], dim=-1)


class _Clock:
    """Positions on the shared time axis (``time_pos_fps`` units per second) of video latents and audio rows."""

    def __init__(self, cfg: Magi2GenerationConfig, stride: int, device: torch.device | str) -> None:
        self.cfg, self.stride, self.device = cfg, stride, device

    def video_seconds(self, latent_t: int, fps: float) -> float:
        """Span of ``latent_t`` latents: the first frame alone, then ``stride`` frames each."""

        if latent_t <= 0:
            return 0.0
        return (1.0 + (latent_t - 1) * self.stride) / fps

    def audio_seconds(self, count: int) -> float:
        return count / self.cfg.audio_latent_fps if count > 0 else 0.0

    def video_positions(self, latent_t: int, fps: float, seconds: float | None = None) -> torch.Tensor:
        """The first latent is the first frame alone, at 0; the others at the centres of equal shares of the rest."""

        seconds = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = torch.zeros(1, device=self.device)
        if latent_t == 1:
            return zero
        chunk = (seconds - 1.0 / fps) / (latent_t - 1)
        index = torch.arange(latent_t - 1, device=self.device, dtype=torch.float32)
        return torch.cat([zero, 1.0 / fps + chunk * (index + 0.5)]) * self.cfg.time_pos_fps

    def audio_positions(self, count: int, start: float, seconds: float | None = None) -> torch.Tensor:
        index = torch.arange(count, device=self.device, dtype=torch.float32)
        step = 1.0 / self.cfg.audio_latent_fps if seconds is None else seconds / count
        return start + (index + 0.5) * step * self.cfg.time_pos_fps


def _coords(
    cfg: Magi2GenerationConfig,
    grid: tuple[int, int, int],
    fps: float,
    stride: int,
    audio_len: int,
    text_len: int,
    refs: Magi2References,
    device: torch.device | str,
) -> list[torch.Tensor]:
    """Grouped multimodal coords.

    On the text axis the video, the audio and every reference slot are one
    position each and the text one per token; on the time axis the generated
    clip (its video at ``fps``) comes first and the references (videos at
    ``REFERENCE_VIDEO_FPS``) follow one after another, each a second apart, a
    video and its own track sharing a slot.
    """

    clock, tpf, ref_fps = _Clock(cfg, stride, device), cfg.time_pos_fps, REFERENCE_VIDEO_FPS
    t_size, h_size, w_size = grid
    seconds = max(clock.video_seconds(t_size, fps), clock.audio_seconds(audio_len))
    coords: list[torch.Tensor] = []
    cursor = 0

    def add(value: torch.Tensor, group: int, text: bool = False) -> None:
        count = value.shape[0]
        if text:
            axis = torch.arange(group, group + count, device=device)
        else:
            axis = torch.full((count,), group, device=device)
        coords.append(to_4axis(value, axis, zero_thw=text))

    add(
        get_coords(
            (t_size, h_size, w_size), (t_size, h_size, w_size), clock.video_positions(t_size, fps, seconds), device
        ),
        cursor,
    )
    cursor += 1
    if audio_len:
        audio_t = clock.audio_positions(audio_len, 0.0, seconds)
        add(get_coords((audio_len, 1, 1), (audio_len, 1, 1), audio_t, device), cursor)
        cursor += 1
    if text_len:
        add(get_coords((text_len, 1, 1), (1, 1, 1), device=device), cursor, text=True)
        cursor += text_len + 1

    paired = {parent: k for k, parent in enumerate(refs.audio_parents) if parent != -1}
    slots: list[tuple[tuple[str, int], float]] = [
        (("audio", k), clock.audio_seconds(audio.shape[0]))
        for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents))
        if parent == -1
    ]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = clock.video_seconds(video.shape[1], ref_fps)
        if k in paired:
            span = max(span, clock.audio_seconds(refs.audios[paired[k]].shape[0]))
        slots.append((("video", k), span))
    where: dict[tuple[str, int], tuple[int, float]] = {}
    start = (seconds + 1.0) * tpf
    for key, span in slots:
        where[key] = (cursor, start)
        cursor += 1
        start += (span + 1.0) * tpf

    for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents)):
        group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
        count = audio.shape[0]
        add(get_coords((count, 1, 1), (count, 1, 1), clock.audio_positions(count, t0), device), group)
    for k, image in enumerate(refs.images):
        group, t0 = where[("image", k)]
        h, w = image.shape[-2:]
        add(get_coords((1, h, w), (1, h, w), torch.tensor([t0], device=device), device), group)
    for k, video in enumerate(refs.videos):
        group, t0 = where[("video", k)]
        t, h, w = video.shape[1:]
        add(get_coords((t, h, w), (t, h, w), t0 + clock.video_positions(t, ref_fps), device), group)
    return coords


class Magi2Sequence:
    """The rows of one request, the same at every denoising step but for the noisy video and audio (and their times).

    ``text`` ``[L, 5120]`` are the joint prompt features, the video sits at
    ``fps`` on a ``grid`` latent grid, with ``audio_len`` audio rows and the
    references grouped by slot. ``world_size`` is the sequence-parallel degree
    the rows are padded for.
    """

    def __init__(
        self,
        cfg: Magi2GenerationConfig,
        *,
        grid: tuple[int, int, int],
        audio_len: int,
        text: torch.Tensor,
        refs: Magi2References,
        device: torch.device | str,
        world_size: int = 1,
    ) -> None:
        self.cfg, self.grid, self.device = cfg, grid, device
        self._packed_metadata = None
        self.video_rows, self.audio_rows, text_len = math.prod(grid), audio_len, text.shape[0]
        chunks = [(AUDIO, audio) for audio in refs.audios]
        chunks += [(VIDEO, tokens(image)) for image in refs.images] + [(VIDEO, tokens(video)) for video in refs.videos]
        sizes = [self.video_rows, self.audio_rows, text_len] + [rows.shape[0] for _, rows in chunks]
        cursor = sum(sizes[: 3 + len(refs.audios)])
        self.image_spans: list[dict[str, object]] = []
        self.ref_video_spans: list[dict[str, object]] = []
        for image in refs.images:
            h, w = image.shape[-2:]
            self.image_spans.append({"start": cursor, "latent_shape": (h, w)})
            cursor += h * w
        for video in refs.videos:
            shape = tuple(video.shape[1:])
            self.ref_video_spans.append({"start": cursor, "latent_shape": shape})
            cursor += math.prod(shape)
        self.valid = sum(sizes)
        self.total = math.ceil(self.valid / world_size) * world_size
        pad = self.total - self.valid

        modality = [VIDEO, AUDIO, TEXT] + [kind for kind, _ in chunks] + [TEXT]
        self.modality = torch.repeat_interleave(
            torch.tensor(modality, device=device), torch.tensor(sizes + [pad], device=device)
        )
        pad_coords = get_coords((pad, 1, 1), (pad, 1, 1), device=device)
        pad_coords = to_4axis(pad_coords, torch.zeros(pad, device=device), zero_thw=True)
        stride = cfg.video_vae_stride[0]
        self.coords = torch.cat(_coords(cfg, grid, cfg.fps, stride, audio_len, text_len, refs, device) + [pad_coords])

        # Latent rows of everything but the noisy video and audio; text rows: the text, then the padding.
        self.static_x = torch.zeros(self.total, LATENT_ROW_CHANNELS, device=device)
        start = self.video_rows + self.audio_rows + text_len
        for _, rows in chunks:
            self.static_x[start : start + rows.shape[0], : rows.shape[1]] = rows.float()
            start += rows.shape[0]
        self.text = torch.cat([text, text.new_zeros(pad, text.shape[1])])

    def forward(
        self,
        model: torch.nn.Module,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor,
        audio_t: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity of the video ``[C, T, H, W]`` and audio ``[A, 64]``, both fp32.

        Video time is per frame or per cell in flattened T,H,W order.
        Audio time is shared or per stereo hop.
        """

        x = self.static_x
        x[: self.video_rows, : video.shape[0]] = tokens(video).float()
        raw_t = torch.zeros(self.total, device=self.device)
        raw_t[: self.video_rows] = video_t.float().to(self.device).repeat_interleave(self.video_rows // video_t.numel())
        if self.audio_rows:
            x[self.video_rows : self.video_rows + self.audio_rows, : audio.shape[1]] = audio.float()
            raw_t[self.video_rows : self.video_rows + self.audio_rows] = audio_t
        time_features = sinusoidal_embedding_1d(self.cfg.time_channel_dim, raw_t)
        time_features[self.valid :] = 0

        args = (x, self.text, self.coords, self.modality, time_features, self.valid)
        if hasattr(model, "prepare_metadata"):
            if self._packed_metadata is None:
                self._packed_metadata = model.prepare_metadata(self.coords, self.modality, self.valid, self.video_rows)
                self._packed_metadata[0].video_grid = self.grid
                self._packed_metadata[0].image_spans = self.image_spans
                self._packed_metadata[0].ref_video_spans = self.ref_video_spans
            out = model(*args, packed_metadata=self._packed_metadata, video_rows=self.video_rows)
        else:
            out = model(*args)
        t_size, h_size, w_size = self.grid
        video_v = out[: self.video_rows, : video.shape[0]].reshape(t_size, h_size, w_size, -1).permute(3, 0, 1, 2)
        audio_v = out[self.video_rows : self.video_rows + self.audio_rows]
        return video_v, audio_v


# --- vllm_omni/platforms/npu/__init__.py 43-52 (1-based) ---
def is_a5(device: torch.device | None = None) -> bool:
    """Return True on Ascend 950 (A5) devices, False otherwise."""
    if device is not None and device.type != "npu":
        return False
    try:
        from vllm_ascend.device.device_config import is_950

        return bool(is_950())
    except (ImportError, AttributeError):
        return False


# --- layers/npu/normalization.py 45-63 (1-based) ---
class MultiModalityRMSNorm:
    @staticmethod
    def forward_sorted(
        x: torch.Tensor,
        weight: torch.Tensor,
        sizes: list[int],
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply the supplied scales to sorted rows without expanding weights per token."""
        weights = weight.view(-1, x.shape[-1]).float()
        if not x.shape[0]:
            return x.to(out_dtype)
        if len(weights) == 1:
            return torch_npu.npu_rms_norm(x.float(), gamma=weights[0], epsilon=eps)[0].to(out_dtype)
        out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        for rows, target, gamma in zip(x.split(sizes), out.split(sizes), weights, strict=True):
            if rows.shape[0]:
                target.copy_(torch_npu.npu_rms_norm(rows.float(), gamma=gamma, epsilon=eps)[0])
        return out


# --- layers/npu/norm_rope.py 168-280 (1-based) ---
@cache
def _npu_fused_norm_rope_supports_fp32_gamma(heads: int, groups: int, dim: int, rotary_dim: int) -> bool:
    """Older SDKs export the same V2 API but reject FP32 gamma on the packed path."""
    qkv = torch.empty(1, heads + 2 * groups, dim, device="meta", dtype=torch.bfloat16)
    gamma = torch.empty(dim, device="meta", dtype=torch.float32)
    phase = torch.empty(1, rotary_dim // 2, device="meta", dtype=torch.float32)
    try:
        from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

        eagle_split_norm_rope_concat_v2(
            qkv,
            gamma,
            gamma,
            phase,
            phase,
            split_sizes=[heads, groups, groups],
            norm_type=3,
            rope_mode=1,
            rotary_dim=[rotary_dim],
            output_bnsd=False,
            norm_out_fp32=True,
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return False
    return True


def npu_fused_norm_rope_supported(attention: "Magi2Attention", qkv: torch.Tensor, rope: torch.Tensor) -> bool:
    """Check hardware, local tensor layout and the installed MindIE-SD operator contract."""
    if torch.is_grad_enabled() or not is_a5(qkv.device):
        return False

    heads, groups, dim = attention.num_heads_q, attention.num_heads_kv, attention.head_dim
    q_norm, k_norm = attention.q_norm, attention.k_norm
    return (
        qkv.ndim == 3
        and qkv.shape[0] > 0
        and qkv.shape[1:] == (heads + 2 * groups, dim)
        and qkv.numel() <= torch.iinfo(torch.int32).max
        and rope.ndim == 2
        and rope.shape[0] == qkv.shape[0]
        and rope.dtype == q_norm.weight.dtype == k_norm.weight.dtype == torch.float32
        and q_norm.eps == k_norm.eps
        and _npu_fused_norm_rope_supports_fp32_gamma(heads, groups, dim, rope.shape[-1])
    )


def npu_fused_norm_rope(
    attention: "Magi2Attention", qkv: torch.Tensor, rope: torch.Tensor, ctx: "ForwardContext"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run MindIE-SD Eagle V2 on sequence-ordered MAGI-2 QKV when supported."""
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    q_norm, k_norm = attention.q_norm, attention.k_norm
    dim = attention.head_dim
    if ctx.freqs_cache is None or ctx.freqs_cache[0] is not rope:
        sin, cos = rope.chunk(2, dim=-1)
        ctx.freqs_cache = (rope, cos.contiguous(), sin.contiguous())
    _, cos, sin = ctx.freqs_cache

    gq = q_norm.weight.view(-1, dim)
    gk = k_norm.weight.view(-1, dim)
    if q_norm.num_modality == 1:
        return eagle_split_norm_rope_concat_v2(
            qkv,
            gq[0],
            gk[0],
            cos,
            sin,
            split_sizes=[attention.num_heads_q, attention.num_heads_kv, attention.num_heads_kv],
            norm_type=3,
            rope_mode=1,
            rotary_dim=[rope.shape[-1]],
            epsilon=q_norm.eps,
            output_bnsd=False,
            norm_out_fp32=True,
        )

    outputs = []
    start = 0
    for kind, length in ctx.seq_runs:
        part = slice(start, start + length)
        outputs.append(
            eagle_split_norm_rope_concat_v2(
                qkv[part],
                gq[kind],
                gk[kind],
                cos[part],
                sin[part],
                split_sizes=[attention.num_heads_q, attention.num_heads_kv, attention.num_heads_kv],
                norm_type=3,
                rope_mode=1,
                rotary_dim=[rope.shape[-1]],
                epsilon=q_norm.eps,
                output_bnsd=False,
                norm_out_fp32=True,
            )
        )
        start += length
    if len(outputs) == 1:
        return outputs[0]
    q, k, v = zip(*outputs, strict=True)
    return torch.cat(q), torch.cat(k), torch.cat(v)


def npu_qk_norm_in_sequence_order(x: torch.Tensor, norm: "Magi2RMSNorm", ctx: "ForwardContext") -> torch.Tensor:
    """Apply NPU RMSNorm with shared gamma or the original gamma for each modality run."""
    weight, sizes = norm.weight, ctx.sizes
    if norm.num_modality > 1 and x.shape[0]:
        gamma = weight.view(norm.num_modality, -1)
        weight = torch.stack([gamma[kind] for kind, _ in ctx.seq_runs])
        sizes = [length for _, length in ctx.seq_runs]
    return MultiModalityRMSNorm.forward_sorted(x, weight, sizes, norm.eps, norm.out_dtype)


# --- layers/npu/attention_ops.py 71-79, 140-163 (1-based) ---
def attention_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the unsunk attention and FP32 [heads, queries] log normalization.

    The caller trims padding and applies its FP32 sink once, including for
    rectangular video windows with global text and audio keys.
    """
    rows, heads, _ = q.shape
    out, lse = _fused_attention(q, k, v, [rows], [k.shape[0]], return_lse=True)
    return out, lse.reshape(rows, heads).T


def _fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    actual_q: list[int],
    actual_kv: list[int],
    *,
    learnable_sink: torch.Tensor | None = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch_npu.npu_fused_infer_attention_score_v2(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        actual_seq_qlen=actual_q,
        actual_seq_kvlen=actual_kv,
        learnable_sink=learnable_sink,
        num_query_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        softmax_scale=q.shape[-1] ** -0.5,
        input_layout="TND",
        sparse_mode=0,
        return_softmax_lse=return_lse,
    )


# --- layers/__init__.py 48-73 (1-based) | relative imports bound in this file ---
def make_base_grouped_linear(
    in_features: int,
    out_features: int,
    num_modality: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    *,
    tp_group: Magi2ParallelGroup | None = None,
    parallel_mode: str | None = None,
    splits: tuple[int, ...] | None = None,
    w8a8: bool = True,
) -> Magi2GroupedLinear:
    """Construct the platform grouped projection, with MUSA-only execution hints."""
    kwargs = {
        "tp_group": tp_group,
        "parallel_mode": parallel_mode,
        "splits": splits,
    }
    if current_omni_platform.is_musa():
        from .musa.grouped_linear import Magi2GroupedLinear as MusaLayer

        return MusaLayer(in_features, out_features, num_modality, dtype, w8a8=w8a8, **kwargs)
    if dtype == torch.float8_e4m3fn:
        raise ValueError("MAGI-2 offline FP8 block-128 projections require the MUSA layer")
    GenericLayer = Magi2GroupedLinear  # Same module in this offline adapter.

    return GenericLayer(in_features, out_features, num_modality, dtype, **kwargs)


# --- modeling.py 77-78, 93-842, 1208-1590, 1611-1663 (1-based) | relative imports bound in this file ---
VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


def _optimized_kernels_enabled(x: torch.Tensor) -> bool:
    """Use fused eager CUDA operations unless reference arithmetic is required."""
    return (
        x.is_cuda
        and not torch.compiler.is_compiling()
        and current_omni_platform.is_cuda()
        and not execution_policy.deterministic()
    )


def _use_musa_kernels(x: torch.Tensor) -> bool:
    return (
        x.device.type == "musa"
        and x.dtype == torch.bfloat16
        and os.getenv("MAGI2_DETERMINISTIC", "0") != "1"
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.compiler.is_compiling()
    )


def _npu_kernels_enabled() -> bool:
    return (
        os.getenv("MAGI2_DETERMINISTIC", "0") != "1"
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.compiler.is_compiling()
    )


def _use_npu_kernels(x: torch.Tensor) -> bool:
    return x.device.type == "npu" and x.dtype == torch.bfloat16 and _npu_kernels_enabled()


def _use_row_kernels(*tensors: torch.Tensor) -> bool:
    if _optimized_kernels_enabled(tensors[0]):
        from .layers.cuda.row_kernels import row_kernels_supported

        return row_kernels_supported(*tensors)
    # MUSA reuses the Triton row kernels; grid.x tops out at 65535 there.
    return HAS_TRITON and all(
        _use_musa_kernels(x)
        and x.ndim in (2, 3)
        and x.is_contiguous()
        and x.shape[0] <= 65535
        and (x.ndim == 2 or not (x.shape[-1] & (x.shape[-1] - 1)))
        for x in tensors
    )


def _run_module(module: nn.Module, pending: list[torch.Tensor], *args: object) -> torch.Tensor:
    """Call a module while passing a one-slot holder for its input tensor.

    ``nn.Module.__call__`` keeps the positional arguments alive for the duration
    of ``forward``. On a resident model that pins the previous residual stream
    (several GiB) through every layer. Passing the tensor inside a list lets the
    callee pop it so no caller frame retains it after the callee switches to a
    new stream. Hooked modules (for example layerwise offload) keep the normal
    dispatch path.
    """
    if (
        module._forward_pre_hooks
        or module._forward_hooks
        or getattr(module, "_hook_registry", None) is not None
        or "forward" in vars(module)
    ):
        return module(pending.pop(), *args)
    return module(pending, *args)


class _ModalitySizes(list[int]):
    """Modality slice lengths with device-resident counts for fused projections."""

    def __init__(self, counts: torch.Tensor) -> None:
        super().__init__(counts.tolist())
        self.group_size = counts.to(torch.int32)


class ForwardContext:
    """This rank's rows of one forward.

    Inside the layers the rows are sorted by modality (video, audio, text), so
    a per-modality weight applies to a contiguous slice; ``sizes`` are the
    slice lengths. ``split_sizes`` are every rank's row counts; the first
    ``valid`` rows of the whole sequence are tokens, the rest padding.
    """

    def __init__(self, modality: torch.Tensor, valid: int, split_sizes: list[int], video_rows: int = 0) -> None:
        self.video_rows = video_rows
        self.video_grid: tuple[int, int, int] | None = None
        self.image_spans: list[dict[str, object]] = []
        self.ref_video_spans: list[dict[str, object]] = []
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = _ModalitySizes(torch.bincount(modality, minlength=NUM_MODALITY))
        # Modality of every sorted row, for kernels that pick a per-modality weight by row.
        self.groups = modality[self.perm].to(torch.int32)
        self.modality = modality
        self.freqs_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.valid = valid
        self.split_sizes = split_sizes

    @cached_property
    def seq_runs(self) -> list[tuple[int, int]]:
        """Contiguous modality runs in sequence order, needed only for per-modality NPU Q/K norms."""
        kinds, lengths = torch.unique_consecutive(self.modality.cpu(), return_counts=True)
        return list(zip(kinds.tolist(), lengths.tolist(), strict=True))


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    sizes: list[int],
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """RMSNorm over the last dim in fp32, unscaled if ``weight`` is None.

    A weight of several modalities ``[E * dim]`` applies to the modality-sorted
    rows of ``x`` by ``sizes``.
    """

    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return t.to(out_dtype)
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] > 1:
        w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0, output_size=x.shape[0])
        w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (t * w).to(out_dtype)


class Magi2RMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        num_modality: int = 1,
        out_dtype: torch.dtype | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_modality, self.out_dtype, self.eps = num_modality, out_dtype, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        if x.ndim == 2 and self.out_dtype in (None, x.dtype) and _use_row_kernels(x):
            from .layers.cuda.row_kernels import rms_norm_rows

            return rms_norm_rows(x, self.weight, sizes, self.eps)
        if _use_npu_kernels(x) and self.num_modality in (1, NUM_MODALITY):
            # Local binding: MultiModalityRMSNorm.

            return MultiModalityRMSNorm.forward_sorted(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class Magi2GroupedLinear(Magi2GroupedLinear):
    """A bias-free linear with one weight per modality (``[E * out, in]``) over modality-sorted rows."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        *,
        tp_group: Magi2ParallelGroup | None = None,
        parallel_mode: str | None = None,
        splits: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            num_experts=num_modality,
            dtype=dtype,
            parallel_mode=parallel_mode,
            qkv_splits=splits,
            tp_group=tp_group or Magi2ParallelGroup(None, 1, 0),
        )
        self.num_modality = num_modality

    def shard_checkpoint_weight(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        expected = (self.num_experts * self.out_features, self.in_features)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(
                f"MAGI-2 needs a global projection of shape {expected}, got {tuple(checkpoint_tensor.shape)}"
            )
        return super().shard_checkpoint_weight(checkpoint_tensor)

    def forward(
        self, tensor: torch.Tensor, modality_dispatcher: ModalityDispatcher | list[int] | None = None
    ) -> torch.Tensor:
        return grouped_projection(
            tensor, self.weight, self.num_modality, modality_dispatcher, self.parallel_mode, self.tp_group
        )


def grouped_projection(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    num_modality: int,
    modality_dispatcher: ModalityDispatcher | list[int] | None,
    parallel_mode: str | None,
    tp_group: Magi2ParallelGroup,
) -> torch.Tensor:
    """Apply the same rank-local projection to both native and merged weights."""
    reduce = parallel_mode == "row" and tp_group.world_size > 1
    if num_modality == 1 and not reduce:
        return F.linear(tensor, weight)
    if num_modality == 1:
        sizes = [tensor.shape[0]]
    elif modality_dispatcher is None:
        raise ValueError("a per-modality linear needs the modality slice sizes")
    else:
        sizes = modality_dispatcher if isinstance(modality_dispatcher, list) else modality_dispatcher.group_size_cpu
    weight = weight.view(num_modality, -1, weight.shape[1])
    out = tensor.new_empty((tensor.shape[0], weight.shape[1]), dtype=torch.float32 if reduce else tensor.dtype)
    for index, (rows, out_rows) in enumerate(zip(tensor.split(sizes), out.split(sizes))):
        if not rows.shape[0]:
            continue
        w = weight[index].t()
        if reduce and rows.dtype != out.dtype:
            if rows.is_cuda:
                torch.mm(rows, w, out_dtype=torch.float32, out=out_rows)
            else:
                torch.mm(rows.float(), w.float(), out=out_rows)
        else:
            torch.mm(rows, w, out=out_rows)
    if reduce:
        dist.all_reduce(out, group=tp_group.group)
    return out.to(tensor.dtype)


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU, in fp32."""

    gate, linear = gate.float().clamp(max=7.0), linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu7_pair` of ``[gate | linear]`` features.

    The released MAGI-2 stores the gate columns before the linear columns; the
    Preview checkpoint interleaves them (``vllm_omni.diffusion.layers.swiglu7``).
    """

    return swiglu7_pair(*x.chunk(2, dim=-1))


def swiglu7_cast(x: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu7` rounded to the dtype of ``x``."""

    if x.ndim == 2 and _use_row_kernels(x):
        from .layers.cuda.row_kernels import swiglu7_rows

        return swiglu7_rows(x)
    return swiglu7(x).to(x.dtype)


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``rope.shape[-1]`` features of ``x`` ``[rows, heads, head_dim]`` by each row's [sin | cos]."""

    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def _torch_attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable grouped-query attention returning ``(out [S, H, D], lse [H, S] fp32)``.

    Like FlashAttention, the output is rounded to the query dtype before the
    caller applies the sink correction.
    """

    rows, heads, dim = q.shape
    repeat = heads // k.shape[1]
    k_full = k.float().repeat_interleave(repeat, dim=1)
    v_full = v.float().repeat_interleave(repeat, dim=1)
    out = torch.empty(rows, heads, dim, dtype=q.dtype, device=q.device)
    lse = torch.empty(heads, rows, dtype=torch.float32, device=q.device)
    scale = dim**-0.5
    for start in range(0, rows, query_chunk_size):
        scores = torch.einsum("qhd,khd->hqk", q[start : start + query_chunk_size].float(), k_full) * scale
        lse[:, start : start + query_chunk_size] = torch.logsumexp(scores, dim=-1)
        out[start : start + query_chunk_size] = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_full)
    return out, lse


_a3_attention_with_lse = attention_with_lse


def _attention_block(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-causal attention on a possibly rectangular query/key partition."""
    if q.is_cuda and current_omni_platform.is_cuda():
        from vllm_omni.diffusion.attention.backends.utils.fa import vllm_flash_attn_varlen_with_lse

        from .layers.cuda.attention_ops import base_flash_attn_version

        deterministic = execution_policy.deterministic()
        version = base_flash_attn_version(deterministic=deterministic)
        bounds = torch.arange(0, 2 * q.shape[0], q.shape[0], device=q.device, dtype=torch.int32)
        kv_bounds = bounds
        if k.shape[0] != q.shape[0]:
            kv_bounds = torch.arange(0, 2 * k.shape[0], k.shape[0], device=k.device, dtype=torch.int32)
        return vllm_flash_attn_varlen_with_lse(
            q,
            k,
            v,
            cu_seqlens_q=bounds,
            cu_seqlens_k=kv_bounds,
            max_seqlen_q=q.shape[0],
            max_seqlen_k=k.shape[0],
            softmax_scale=q.shape[-1] ** -0.5,
            deterministic=deterministic,
            fa_version=version,
            # Hopper FA3 split-KV with one split is ~9% faster on MAGI-2's
            # long grouped-query rows and is bitwise identical to auto splits.
            num_splits=1 if version == 3 else 0,
        )
    if _use_musa_kernels(q):
        from .layers.musa.attention_ops import attention_with_lse

        result = attention_with_lse(q, k, v)
        if result is not None:
            return result
    if _use_npu_kernels(q) and q.size(-1) == 128 and q.size(1) == k.size(1) * 8:
        attention_with_lse = _a3_attention_with_lse  # Imports for other devices make this a local.

        return attention_with_lse(q, k, v)
    if q.device.type == "xpu":
        from .layers.xpu.attention_ops import attention_with_lse

        return attention_with_lse(q, k, v)
    return _torch_attention_with_lse(q, k, v)


def attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    block: BlockFn | None = None,
) -> torch.Tensor:
    """Softmax attention of every one of the first ``valid`` rows over the same rows.

    ``q`` is ``[S, H, D]`` and ``k`` / ``v`` are ``[S, G, D]`` bf16 (``G``
    divides ``H``: grouped-query attention); ``sinks`` are ``[H]`` fp32 logits
    that join every row's softmax but carry no value. Padding rows output zeros.

    A sink only rescales a row's output: by softmax mass
    ``exp(lse) / (exp(lse) + exp(sink))``, i.e. ``sigmoid(lse - sink)``, from the
    log-sum-exp FlashAttention returns.
    """

    rows, heads, dim = q.shape
    if valid == 0:
        return q.new_zeros(rows, heads, dim)
    if block is None:
        block = _attention_block
    out, lse = block(q[:valid], k[:valid], v[:valid])
    return _scale_sink(out, lse, sinks, q)


def _scale_sink(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    rows, heads, dim = q.shape
    valid = len(out)
    weight = torch.sigmoid(lse.float().T - sinks.float())
    if _use_row_kernels(out):
        from .layers.cuda.row_kernels import scale_rows

        result = q.new_empty(rows, heads, dim)
        scale_rows(out, weight, out=result)
        result[valid:] = 0
        return result
    out = (out.float() * weight[..., None]).to(q.dtype)
    if valid == rows:
        return out
    return torch.cat([out, out.new_zeros(rows - valid, heads, dim)])


class Magi2AttentionKernel(nn.Module):
    """Model kernel behind the shared diffusion ``Attention`` contract.

    It owns the Ulysses exchange (this rank's rows of every head <-> every row
    of this rank's heads), the sink correction and the padding rows.
    """

    def __init__(self, layout: BaseParallel | None = None, *, sage_attention: bool = False) -> None:
        super().__init__()
        self.layout = layout
        self.sparse_window = 0
        self.approximate: Callable | None = None
        self.rainfusion_config: RainFusionConfig | None = None
        self.sage_attention = sage_attention

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            raise ValueError("MAGI-2 attention requires attention metadata")
        sinks = attn_metadata.extra["magi2_sinks"]
        valid = int(attn_metadata.extra["magi2_valid"])
        layout = self.layout or BaseParallel.resolve(get_magi2_ulysses_group(), None)
        attend = attention_with_sinks
        overlap_key = ()
        block = _attention_block
        rainfusion = self.rainfusion_config
        if rainfusion is not None:
            if not _use_npu_kernels(query) or layout.outer.world_size > 1:
                raise ValueError("MAGI-2 RainFusion requires eager BF16 NPU kernels and pure Ulysses")
            from .layers.npu.attention_ops import rainfusion_with_lse

            grid = attn_metadata.extra.get("magi2_video_grid")
            if (
                valid
                and rainfusion.sparsity
                and (grid is None or math.prod(grid) != attn_metadata.extra.get("magi2_video_rows"))
            ):
                raise ValueError("MAGI-2 RainFusion requires the target video grid in sequence order")
            block = partial(
                rainfusion_with_lse,
                config=rainfusion,
                grid=grid,
                image_spans=attn_metadata.extra.get("magi2_image_spans"),
                ref_video_spans=attn_metadata.extra.get("magi2_ref_video_spans"),
            )
            attend = partial(attention_with_sinks, block=block)
        elif self.approximate is not None:
            if layout.outer.world_size > 1:
                raise ValueError("MAGI-2 approximate attention requires pure Ulysses")
            kernel = self.approximate
            video_rows = int(attn_metadata.extra["magi2_video_rows"])
            overlap_key = (kernel.__name__, video_rows)

            def approximate(q, k, v, sink, length):
                if length == 0:
                    return torch.zeros_like(q)
                out, lse = kernel(q[:length], k[:length], v[:length], video_rows)
                return _scale_sink(out, lse, sink, q)

            attend = approximate
        elif self.sparse_window:
            from .sparse import get_sparse_attention

            if layout.outer.world_size > 1:
                raise ValueError("MAGI-2 sparse attention requires pure Ulysses")
            video_rows = int(attn_metadata.extra["magi2_video_rows"])
            overlap_key = (self.sparse_window, video_rows)

            def sparse(q, k, v, sink, length):
                result = get_sparse_attention(q, k, v, sink, length, window=self.sparse_window, video_rows=video_rows)
                return result if result is not None else attention_with_sinks(q, k, v, sink, length)

            attend = sparse
        elif (
            self.sage_attention
            and current_omni_platform.is_musa()
            and not (layout.copy_engine or layout.overlap or layout.outer.world_size > 1)
        ):
            from .layers.musa.sage_attention_ops import (
                is_musa_sage_attention_enabled,
                sage_attention_with_sinks,
            )

            if is_musa_sage_attention_enabled(query):

                def sage(q, k, v, sink, length):
                    result = sage_attention_with_sinks(q, k, v, sink, length)
                    return result if result is not None else attention_with_sinks(q, k, v, sink, length)

                attend = sage
        if (
            self.sage_attention
            and current_omni_platform.is_musa()
            and self.rainfusion_config is None
            and self.approximate is None
            and not self.sparse_window
            and not (layout.copy_engine or layout.overlap or layout.outer.world_size > 1)
            and layout.ulysses.world_size > 1
            and valid > 0
            and not (layout.advanced and key.shape[1] % layout.ulysses.world_size)
        ):
            from .layers.musa.sage_ulysses_ops import (
                is_musa_sage_ulysses_enabled,
                ulysses_fp8_sage_attention_with_sink,
            )

            if is_musa_sage_ulysses_enabled(query):
                result = ulysses_fp8_sage_attention_with_sink(
                    query,
                    key,
                    value,
                    [query.shape[0]] * layout.ulysses.world_size,
                    sinks,
                    valid,
                    layout.ulysses,
                )
                if result is not None:
                    return result[:, : query.shape[1]]
        return distributed_attention(query, key, value, sinks, valid, layout, attend, block, overlap_key=overlap_key)


@cache
def _projection_stream(device: torch.device) -> torch.Stream:
    """One auxiliary stream per worker device, shared by all attention layers."""
    return torch.Stream(device=device)


class Magi2Attention(nn.Module):
    def __init__(self, config: Magi2Config, num_modality: int, layout: BaseParallel | None = None) -> None:
        super().__init__()
        layout = layout or BaseParallel.resolve(get_magi2_ulysses_group(), None)
        tp = layout.tp
        self._pack_world = (
            layout.ulysses.world_size
            if not layout.advanced and not layout.copy_engine and layout.outer.world_size == 1
            else 1
        )
        self._can_overlap_gate = layout.copy_engine and tp.world_size == 1 and not layout.overlap
        hidden, head_dim = config.hidden_size, config.head_dim
        q_size = config.num_heads_q * head_dim
        kv_size = config.num_heads_kv * head_dim
        self.num_heads_q = config.num_heads_q // tp.world_size
        self.num_heads_kv = config.num_heads_kv // tp.world_size
        self.head_dim = head_dim
        self.q_size, self.kv_size = self.num_heads_q * head_dim, self.num_heads_kv * head_dim
        self.pre_norm = Magi2RMSNorm(hidden, num_modality)
        weight_dtype = torch.float8_e4m3fn if config.moe.offline_fp8_block128 else torch.bfloat16
        self.linear_g = Magi2GroupedLinear(
            hidden, config.num_heads_q, num_modality, dtype=torch.float32, tp_group=tp, parallel_mode="column"
        )
        self.linear_qkv = make_base_grouped_linear(
            hidden,
            q_size + 2 * kv_size,
            num_modality,
            dtype=weight_dtype,
            tp_group=tp,
            parallel_mode="column",
            splits=(q_size, kv_size, kv_size),
        )
        self.linear_proj = make_base_grouped_linear(
            q_size,
            hidden,
            num_modality,
            dtype=weight_dtype,
            tp_group=tp,
            parallel_mode="row",
        )
        self.sinks = nn.Parameter(torch.empty(config.num_heads_q, dtype=torch.float32))
        self.q_norm = Magi2RMSNorm(head_dim, num_modality, out_dtype=torch.float32)
        self.k_norm = Magi2RMSNorm(head_dim, num_modality, out_dtype=torch.float32)
        # Learned sink logits, padding rows and the head exchange need a model
        # kernel. Routing it through the framework Attention layer keeps
        # dispatch ownership shared, as the Preview network does.
        self.packed_attention = Attention(
            num_heads=self.num_heads_q,
            num_kv_heads=self.num_heads_kv,
            head_size=head_dim,
            causal=False,
            softmax_scale=head_dim**-0.5,
            qkv_layout="THD",
            skip_sequence_parallel=True,
            disable_kv_quant=True,
            custom_attention=Magi2AttentionKernel(
                layout,
                sage_attention=config.moe.offline_fp8_block128 and current_omni_platform.is_musa(),
            ),
        )

    def _inputs(
        self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return sequence-ordered QKV and modality-ordered inputs to the output gate."""

        rows, heads, groups, dim = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes)
        qkv = self.linear_qkv(x, ctx.sizes)
        if _use_npu_kernels(qkv):
            # Local bindings: the three npu_* functions from norm_rope.

            qkv = qkv[ctx.inv_perm].view(rows, heads + 2 * groups, dim)
            if npu_fused_norm_rope_supported(self, qkv, rope):
                q, k, v = npu_fused_norm_rope(self, qkv, rope, ctx)
                return q, k, v, x

            q, k, v = qkv.split([heads, groups, groups], dim=1)
            q = npu_qk_norm_in_sequence_order(q, self.q_norm, ctx)
            k = npu_qk_norm_in_sequence_order(k, self.k_norm, ctx)
            return apply_rope(q, rope), apply_rope(k, rope), v.contiguous(), x

        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
        q, k = q.reshape(rows, heads, dim), k.reshape(rows, groups, dim)
        # Norms run in the modality order, RoPE and attention in the sequence order.
        world = self._pack_world
        if (
            _use_musa_kernels(qkv)
            and world > 1
            and dim == 128
            and rows > 0
            and heads % world == groups % world == 0
            and self.q_norm.eps == self.k_norm.eps
            and rope.shape == (rows, 96)
        ):
            from .layers.musa.tilelang_ops import tl_qkv_norm_rope_ulysses_pack

            counts = (heads // world, groups // world, groups // world)
            packed = qkv.new_empty(world, rows, sum(counts), dim)
            # MAGI-2 norm gamma is already the multiplier. Preview stores gamma - 1.
            if tl_qkv_norm_rope_ulysses_pack(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                ctx.inv_perm,
                ctx.groups,
                rope,
                packed,
                world_size=world,
                hq_local=counts[0],
                hkv_local=counts[1],
                num_modality=self.q_norm.num_modality,
                eps=self.q_norm.eps,
            ):
                # Normalize the rank-major pack to the standard [rows, heads, width] contract.
                q, k, v = (tensor.flatten(1, 2) for tensor in packed.transpose(0, 1).split(counts, dim=2))
                return q, k, v, x
        use_row_kernels = _use_row_kernels(q, k)
        if use_row_kernels:
            from .layers.cuda.row_kernels import norm_permute_rope

            q = norm_permute_rope(q, self.q_norm.weight, ctx.groups, ctx.inv_perm, rope, self.q_norm.eps)
            k = norm_permute_rope(k, self.k_norm.weight, ctx.groups, ctx.inv_perm, rope, self.k_norm.eps)
        else:
            q = apply_rope(self.q_norm(q, ctx.sizes)[ctx.inv_perm], rope)
            k = apply_rope(self.k_norm(k, ctx.sizes)[ctx.inv_perm], rope)
        return q, k, v.reshape(rows, groups, dim)[ctx.inv_perm], x

    def _output(self, out: torch.Tensor, gate: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        """Attention output in the sequence order -> gated and projected, in the modality order."""

        gate = torch.sigmoid(gate).view(out.shape[0], self.num_heads_q).float()
        if _use_row_kernels(out):
            from .layers.cuda.row_kernels import scale_rows

            out = scale_rows(out, gate, ctx.perm).flatten(1)
        else:
            out = (out[ctx.perm].float() * gate[..., None]).flatten(1).bfloat16()
        return self.linear_proj(out, ctx.sizes)

    def forward(self, x: torch.Tensor | list, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(x, list):
            x = x.pop()
        device = x.device
        q, k, v, normalized = self._inputs(x, rope, ctx)
        del x
        stream = None
        try:
            if (
                self._can_overlap_gate
                and _optimized_kernels_enabled(normalized)
                and torch.is_inference_mode_enabled()
                and not current_omni_platform.is_graph_capturing()
            ):
                from .layers.cuda.row_kernels import widen_rows

                current = torch.accelerator.current_stream(device)
                stream = _projection_stream(device)
                stream.wait_stream(current)
                normalized.record_stream(stream)
                with stream:
                    gate = self.linear_g(widen_rows(normalized), ctx.sizes)
                gate.record_stream(current)
            else:
                gate = self.linear_g(normalized.float(), ctx.sizes)
            del normalized
            out = self.packed_attention(
                q,
                k,
                v,
                AttentionMetadata(
                    extra={
                        "magi2_sinks": self.sinks.chunk(self.linear_g.tp_group.world_size)[self.linear_g.tp_group.rank],
                        "magi2_video_rows": ctx.video_rows,
                        "magi2_video_grid": ctx.video_grid,
                        "magi2_image_spans": ctx.image_spans,
                        "magi2_ref_video_spans": ctx.ref_video_spans,
                        "magi2_valid": ctx.valid,
                        "magi2_split_sizes": ctx.split_sizes,
                    }
                ),
            )
        finally:
            if stream is not None:
                current.wait_stream(stream)
        return self._output(out, gate, ctx)


# ---------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------


class Magi2MLP(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        num_modality: int,
        tp: Magi2ParallelGroup | None = None,
        weight_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.pre_norm = Magi2RMSNorm(hidden, num_modality)
        linear = partial(make_base_grouped_linear, dtype=weight_dtype, w8a8=False)
        self.gate_up_proj = linear(
            hidden,
            2 * intermediate,
            num_modality,
            tp_group=tp,
            parallel_mode="column",
            splits=(intermediate, intermediate),
        )
        self.down_proj = linear(intermediate, hidden, num_modality, tp_group=tp, parallel_mode="row")

    def forward(self, x: torch.Tensor | list, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(x, list):
            x = x.pop()
        x = self.pre_norm(x, ctx.sizes)
        gate_up = self.gate_up_proj(x, ctx.sizes)
        del x
        activated = swiglu7_cast(gate_up)
        del gate_up
        return self.down_proj(activated, ctx.sizes)


def _use_npu_mhc_kernels(s: torch.Tensor) -> bool:
    if not _use_npu_kernels(s) or os.getenv("MAGI2_MHC_FUSION", "1") != "1":
        return False
    from .layers.npu.mhc_kernels import mhc_kernels_supported

    return mhc_kernels_supported(s)


def _use_mhc_kernels(s: torch.Tensor) -> bool:
    if _optimized_kernels_enabled(s):
        from .layers.cuda.mhc_kernels import mhc_kernels_supported

        return mhc_kernels_supported(s)
    # MUSA reuses the Triton mHC kernels; one program per row, grid.x tops out at 65535.
    return HAS_TRITON and _use_musa_kernels(s) and s.ndim == 3 and s.is_contiguous() and s.shape[0] <= 65535


_XPU_MHC_ROWS = 16384
_A3_MHC_POST_MIN_ROWS = 8192
_A3_MHC_POST_CHUNK_ROWS = 256


def _mhc_slices(s: torch.Tensor) -> list[slice]:
    """Bound the FP32 copies of the streams on XPU, where TP keeps every row on each card."""
    step = _XPU_MHC_ROWS if s.device.type == "xpu" else max(1, s.shape[0])
    return [slice(start, start + step) for start in range(0, s.shape[0], step)]


class Magi2HyperConnection(nn.Module):
    """mHC around one branch.

    The ``n`` residual streams are mixed into the branch input (pre), and the
    branch output is spread back over them while the streams mix (post, res).
    One fp32 linear of the RMS-normalized streams gives the pre ``[n]``, post
    ``[n]`` and res ``[n * n]`` logits; res becomes a doubly stochastic mixing
    matrix by Sinkhorn.
    """

    def __init__(self, config: Magi2Config, num_modality: int) -> None:
        super().__init__()
        n = config.num_streams
        self.n = n
        self.sinkhorn_iterations = config.sinkhorn_iterations
        self.eps = config.sinkhorn_epsilon
        self.proj = Magi2GroupedLinear(n * config.hidden_size, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams ``s [T, n, c]`` -> (h_post ``[T, n]``, h_res ``[T, n, n]``, branch input ``[T, c]``)."""

        n = self.n
        use_npu = _use_npu_mhc_kernels(s)
        if use_npu and self.proj.num_modality == 1:
            from .layers.npu import mhc_kernels as npu_mhc

            weights, post, res = npu_mhc.mhc_pre(s, self.proj.weight, self.bias)
            m = self._sinkhorn(res, s.dtype, use_npu=use_npu)
            return post, m, npu_mhc.mhc_pre_mix(s, weights)

        fused = _use_mhc_kernels(s)
        if fused:
            from .layers.cuda.mhc_kernels import mhc_mean_square, mhc_pre_mix, mhc_sinkhorn

            # The norm is one scale per row: apply it to the logits, not to the streams.
            projected = None
            if s.device.type == "musa":
                from .layers.musa.mhc import mhc_project

                projected = mhc_project(s, self.proj)
            if projected is None:
                projection_input = torch.empty_like(s.flatten(1), dtype=torch.float32)
                mean = mhc_mean_square(s, cast_out=projection_input)
                logits = self.proj(projection_input, ctx.sizes)
                del projection_input
            else:
                mean, logits = projected
            h = logits * torch.rsqrt(mean + 1e-6)[:, None] + self.bias
        else:
            streams = s.flatten(1)
            if len(slices := _mhc_slices(s)) == 1:
                x = rms_norm(streams, None, [], 1e-6, torch.float32)
            else:
                x = torch.empty_like(streams, dtype=torch.float32)
                for part in slices:
                    x[part] = rms_norm(streams[part], None, [], 1e-6, torch.float32)
            h = self.proj(x, ctx.sizes) + self.bias
            del x
        pre, post, res = h.split([n, n, n * n], dim=-1)
        weights = torch.sigmoid(pre).to(s.dtype)
        if fused:
            m = mhc_sinkhorn(res, n, self.eps, self.sinkhorn_iterations, s.dtype)
            mixed = mhc_pre_mix(s, weights)
        else:
            m = self._sinkhorn(res, s.dtype, use_npu=use_npu)
            mixed = torch.empty_like(s[:, 0])
            for part in _mhc_slices(s):
                mixed[part] = torch.einsum("tn,tnc->tc", weights[part].float(), s[part].float()).to(s.dtype)
        return (2 * torch.sigmoid(post)).to(s.dtype), m, mixed

    def _sinkhorn(self, res: torch.Tensor, dtype: torch.dtype, *, use_npu: bool) -> torch.Tensor:
        if use_npu and 1 <= self.sinkhorn_iterations <= 100:
            from .layers.npu.mhc_kernels import mhc_sinkhorn

            return mhc_sinkhorn(res, self.n, self.eps, self.sinkhorn_iterations, dtype)

        m = torch.softmax(res.view(len(res), self.n, self.n), dim=-1) + self.eps
        for _ in range(self.sinkhorn_iterations):
            m = m / (m.sum(dim=-2, keepdim=True) + self.eps)
            m = m / (m.sum(dim=-1, keepdim=True) + self.eps)
        return m.to(dtype)

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if _use_mhc_kernels(s) and out.dtype == h_post.dtype == h_res.dtype == s.dtype:
            from .layers.cuda.mhc_kernels import mhc_post_mix

            return mhc_post_mix(s, out, h_post, h_res)
        if _use_npu_mhc_kernels(s) and out.dtype == h_post.dtype == h_res.dtype == s.dtype:
            from .layers.npu.mhc_kernels import mhc_post_mix

            return mhc_post_mix(s, out, h_post, h_res)
        if (
            len(s) >= _A3_MHC_POST_MIN_ROWS
            and _use_npu_kernels(s)
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled(s.device.type)
            and s.shape[1:] == (4, 6144)
            and s.is_contiguous()
            and out.dtype == h_post.dtype == h_res.dtype == s.dtype
            and out.shape == (len(s), 6144)
            and h_post.shape == s.shape[:2]
            and h_res.shape == (len(s), 4, 4)
            and torch.npu.get_device_name(s.device.index).lower().startswith(("ascend910_93", "ascend910c"))
        ):
            result = torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for start in range(0, len(s), _A3_MHC_POST_CHUNK_ROWS):
                part = slice(start, start + _A3_MHC_POST_CHUNK_ROWS)
                mixed = torch.einsum("tij,tjc->tic", h_res[part].float(), s[part].float())
                mixed.add_(torch.einsum("tn,tc->tnc", h_post[part].float(), out[part].float()))
                result[part].copy_(mixed)
                del mixed
            return result
        if len(slices := _mhc_slices(s)) > 1:
            mixed = torch.empty_like(s)
            for part in slices:
                mixed[part] = Magi2HyperConnection.post(s[part], out[part], h_post[part], h_res[part])
            return mixed
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


class Magi2TransformerLayer(nn.Module):
    """Attention and MLP, each wrapped by a :class:`Magi2HyperConnection`."""

    def __init__(self, config: Magi2Config, layer_index: int, layout: BaseParallel) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_index in config.multimodal_layers else 1
        self.n = config.num_streams
        self.attention = Magi2Attention(config, num_modality, layout)
        self.mlp: nn.Module
        if layer_index in config.moe.layers:
            self.mlp = Magi2MoELayer(config, layout)
        else:
            self.mlp = Magi2MLP(
                config.hidden_size,
                config.intermediate_size,
                num_modality,
                layout.tp,
                weight_dtype=torch.float8_e4m3fn if config.moe.offline_fp8_block128 else torch.bfloat16,
            )
        self.mhc_attn = Magi2HyperConnection(config, num_modality)
        self.mhc_mlp = Magi2HyperConnection(config, num_modality)

    def forward(self, hidden_states: torch.Tensor | list, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(hidden_states, list):
            hidden_states = hidden_states.pop()
        rows = hidden_states.shape[0]
        s = hidden_states.view(rows, self.n, -1)
        del hidden_states
        h_post, h_res, branch = self.mhc_attn.pre(s, ctx)
        pending = [branch]
        del branch
        attention_out = _run_module(self.attention, pending, rope, ctx)
        s = Magi2HyperConnection.post(s, attention_out, h_post, h_res)
        del h_post, h_res, attention_out
        h_post, h_res, branch = self.mhc_mlp.pre(s, ctx)
        pending = [branch]
        del branch
        mlp_out = _run_module(self.mlp, pending, ctx)
        s = Magi2HyperConnection.post(s, mlp_out, h_post, h_res)
        return s.reshape(rows, -1)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    """RoPE frequencies, always computed on the host.

    The reference builds them on the CPU. ``pow`` on an accelerator rounds a
    few of them one ULP differently, which is enough to move every rotated
    query and key, so a model built under an accelerator default device must
    not compute them there.
    """

    exponent = torch.arange(0, num_bands, dtype=torch.int64, device="cpu").to(torch.float32) / num_bands
    return (1.0 / (10000.0**exponent)).to(torch.get_default_device())


class Magi2FourierRope(nn.Module):
    """[sin | cos] RoPE features of every row's coordinates.

    3-axis coords ``[L, 9]``: (t, h, w, T, H, W, ref_T, ref_H, ref_W); 4-axis
    (multimodal) coords ``[L, 10]`` put a text-order position first. h and w are
    centred on the grid and every axis is rescaled from the grid size
    (T, H, W) to the reference size; the text position is used raw.
    """

    def __init__(self, rope_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.rope_dim, self.multimodal = rope_dim, multimodal
        self.register_buffer("bands", _freq_bands(rope_dim // 8), persistent=False)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        if coords.ndim != 2 or coords.shape[-1] != first + 9:
            raise ValueError(f"MAGI-2 coordinates must have shape [tokens, {first + 9}]")
        thw = coords[:, first : first + 3]
        sizes = coords[:, first + 3 : first + 6]
        refs = coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class Magi2PreAdapter(nn.Module):
    """Embeds every row by its modality into the ``num_streams * hidden`` wide residual (fp32 projections)."""

    def __init__(self, config: Magi2Config) -> None:
        super().__init__()
        self.width = config.virtual_width
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = Magi2FourierRope(config.rope_dim, config.use_multimodal_rope)

    def forward(self, x: torch.Tensor, text: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        """Project straight into modality order, keeping text in its original order."""

        out = torch.empty(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        outputs = out.split(ctx.sizes)
        indices = ctx.perm.split(ctx.sizes)
        if ctx.sizes[TEXT]:
            outputs[TEXT].copy_(self.text_embedder(text.float()))
        for kind, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            if ctx.sizes[kind]:
                outputs[kind].copy_(linear(x[indices[kind], : linear.in_features].float()))
        return out


class Magi2PostAdapter(nn.Module):
    """RMS-normalized video and audio rows through their final linears; other rows output zeros."""

    def __init__(self, config: Magi2Config) -> None:
        super().__init__()
        width = config.virtual_width
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        """Project sorted residuals and restore sequence order on the narrow output."""

        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        inputs = x.split(ctx.sizes)
        indices = ctx.perm.split(ctx.sizes)
        for kind, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            if not ctx.sizes[kind]:
                continue
            rows, target = inputs[kind], indices[kind]
            weight = linear.weight.float()
            chunk = rows.shape[0]
            if (
                rows.is_cuda
                and current_omni_platform.is_cuda()
                and current_omni_platform.get_device_total_memory(rows.get_device()) < (200 << 30)
            ):
                chunk = _POST_ADAPTER_ROW_CHUNK
            for start in range(0, rows.shape[0], chunk):
                stop = min(rows.shape[0], start + chunk)
                y = F.linear(rms_norm(rows[start:stop], None, [], 1e-6, torch.float32), weight)
                out[target[start:stop], : linear.out_features] = y
        return out


# Rows per FP32 RMSNorm tile in the post adapter so the full residual width
# never materializes as one FP32 tensor on a low-headroom device.
_POST_ADAPTER_ROW_CHUNK = 16384


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class Magi2TransformerBlock(nn.Module):
    def __init__(self, config: Magi2Config, layout: BaseParallel) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Magi2TransformerLayer(config, index, layout) for index in range(config.num_layers))

    def forward(self, hidden_states: torch.Tensor | list, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(hidden_states, list):
            hidden_states = hidden_states.pop()
        state = [hidden_states]
        del hidden_states
        for layer in self.layers:
            if type(layer) is Magi2TransformerLayer:
                state.append(_run_module(layer, state, rope, ctx))
            else:
                state.append(layer(state.pop(), rope, ctx))
        return state[0]

    def __iter__(self):
        return iter(self.layers)


class Magi2Transformer(nn.Module):
    """Native MAGI-2 DiT with the released checkpoint hierarchy."""

    int4_checkpoint: Magi2Int4Checkpoint | None = None

    def __init__(
        self, config: Magi2Config | None = None, *, parallel_config: DiffusionParallelConfig | None = None
    ) -> None:
        super().__init__()
        self.config = config or Magi2Config()
        self.config.validate()
        group = get_magi2_ulysses_group()
        self.layout = BaseParallel.resolve(group, parallel_config)
        if not self.layout.advanced and self.config.num_heads_kv % group.world_size:
            raise ValueError(
                f"MAGI-2 attention splits its {self.config.num_heads_kv} key / value heads over the sequence-"
                f"parallel ranks: use a degree that divides {self.config.num_heads_kv}, not {group.world_size}"
            )
        self.pre_adapter = Magi2PreAdapter(self.config)
        self.post_adapter = Magi2PostAdapter(self.config)
        self.block = Magi2TransformerBlock(self.config, self.layout)

    _layerwise_offload_blocks_attrs = ["block"]
    _hsdp_preserve_parameter_dtypes = True


    @property
    def layers(self) -> nn.ModuleList:
        return self.block.layers

    def prepare_metadata(
        self, coords: torch.Tensor, modality: torch.Tensor, valid: int, video_rows: int = 0
    ) -> tuple[ForwardContext, torch.Tensor, int, int]:
        """Compute request-scoped layout once; no mutable state on the model."""
        group = self.layout.sp
        total = modality.shape[0]
        if total % group.world_size:
            raise ValueError(f"{total} rows do not split evenly over {group.world_size} ranks")
        share = total // group.world_size
        start = group.rank * share
        end = start + share
        is_text = modality == TEXT
        ctx = ForwardContext(modality[start:end], valid, [share] * group.world_size, video_rows)
        rope = self.pre_adapter.rope(coords[start:end])
        return ctx, rope, int(is_text[:start].sum()), int(is_text[:end].sum())

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
        *,
        video_rows: int = 0,
        packed_metadata: tuple[ForwardContext, torch.Tensor, int, int] | None = None,
    ) -> torch.Tensor:
        """One denoising forward on the whole sequence (the same on every rank).

        ``x`` ``[L, 64]`` fp32 video / audio latent rows (zeros elsewhere);
        ``text`` ``[n, text_in_channels]`` the features of the n TEXT rows in
        row order (zeros for padding); ``coords`` ``[L, 9 or 10]``;
        ``modality`` ``[L]``; ``time_features`` ``[L, time_channel_dim]``
        written over the first channels of the embedding. The first ``valid``
        rows are tokens, the rest padding, and ``L`` divides by the sequence-
        parallel degree. Returns ``[L, 64]`` fp32 (video rows use the first
        ``video_in_channels``).
        """

        group = self.layout.sp
        ctx, rope, first, last = packed_metadata or self.prepare_metadata(coords, modality, valid, video_rows)
        x, time_features = (shard_sequence(tensor, ctx.split_sizes, group)[0] for tensor in (x, time_features))
        hidden = self.pre_adapter(x, text[first:last], ctx)
        hidden[:, : time_features.shape[-1]] = time_features[ctx.perm].to(hidden.dtype)
        pending = [hidden]
        del hidden
        hidden = _run_module(self.block, pending, rope, ctx)
        return gather_sequence(self.post_adapter(hidden, ctx), ctx.split_sizes, group)


# --- Original modeling.py 1317-1333. No other runtime code differs. ---
class UpstreamPost:
    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if _use_mhc_kernels(s) and out.dtype == h_post.dtype == h_res.dtype == s.dtype:
            from .layers.cuda.mhc_kernels import mhc_post_mix

            return mhc_post_mix(s, out, h_post, h_res)
        if _use_npu_mhc_kernels(s) and out.dtype == h_post.dtype == h_res.dtype == s.dtype:
            from .layers.npu.mhc_kernels import mhc_post_mix

            return mhc_post_mix(s, out, h_post, h_res)
        if len(slices := _mhc_slices(s)) > 1:
            mixed = torch.empty_like(s)
            for part in slices:
                mixed[part] = Magi2HyperConnection.post(s[part], out[part], h_post[part], h_res[part])
            return mixed
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


POST = {"A": UpstreamPost.post, "B": Magi2HyperConnection.post}

# --- Research driver. Post selector, untimed instrumentation and, in the explicit
# fullref control only, the reference attention backend for both arms. ---

# key: (kind, tokens, number of parameter sets, width, FFN, Q heads, KV heads, D)
# Width 6144 with D=96 selects upstream portable attention rather than score_v2.
# Follow-up only. Hold a real single-layer path at local row budgets.
# These grids and hops are synthetic. No claim of full-resolution or multi-rank execution.
NATIVE_T = int(os.environ.get("MAGI2_NATIVE_T", "8193"))
GRIDS = {8193: ((8,28,36),64,65), 11738: ((26,15,30),22,16),
         28420: ((63,15,30),54,16), 32068: ((63,15,30),54,16)}
if NATIVE_T not in GRIDS:
    raise ValueError("Unsupported sequence length")
PLANS = {
    "short1":    ("chain",  257, 1, 6144,   256, 64,  8, 128),
    "edge1":     ("chain", 8191, 1, 6144,   256, 64,  8, 128),
    "chain1":    ("chain", 8192, 1, 6144,   256, 64,  8, 128),
    "chain3":    ("chain", 8193, 3, 6144,   256, 64,  8, 128),
    "long1":     ("chain",28420, 1, 6144,   256, 64,  8, 128),
    "long3":     ("chain",28420, 3, 6144,   256, 64,  8, 128),
    "micro":     ("dit",    257, 3,  256,   512,  8,  2,  32),
    "portable":  ("dit",   8193, 3, 6144,   512, 64,  8,  96),
    "fullref":   ("dit",   8193, 3, 6144, 16384, 64,  8, 128),
    "native":    ("dit",   NATIVE_T, 3, 6144, 16384, 64,  8, 128),
}
WEIGHT_SEED = 298110
TRACE_SEED = 298140
PAIR_SEED = 298200
DEVICE = None
NPU = None
torch_npu = None


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bytes_of(t):
    for chunk in t.split(512):
        yield chunk.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def tensor_hash(x):
    h = hashlib.sha256()
    for chunk in bytes_of(x):
        h.update(chunk)
    return h.hexdigest()


def seed(value):
    torch.manual_seed(value)
    if NPU is not None:
        NPU.manual_seed_all(value)


def sync():
    if NPU is not None:
        NPU.synchronize()


def setup(dev, record):
    global DEVICE, NPU, torch_npu
    require(not dist.is_initialized(), "Run in a rank-local process")
    os.environ["MAGI2_DETERMINISTIC"] = "0"
    os.environ["MAGI2_MHC_FUSION"] = "0"
    torch.set_num_threads(2)
    require(not torch.are_deterministic_algorithms_enabled(), "Deterministic fallback would hide the candidate")
    if dev == "npu":
        import torch_npu as backend

        torch_npu = backend
        NPU = torch.npu
        NPU.set_device(0)
        DEVICE = torch.device("npu:0")
        chip = NPU.get_device_name(0)
        record.update(chip=chip, torch_npu=backend.__version__, cann=str(getattr(torch.version, "cann", None)),
                      has_score_v2=hasattr(backend, "npu_fused_infer_attention_score_v2"))
        require(chip == "Ascend910_9362" and not is_a5(DEVICE), "Pinned to the measured 910C/A3 only")
        require(not torch.is_autocast_enabled("npu"), "Autocast is outside the measured scope")
    else:
        DEVICE = torch.device("cpu")
        record["chip"] = "CPU control; NPU optimization disabled"
    probe = torch.zeros(1, 4, 6144, dtype=torch.bfloat16, device=DEVICE)
    require(not _use_mhc_kernels(probe) and not _use_npu_mhc_kernels(probe), "Fused post selected")
    require(_use_npu_kernels(probe) == (NPU is not None), "Unexpected platform")
    method_ids = {k: digest(inspect.getsource(f).encode()) for k, f in POST.items()}
    require(method_ids == METHOD_SHA256, "Post method digest mismatch")
    require((_A3_MHC_POST_MIN_ROWS, _A3_MHC_POST_CHUNK_ROWS) == (8192, 256), "Wrong A3 thresholds")
    record.update(device=str(DEVICE), torch=torch.__version__, methods=method_ids, min_rows=8192, rows_bound=256,
                  pre_sha256=digest(inspect.getsource(Magi2HyperConnection.pre).encode()),
                  sinkhorn_sha256=digest(inspect.getsource(Magi2HyperConnection._sinkhorn).encode()),
                  forward_sha256=digest(inspect.getsource(Magi2TransformerLayer.forward).encode()),
                  deterministic=False, fusion_flag=os.environ["MAGI2_MHC_FUSION"])


class Chain(nn.Module):
    """No attention in this case. Feed the real pre read into the real gated MLP."""

    def __init__(self, cfg, modalities):
        super().__init__()
        self.hc = Magi2HyperConnection(cfg, modalities)
        self.mlp = Magi2MLP(cfg.hidden_size, cfg.intermediate_size, modalities, Magi2ParallelGroup(None, 1, 0))

    def forward(self, s, ctx):
        h_post, h_res, branch = self.hc.pre(s, ctx)
        pending = [branch]
        del branch
        out = _run_module(self.mlp, pending, ctx)
        return (Magi2HyperConnection.post(s, out, h_post, h_res),)


def build(case, row):
    kind, t, mods, width, mid, h, g, d = PLANS[case]
    row.update(case=case, kind=kind, t=t, modalities=mods, width=width, intermediate_size=mid,
               sinkhorn_iterations=20, four_streams=True)
    if case == "native" and NPU is not None:
        require(NPU.device_count()==1 and NPU.mem_get_info()[0] >= (32<<30), "single visible idle A3 required")
        require(hasattr(torch_npu, "npu_fused_infer_attention_score_v2"), "The NPU runtime lacks score_v2")
    if NPU is not None and (case.startswith("long") or case in ("native", "fullref", "portable")):
        if hasattr(NPU, "mem_get_info"):
            free, _ = NPU.mem_get_info()
            row["free_bytes_before_model"] = int(free)
            require(free >= (24 if case.startswith("long") else 16) * (1 << 30), "Insufficient A3 headroom")
    cfg = Magi2Config(num_layers=1, hidden_size=width, intermediate_size=mid, head_dim=d, num_heads_q=h,
                      num_heads_kv=g, multimodal_layers=(0,) if mods == 3 else (), moe=Magi2MoEConfig(layers=()))
    cfg.validate()
    require(cfg.sinkhorn_iterations == 20 and cfg.num_streams == 4, "Wrong mHC parameters")
    seed(WEIGHT_SEED)
    # Allocate directly on the target device, without building a duplicate state dict.
    with torch.device(DEVICE):
        model = Chain(cfg, mods) if kind == "chain" else Magi2Transformer(cfg)
    model.to(device=DEVICE).eval()
    weights = {}
    for name, p in model.named_parameters():
        require(p.device.type == DEVICE.type, "Wrong weight device")
        if p.ndim == 2:
            p.normal_(mean=0, std=0.6 / math.sqrt(p.shape[-1]))
        elif name.endswith("norm.weight"):
            p.fill_(1)
        else:
            p.normal_(mean=0, std=0.02)
        weights[name] = dict(shape=list(p.shape), dtype=str(p.dtype))
    row["parameter_count"] = sum(p.numel() for p in model.parameters())
    row["parameters"] = weights
    row["weight_seed"] = WEIGHT_SEED
    row["weight_bytes"] = sum(p.numel() * p.element_size() for p in model.parameters())
    if kind == "chain":
        # Three active modalities, even if the single projection is shared. As in the
        # transformer, feed pre in modality order and pass the real ForwardContext.
        kinds = torch.tensor([VIDEO] * (t - 65) + [AUDIO] * 32 + [TEXT] * 33,
                             dtype=torch.int64, device=DEVICE)
        ctx = ForwardContext(kinds, t, [t], t - 65)
        require(list(ctx.sizes) == [t - 65, 32, 33], "Incorrect context")
        row.update(attention="none", sizes=list(ctx.sizes))

        def inputs(sample_seed):
            seed(sample_seed)
            x = torch.randn(t, 4, width, device=DEVICE, dtype=torch.bfloat16)
            return lambda: model(x, ctx)

    else:
        grid, a, l = GRIDS[t] if case == "native" else (((3,8,8) if case=="micro" else (4,28,36)), 32, 33)
        extra = 3648 if case=="native" and t==32068 else 0
        require(math.prod(grid) + a + l + extra == t, "Wrong planned sequence length")
        if case in ("native", "fullref"):
            require(row["parameter_count"] == 1381872496 and row["weight_bytes"] == 3036073408,
                    "Expected one full-width MAGI-2 dense layer with both adapters")
        row.update(q_heads=h, kv_heads=g, head_dim=d, ref_attention_override=(case == "fullref"),
                   attention=("score_v2" if case == "native" else "upstream_torch"),
                   sizes=[math.prod(grid)+extra, a, l], latent_grid=list(grid), audio_hops=a, text_rows=l, layers=1,
                   ref_rows=extra, budget_only=True, ranks=1)
        seed(WEIGHT_SEED + 1)
        text = torch.randn(l, cfg.text_in_channels, device=DEVICE, dtype=torch.float32)
        refs = Magi2References()
        if extra:
            refs.images.append(torch.randn(48,1,16,32, device=DEVICE, dtype=torch.float32))
            refs.videos.append(torch.randn(48,14,8,28, device=DEVICE, dtype=torch.float32))
        sequence = Magi2Sequence(Magi2GenerationConfig(), grid=grid, audio_len=a,
                                 text=text, refs=refs, device=DEVICE, world_size=1)
        row.update(image_spans=sequence.image_spans,video_spans=sequence.ref_video_spans,
                   text_sha256=tensor_hash(sequence.text),modality_sha256=tensor_hash(sequence.modality),
                   coords_sha256=tensor_hash(sequence.coords),
                   ref_sha256=[tensor_hash(v) for v in refs.images+refs.videos])
        if extra:
            require(sequence.image_spans[0]["start"]==28420 and sequence.ref_video_spans[0]["start"]==28932,
                    "Wrong reference slots")
            row["ref_packed_sha256"]=tensor_hash(sequence.static_x[28420:])
        require(sequence.total == sequence.valid == t, "Incorrect sequence")
        times = torch.tensor([0.0] + [0.625] * (grid[0] - 1), dtype=torch.float32, device=DEVICE)

        def inputs(sample_seed):
            seed(sample_seed)
            video = torch.randn(48, *grid, device=DEVICE, dtype=torch.float32)
            audio = torch.randn(a, 64, device=DEVICE, dtype=torch.float32)
            return lambda: sequence.forward(model, video, times, audio, 0.375)

    sync()
    return inputs


def output_fingerprint(x):
    # Standard checksums of native tensor bytes, flattened in logical C order.
    h, md = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    count = 0
    for piece in bytes_of(x):
        count += len(piece)
        h.update(piece)
        md.update(piece)
    require(count == x.numel() * x.element_size(), "Digest byte count mismatch")
    return dict(bytes=count, sha256=h.hexdigest(), md5=md.hexdigest())


def compare(a, b, row, hashes):
    expected = ([("hidden", (row["t"], 4, row["width"]))] if row["kind"] == "chain"
                else [("video", (48, *row["latent_grid"])), ("audio", (row["audio_hops"],64))])
    dtype = torch.bfloat16 if row["kind"] == "chain" else torch.float32
    require(len(a) == len(b) == len(expected), "Wrong number of outputs")
    out = []
    for x, y, (name, shape) in zip(a, b, expected, strict=True):
        require(tuple(x.shape) == tuple(y.shape) == shape and x.dtype == y.dtype == dtype, "Wrong shape or dtype")
        require(x.device == y.device == DEVICE, "Output moved off target device")
        # An exact logical comparison cannot detect a signed-zero change. Also
        # compare the integer bit pattern of EVERY corresponding element.
        equal = bool(torch.equal(x,y))
        inttype = torch.int16 if dtype == torch.bfloat16 else torch.int32
        different, finite = [], []
        for p, q in zip(x.split(512), y.split(512), strict=True):
            different.append(torch.count_nonzero(p.contiguous().view(inttype) != q.contiguous().view(inttype)))
            finite.append(torch.isfinite(p).all() & torch.isfinite(q).all())
        entry = dict(output=name, shape=list(shape), dtype=str(dtype), elements=x.numel(),
                     bytes=x.numel()*x.element_size(), torch_equal=equal,
                     bit_mismatches=int(torch.stack(different).sum().item()),
                     finite=bool(torch.stack(finite).all().item()))
        if hashes or not equal or entry["bit_mismatches"] or not entry["finite"]:
            u, v = output_fingerprint(x), output_fingerprint(y)
            entry.update(first_hash=u["sha256"], second_hash=v["sha256"], first_md5=u["md5"], second_md5=v["md5"])
        if not equal or entry["bit_mismatches"] or not entry["finite"]:
            # Bounded memory. Preserve the first differing coordinate and both raw
            # encodings even for a signed zero or a nonfinite value.
            offset, worst = 0, 0.0
            for p, q in zip(x.split(128), y.split(128), strict=True):
                u, v = p.contiguous().cpu().flatten(), q.contiguous().cpu().flatten()
                iu, iv = u.view(inttype), v.view(inttype)
                mask = (iu != iv) | ~torch.isfinite(u) | ~torch.isfinite(v)
                if "first_issue" not in entry and bool(mask.any()):
                    idx = int(mask.to(torch.int8).argmax())
                    entry["first_issue"] = dict(flat_index=offset+idx, first=str(float(u[idx])),
                                                second=str(float(v[idx])), first_bits=int(iu[idx]),
                                                second_bits=int(iv[idx]))
                delta = (u.float()-v.float()).abs()
                finite_delta = torch.where(torch.isfinite(delta), delta, 0.0)
                worst = max(worst, float(finite_delta.max()))
                offset += u.numel()
            entry["max_finite_abs_difference"] = worst
        out.append(entry)
    return out


def valid(outputs):
    return all(v["torch_equal"] and v["bit_mismatches"] == 0 and v["finite"] and
               v.get("first_hash") == v.get("second_hash") and
               v.get("first_md5") == v.get("second_md5") for v in outputs)


def pair_fingerprints(outputs):
    return {arm: {v["output"]: {"bytes": v["bytes"], "md5": v[key+"_md5"], "sha256": v[key+"_hash"]}
                  for v in outputs} for arm,key in (("A","first"),("B","second"))}


def trace_call(row, arm, call):
    # Instrument a single unmeasured forward. Keep the timed path free of wrappers.
    posts, sizes = [], []
    original = Magi2HyperConnection.post
    old_einsum = torch.einsum
    t, width = row["t"], row["width"]
    chunked = NPU is not None and arm == "B" and width == 6144 and t >= 8192
    expected = [min(256, t - start) for start in range(0, t, 256)] if chunked else [t]

    calls = {"pre":0, "sinkhorn":0, "mlp":0, "score_v2":0, "upstream_torch":0}
    watch = {Magi2HyperConnection.pre.__code__:"pre", Magi2HyperConnection._sinkhorn.__code__:"sinkhorn",
             Magi2MLP.forward.__code__:"mlp", _fused_attention.__code__:"score_v2",
             _torch_attention_with_lse.__code__:"upstream_torch"}
    prior_profiler = sys.getprofile()

    def profile(frame, event, arg):
        if event == "call":
            key = watch.get(frame.f_code)
            if key is not None:
                calls[key] += 1

    def tracked_einsum(equation, *ops, **kwargs):
        if equation == "tij,tjc->tic":
            sizes.append(len(ops[1]))
        return old_einsum(equation, *ops, **kwargs)

    def tracked_post(s, out, hp, hr):
        shapes = [(t,4,width), (t,width), (t,4), (t,4,4)]
        tensors = (s, out, hp, hr)
        require([tuple(x.shape) for x in tensors] == shapes, "Unexpected pre or branch dimensions")
        require(all(x.dtype == torch.bfloat16 and x.device == DEVICE for x in tensors), "Wrong post inputs")
        require(_use_npu_kernels(s) == (NPU is not None), "A3 guard mismatch")
        sizes.clear()
        sync()
        NPU.reset_peak_memory_stats()
        live, reserved = NPU.memory_allocated(), NPU.memory_reserved()
        y = POST[arm](s, out, hp, hr)
        sync()
        row.setdefault("post_peaks",{}).setdefault(arm,[]).append(
            dict(live=live,reserved=reserved,peak=NPU.max_memory_allocated()-live,
                 peak_reserved=NPU.max_memory_reserved(),increment_reserved=NPU.max_memory_reserved()-reserved))
        require(tuple(y.shape) == shapes[0] and y.dtype == s.dtype, "Wrong residual")
        require(sizes == expected, f"Wrong residual chunk trace: {sizes} vs {expected}")
        require(s.is_contiguous(), "A3 benchmark assumes a contiguous residual")
        record = dict(shapes=shapes, strides=[list(z.stride()) for z in tensors], chunks=list(sizes),
                      write_gates_sha256=tensor_hash(hp), mixer_sha256=tensor_hash(hr),
                      residual_sha256=tensor_hash(y), branch_sha256=tensor_hash(out))
        posts.append(record)
        return y

    try:
        torch.einsum = tracked_einsum
        Magi2HyperConnection.post = staticmethod(tracked_post)
        sys.setprofile(profile)
        result = call()
    finally:
        sys.setprofile(prior_profiler)
        torch.einsum = old_einsum
        Magi2HyperConnection.post = staticmethod(original)
    require(len(posts) == (1 if row["kind"] == "chain" else 2), "Incorrect post call count")
    row.setdefault("observed_calls", {})[arm] = calls
    require(calls["pre"] == calls["sinkhorn"] == len(posts) and calls["mlp"] == 1, "Incomplete mHC/MLP trace")
    for key in ("score_v2", "upstream_torch"):
        require(calls[key] == int(row["attention"] == key), f"Unexpected attention trace: {calls}")
    return result, posts


def launch(arm, call, timed):
    original = Magi2HyperConnection.post
    try:
        Magi2HyperConnection.post = staticmethod(POST[arm])
        sync()
        if not timed:
            result = call()
            sync()
            return result
        stat = {}
        if NPU is not None:
            start, stop = NPU.Event(enable_timing=True), NPU.Event(enable_timing=True)
            NPU.reset_peak_memory_stats()
            stat["live_bytes"] = int(NPU.memory_allocated())
            stat["reserved_bytes"] = int(NPU.memory_reserved())
        wall = time.perf_counter()
        if NPU is not None:
            start.record()
        result = call()
        if NPU is not None:
            stop.record()
        sync()
        stat["wall_ms"] = (time.perf_counter() - wall) * 1000
        if NPU is not None:
            stat["ms"] = float(start.elapsed_time(stop))
            stat["max_allocated_bytes"] = int(NPU.max_memory_allocated())
            stat["max_reserved_bytes"] = int(NPU.max_memory_reserved())
            stat["peak"] = stat["max_allocated_bytes"] - stat["live_bytes"]
            require(stat["ms"] > 0 and stat["wall_ms"] > 0 and stat["peak"] >= 0, "Bad device measurement")
        return result, stat
    finally:
        Magi2HyperConnection.post = staticmethod(original)


@torch.inference_mode()
def study(name, row, count, save):
    row["phase"] = "building"
    save()
    if NPU is not None:
        NPU.empty_cache()
    sample = build(name, row)
    row["phase"] = "branch_trace"
    save()
    call = sample(TRACE_SEED)
    a, ta = trace_call(row, "A", call)
    b, tb = trace_call(row, "B", call)
    row["trace"] = {"seed": TRACE_SEED, "A": ta, "B": tb, "outputs": compare(a,b,row,True)}
    row["trace"]["same_intermediates"] = all(
        {k:v for k,v in x.items() if k != "chunks"} == {k:v for k,v in y.items() if k != "chunks"}
        for x,y in zip(ta, tb, strict=True))
    del a, b
    row["phase"] = "repeat_control"
    save()
    # Both repeat controls are direct, uninstrumented calls on the very same input.
    # Keep at most two output tuples alive across these checks.
    for arm, prefix in (("A","first"), ("B","second")):
        u = launch(arm, call, False)
        v = launch(arm, call, False)
        outputs = compare(u, v, row, True)
        del u, v
        row["repeat_"+arm] = outputs
        row["trace"]["matches_repeat_"+arm] = all(
            ref[prefix+"_hash"] == control["first_hash"] and ref[prefix+"_md5"] == control["first_md5"]
            for ref, control in zip(row["trace"]["outputs"], outputs, strict=True))
        save()
    row["controls"] = dict(
        AA=valid(row["repeat_A"]), BB=valid(row["repeat_B"]),
        AB=valid(row["trace"]["outputs"]), intermediates=row["trace"]["same_intermediates"],
        direct_matches_trace=row["trace"]["matches_repeat_A"] and row["trace"]["matches_repeat_B"],
    )
    row["exercised_chunking"] = all(len(post["chunks"]) > 1 for post in tb)
    row["expected_chunking"] = NPU is not None and row["width"] == 6144 and row["t"] >= 8192
    save()
    require(row["exercised_chunking"] == row["expected_chunking"], "Missed the expected chunking path")
    require(all(row["controls"].values()), "Invalid numerical controls; see AA/BB and AB records")
    row["phase"] = "warmup"
    save()
    for arm in "ABBA":
        launch(arm, call, False)
    del call
    row["phase"] = "paired"
    row["pairs"] = []
    save()
    for i in range(count):
        s = PAIR_SEED + i
        call = sample(s)
        p = dict(seed=s, order="AB" if i % 2 == 0 else "BA")
        y = {}
        for arm in p["order"]:
            y[arm], p[arm] = launch(arm, call, True)
        p["outputs"] = compare(y["A"],y["B"],row,i==0)
        if i == 0:
            row["first_pair_fingerprints"] = pair_fingerprints(p["outputs"])
        p["equal"] = valid(p["outputs"])
        del y, call
        row["pairs"].append(p)
        save()
        require(p["equal"], f"Numerical check failed at seed {s}")
    row["summary"] = {}
    for metric in (["ms","wall_ms","peak"] if NPU is not None else ["wall_ms"]):
        a = [p["A"][metric] for p in row["pairs"]]
        b = [p["B"][metric] for p in row["pairs"]]
        am, bm = statistics.median(a), statistics.median(b)
        row["summary"][metric] = dict(A=am, B=bm, delta=bm-am, B_lower=sum(x>y for x,y in zip(a,b)),
                                      B_median_not_higher=bm<=am,
                                      paired_ratio=statistics.median(x/y for x,y in zip(a,b)) if min(b)>0 else None,
                                      orders={o:{"A":statistics.median(p["A"][metric] for p in row["pairs"] if p["order"]==o),
                                                 "B":statistics.median(p["B"][metric] for p in row["pairs"] if p["order"]==o)}
                                              for o in ("AB","BA")})
    # A complete run can show a regression. Never suppress or relabel it.
    row["point_check"] = None if NPU is None else {
        "both_time_medians_not_higher": all(row["summary"][k]["B_median_not_higher"] for k in ("ms","wall_ms")),
        "peak_median_lower": row["summary"]["peak"]["delta"] < 0,
    }
    row["phase"] = "complete"
    save()
    print(name, row["parameter_count"], row["summary"], flush=True)


@contextlib.contextmanager
def attention_mode(case):
    # The fullref control deliberately uses the original FP32 PyTorch attention
    # at D=128 even though the ordinary A3 path would select score_v2.
    # It is never selected automatically in place of a failing native case.
    global _torch_attention_with_lse
    old = _torch_attention_with_lse
    def no_reference(*args, **kwargs):
        raise RuntimeError("Reference attention would invalidate the long-sequence comparison")
    try:
        require(case=="native" and NPU is not None, "native A3 only")
        _torch_attention_with_lse = no_reference
        yield
    finally:
        _torch_attention_with_lse = old


class Tee:
    def __init__(self, stream, copy):
        self.stream, self.copy = stream, copy

    def write(self, s):
        self.copy.write(s)
        self.copy.flush()
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()
        self.copy.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["npu","cpu"], required=True)
    parser.add_argument("--cases", nargs="+", choices=list(PLANS), default=["edge1","chain1","chain3"])
    parser.add_argument("--pairs", type=int, choices=[2,4,6,8,12,16], default=4)
    parser.add_argument("--out-dir", type=Path, default=Path.cwd())
    opts = parser.parse_args()
    if opts.device!="npu" or opts.cases!=["native"] or opts.pairs!=12:
        parser.error("use --device npu --cases native --pairs 12")
    if len(set(opts.cases)) != len(opts.cases):
        parser.error("Do not duplicate cases")
    if opts.device == "cpu" and any(k in ("long1","long3","portable","fullref","native") for k in opts.cases):
        parser.error("These cases require 910C")
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="magi2-chain-v7-", dir=str(opts.out_dir.resolve())))
    print("REPORT_DIR", work, flush=True)
    start = time.monotonic()
    data = dict(status="starting", base=UPSTREAM, original_blob=UPSTREAM_MODEL_BLOB,
                experimental_blob=BLOBS["modeling.py"], patch_sha256=EXPERIMENT_PATCH, sources=BLOBS,
                driver_sha256=digest(Path(__file__).read_bytes()), planned=opts.cases, per_case_pairs=opts.pairs,
                python=sys.version, byteorder=sys.byteorder, weights="seeded random; untrained", full_model=False,
                notes=["one local rank", "no vLLM service or model checkpoint", "Attention wrapper forwards to the original kernel",
                       "Triton disabled; MAGI2_MHC_FUSION=0", "synthetic tensor inputs", "same inputs and weights per A/B",
                       "ABBA warmup after unmeasured AB trace plus independent A/A and B/B", "first arm's result retained in second arm's live bytes",
                       "peak delta includes returned tensors", "same-device repeated samples; no general inference",
                       "status=complete means the audit ran; check point_check and order-specific timings separately",
                       "fullref changes both attention arms explicitly; no implicit fallback on native"],
                rows=[])

    def save():
        data["seconds"] = round(time.monotonic()-start, 3)
        tmp = work / "result.json.part"
        tmp.write_text(json.dumps(data, ensure_ascii=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        tmp.replace(work / "result.json")

    with (work/"run.log").open("x",encoding="utf-8") as f, contextlib.redirect_stdout(Tee(sys.stdout,f)), \
            contextlib.redirect_stderr(Tee(sys.stderr,f)):
        try:
            save()
            setup(opts.device, data)
            print("Verified", data["chip"], data["methods"], flush=True)
            data["status"]="running"
            for name in opts.cases:
                row={"case":name}
                data["rows"].append(row)
                print("Start", name, flush=True)
                with attention_mode(name):
                    study(name, row, opts.pairs, save)
            data["status"]="complete"
        except Exception as exc:
            data["status"]="failed"
            data["error"]=repr(exc)[:1200]
            traceback.print_exc()
        finally:
            save()
            print("Final",data["status"],work,flush=True)
    return 0 if data["status"]=="complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
