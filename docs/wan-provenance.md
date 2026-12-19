<!-- SPDX-License-Identifier: Apache-2.0 -->

# Provenance records for the Wan Metal kernels

This file records where each kernel written for Wan2.1-on-Metal support came
from, so a reviewer can check that no outside code or design entered the tree
unannounced. One row per kernel; the date is the day the record was written.

| path | licence | sources | statement | date |
|---|---|---|---|---|
| `backends/metal/crates/metal/shaders/attention_contiguous.metal` | Apache-2.0 (ours); code taken from the vendored MLX steel headers keeps their `Copyright © 2024 Apple Inc.` line and carries MLX's MIT copyright and permission notice in the kernel's header (todo 10) | written fresh, only from the in-tree MLX steel headers (`backends/metal/crates/metal/shaders/mlx_steel_attn/`, whose Apple copyright line is kept; MLX's MIT licence text is not in the tree) and the FlashAttention-2 paper (Dao, 2023, arXiv:2307.08691) | No omni-foundation code or design was used. | 2026-12-19 |
