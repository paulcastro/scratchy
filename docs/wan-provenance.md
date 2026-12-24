<!-- SPDX-License-Identifier: Apache-2.0 -->

# Provenance records for the Wan Metal kernels

This file records where each kernel written for Wan2.1-on-Metal support came
from, so a reviewer can check that no outside code or design entered the tree
unannounced. One row per kernel; the date is the day the record was written.

| path | licence | sources | statement | date |
|---|---|---|---|---|
| `backends/metal/crates/metal/shaders/attention_contiguous.metal` | Apache-2.0 (ours); code taken from the vendored MLX steel headers keeps their `Copyright © 2024 Apple Inc.` line and carries MLX's MIT copyright and permission notice in the kernel's header (todo 10) | written fresh, only from the in-tree MLX steel headers (`backends/metal/crates/metal/shaders/mlx_steel_attn/`, whose Apple copyright line is kept; MLX's MIT licence text is not in the tree) and the FlashAttention-2 paper (Dao, 2023, arXiv:2307.08691) | No omni-foundation code or design was used. | 2026-12-19 |
| `backends/metal/crates/metal/shaders/conv3d.metal` | Apache-2.0 (ours); the header retains the 2024 Apple copyright and MLX's MIT notice | existing Wan causal convolution and cache contract from `3e9d3c00`; uses in-tree `mlx_steel_gemm/{mma,loader}.h`, with MLX 0.32.4 `steel/conv/kernels/steel_conv_3d.h` as the tiling design reference and `steel/conv/loaders/loader_channel_l.h` (`Conv2DInputBlockLoaderSmallFilter`) as the design reference for the steel input loader's precomputed row bases, spatial masks, and channel-vector loads | No omni-foundation code or design was used. | 2026-12-21; loader added 2026-12-22 |
| `backends/metal/crates/metal/src/winograd.rs` and `shaders/conv3d.metal` Winograd stages | MIT coefficients (Apple copyright and MIT notice retained); Apache-2.0 kernel implementation using the in-tree MIT steel headers | MLX v0.32.4 [`conv.metal:343–385`](https://raw.githubusercontent.com/ml-explore/mlx/v0.32.4/mlx/backend/metal/kernels/conv.metal) (transposed/cropped coefficients) and [`conv.cpp:851–890,1446–1460`](https://raw.githubusercontent.com/ml-explore/mlx/v0.32.4/mlx/backend/metal/conv.cpp) (thresholds and frame batching); Lavin & Gray (2015), [Fast Algorithms for Convolutional Neural Networks](https://arxiv.org/abs/1509.09308); Barabasz et al. (2020), [Error Analysis and Improving the Accuracy of Winograd Convolution for Deep Neural Networks](https://arxiv.org/abs/1803.10986), Thm. 4 and §4.6 (D8 test bound) | No omni-foundation code or design was used. | 2026-12-23 |
