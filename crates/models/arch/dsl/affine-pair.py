# SPDX-License-Identifier: Apache-2.0
@tensor_forward(f32_inputs=[])
def affine_pair(a):
    y = gemm(a, proj)
    out = bias_add(y, proj.bias)
    return out
