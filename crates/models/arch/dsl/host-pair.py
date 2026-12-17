# SPDX-License-Identifier: Apache-2.0
@tensor_forward(f32_inputs=[])
def host_pair(a, b):
    twice = add(a, a)
    out = add(twice, b)
    return out
