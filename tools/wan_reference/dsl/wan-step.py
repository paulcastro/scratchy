# SPDX-License-Identifier: Apache-2.0
# Derived from diffusers 0.43.0 (423ab905)
# schedulers/scheduling_flow_match_euler_discrete.py: step :493-526 — the
# update `prev_sample = sample + dt * model_output` at :520 over the
# f32-widened sample (:507), and the cast back to the model output's dtype
# at :526, which an f32 latent refuses; pipelines/wan/pipeline_wan.py:639 —
# the guided velocity `u + g·(c − u)` this step consumes.
"""One flow-match Euler denoise update, a draft for #1770.

#1770 Model-row form: three declared inputs, no `@forward` — main's parser
(parse_python.rs:628-632) still refuses parameters, so this draft lives in
tools/wan_reference/. It runs under the torch shims (shims.make_env), and
it is the #1770 proof carrier (plan IS-7): a fixed shape with no weights,
no KV and three declared row inputs — the first caller of `row_mul` with an
activation row and of mixed element types.

Element contract (#1770 open point 3): the velocity is bf16 — what a bf16
denoiser emits and what `wan_step` sees; the latent and dt are f32, so the
product `dt·velocity` forms in f32 and the update stays f32. The reference
is `FlowMatchEulerDiscreteScheduler(shift=3.0).step(velocity.float(), t,
latent)`: the scheduler widens the sample and computes the update in f32;
with a bf16 model output it instead rounds the latent back at :526, which
the gate's --bf16-latent control shows as a nonzero difference against the
f32 DSL output — the f32-latent rule (#1769 §3.3's PR 11).
"""

def wan_step(velocity, latent, dt):
    return add(latent, row_mul(velocity, dt))
    # P3 B: return add(latent, row_mul(cast(velocity, f32), dt))
