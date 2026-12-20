# SPDX-License-Identifier: Apache-2.0
# Derived from scratchy #1769 §3.5 and diffusers 0.43.0 (423ab905)
# pipelines/wan/pipeline_wan.py: the denoising loop :606, :613-641 — two
# denoiser calls per step, classifier-free guidance in diffusers' own
# `u + g·(c − u)` form at :639, the scheduler step at :641 — the VAE
# de-normalization :664-672 (`latents / latents_std + latents_mean`, done
# once inside wan_vae itself), the decode :673 and the post-processing :674
# ((x·0.5+0.5).clamp(0, 1), image_processor.py:235 — the step `scr generate`
# must also do, pinned by the gate, not done here);
# schedulers/scheduling_flow_match_euler_discrete.py: the timesteps :367
# (t = 1000·σ) feeding t_freq[step], the per-step dt :517-520 feeding
# dt[step], the update :520 wan_step performs.
"""The Wan2.1 text-to-video pipeline, a draft for #1770.

#1770 Model-row form: three declared inputs (`def wan_t2v(prompt_ids,
negative_ids, noise)`), no `@pipeline` — main's parser has no pipeline
grammar yet (parse_python.rs:628-632), so this draft lives in
tools/wan_reference/. It runs under the torch shims: each callee
(`umt5`, `wan_dit`, `wan_step`, `wan_vae`) is a carrier resolved the same
way this file is, loaded with its own weights and tables; `t_freq[step]`,
`dt[step]` and `freqs` are the tables named in configs/wan/arch.json,
built by tables.py's builders. The guidance is diffusers' own form
`u + g·(c − u)` (pipeline_wan.py:639), not #1769 §3.3's algebraically
equal `g·c + (1−g)·u`: equal within rounding, not bit for bit, and the
gate runs against diffusers.

#1770 open point 1, outcome A is written: umT5's weights go out of scope
before the denoising loop (text and text_neg are computed first and the
compiled pipeline drops the encoder), and each clip creates a fresh
ConvCache — empty is the zeroed state, so `past.zero()` at clip start
covers outcome B, where `past` is instead a pipeline input and umT5
stays resident. Open point 4, outcome A is written: the pipeline is a
scope and each carrier call borrows from it; under outcome B the
pipeline values live in a forward-wide scope — the body's text is the
same under both. The per-frame collection (`video.append(...)` plus one
row concat) is the compiled form's `video[frame] = wan_vae(latent[frame],
past, frame)` (#1769 §5): a play's output copies into its value's
buffer, so the compiled form has no concat op at all.

The pipeline returns raw frames: the (x·0.5+0.5).clamp(0, 1)
post-processing is `scr generate`'s step, checked by the gate against
the pipeline's own .frames with output_type="np".
"""

def wan_t2v(prompt_ids, negative_ids, noise):
    text = umt5(prompt_ids)
    text_neg = umt5(negative_ids)
    latent = noise
    for step in range(num_inference_steps):
        v_cond = wan_dit(latent, text, t_freq[step], freqs)
        v_uncond = wan_dit(latent, text_neg, t_freq[step], freqs)
        v = add(v_uncond, scalar_weight_mul(sub(v_cond, v_uncond), scalar(guidance_scale)))
        latent = wan_step(v, latent, dt[step])
    latent = reshape(latent, [latent_frames, grid_patches, patch_dim])
    past = ConvCache()
    video = []
    for frame in range(latent_frames):
        video.append(wan_vae(latent[frame], past, frame))
    return torch.cat(video, dim=0)
