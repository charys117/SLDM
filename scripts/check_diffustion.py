import enum
import os
import sys
import numpy as np

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

openai_repo = os.environ.get("OPENAI_DDPM_REPO", "/home/chenyu/openai-ddpm")
if not os.path.isdir(openai_repo):
    raise FileNotFoundError(
        f"OpenAI DDPM repo not found at {openai_repo}. "
        "Set OPENAI_DDPM_REPO to the repo path."
    )
if openai_repo not in sys.path:
    sys.path.insert(0, openai_repo)

from improved_diffusion import script_util as oa_script
from improved_diffusion import gaussian_diffusion as oa_gd

import diffusion.gaussian_diffusion as gd
from diffusion.respace import SpacedDiffusion, space_timesteps
from diffusion.noise_samplers import PVNNoiseSampler


def create_ours_diffusion(
    *,
    steps,
    learn_sigma,
    sigma_small,
    noise_schedule,
    use_kl,
    predict_xstart,
    rescale_timesteps,
    rescale_learned_sigmas,
    timestep_respacing,
    noise_sampler,
    pvn_alpha,
    pvn_beta,
    pvn_clamp_p,
    pvn_clamp_v,
    pvn_clamp_eps,
):
    betas = gd.get_named_beta_schedule(noise_schedule, steps)
    if use_kl:
        loss_type = gd.LossType.RESCALED_KL
    elif rescale_learned_sigmas:
        loss_type = gd.LossType.RESCALED_MSE
    else:
        loss_type = gd.LossType.MSE

    if not timestep_respacing:
        timestep_respacing = [steps]

    ns = None
    if noise_sampler == "pvn":
        ns = PVNNoiseSampler(
            alpha=pvn_alpha,
            beta=pvn_beta,
            clamp_p=pvn_clamp_p,
            clamp_v=pvn_clamp_v,
            clamp_eps=pvn_clamp_eps,
        )

    return SpacedDiffusion(
        use_timesteps=space_timesteps(steps, timestep_respacing),
        betas=betas,
        model_mean_type=(
            gd.ModelMeanType.START_X if predict_xstart else gd.ModelMeanType.EPSILON
        ),
        model_var_type=(
            gd.ModelVarType.LEARNED_RANGE
            if learn_sigma
            else (gd.ModelVarType.FIXED_SMALL if sigma_small else gd.ModelVarType.FIXED_LARGE)
        ),
        loss_type=loss_type,
        rescale_timesteps=rescale_timesteps,
        noise_sampler=ns,
    )


def _to_numpy(arr):
    if isinstance(arr, np.ndarray):
        return arr
    try:
        return np.array(arr)
    except Exception:
        return arr


def _compare_array(name, a, b, atol=0.0, rtol=0.0):
    a_np = _to_numpy(a)
    b_np = _to_numpy(b)
    if a_np.shape != b_np.shape:
        return False, f"shape mismatch {a_np.shape} vs {b_np.shape}"
    if not np.allclose(a_np, b_np, atol=atol, rtol=rtol):
        max_diff = float(np.max(np.abs(a_np - b_np)))
        return False, f"max_diff={max_diff}"
    return True, ""


def _compare_attr(name, a, b):
    if isinstance(a, enum.Enum) and isinstance(b, enum.Enum):
        if a.name != b.name:
            return False, f"{a.name} vs {b.name}"
        return True, ""
    if a != b:
        return False, f"{a} vs {b}"
    return True, ""


def _noise_sampler_signature(ns):
    if ns is None:
        return None
    fields = []
    for key in ("alpha", "beta", "clamp_p", "clamp_v", "clamp_eps"):
        if hasattr(ns, key):
            fields.append((key, getattr(ns, key)))
    return (type(ns).__name__, tuple(fields))


params = dict(
    steps=1000,
    learn_sigma=False,
    sigma_small=False,
    noise_schedule="linear",
    use_kl=False,
    predict_xstart=False,
    rescale_timesteps=True,
    rescale_learned_sigmas=True,
    timestep_respacing="",
    noise_sampler="pvn",
    pvn_alpha=1.8,
    pvn_beta=0.2,
    pvn_clamp_p=10.0,
    pvn_clamp_v=10.0,
    pvn_clamp_eps=100.0,
)

# OpenAI diffusion
openai_diff = oa_script.create_gaussian_diffusion(**params)
# Our diffusion
ours_diff = create_ours_diffusion(**params)

checks = []

# Scalar/meta checks
checks.append(("num_timesteps",) + _compare_attr("num_timesteps", ours_diff.num_timesteps, openai_diff.num_timesteps))
checks.append(("model_mean_type",) + _compare_attr("model_mean_type", ours_diff.model_mean_type, openai_diff.model_mean_type))
checks.append(("model_var_type",) + _compare_attr("model_var_type", ours_diff.model_var_type, openai_diff.model_var_type))
checks.append(("loss_type",) + _compare_attr("loss_type", ours_diff.loss_type, openai_diff.loss_type))
checks.append(("rescale_timesteps",) + _compare_attr("rescale_timesteps", ours_diff.rescale_timesteps, openai_diff.rescale_timesteps))

# SpacedDiffusion-specific
checks.append(("original_num_steps",) + _compare_attr("original_num_steps", ours_diff.original_num_steps, openai_diff.original_num_steps))
checks.append(("timestep_map",) + _compare_attr("timestep_map", ours_diff.timestep_map, openai_diff.timestep_map))
checks.append(("use_timesteps",) + _compare_attr("use_timesteps", sorted(ours_diff.use_timesteps), sorted(openai_diff.use_timesteps)))

# Noise sampler
checks.append(("noise_sampler",) + _compare_attr("noise_sampler", _noise_sampler_signature(ours_diff.noise_sampler), _noise_sampler_signature(openai_diff.noise_sampler)))

# Array checks
array_fields = [
    "betas",
    "alphas_cumprod",
    "alphas_cumprod_prev",
    "alphas_cumprod_next",
    "sqrt_alphas_cumprod",
    "sqrt_one_minus_alphas_cumprod",
    "log_one_minus_alphas_cumprod",
    "sqrt_recip_alphas_cumprod",
    "sqrt_recipm1_alphas_cumprod",
    "posterior_variance",
    "posterior_log_variance_clipped",
    "posterior_mean_coef1",
    "posterior_mean_coef2",
]
for name in array_fields:
    ok, msg = _compare_array(name, getattr(ours_diff, name), getattr(openai_diff, name))
    checks.append((name, ok, msg))

ok = True
for name, passed, detail in checks:
    status = "OK" if passed else "MISMATCH"
    if not passed:
        ok = False
    line = f"{status}: {name}"
    if detail:
        line += f" ({detail})"
    print(line)

if ok:
    print("All diffusion settings match OpenAI's.")
else:
    raise SystemExit(1)
