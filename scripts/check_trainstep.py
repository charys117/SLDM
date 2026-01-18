import os
import sys

# Must be set before importing torch for deterministic cublas behavior.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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

import torch

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from improved_diffusion import script_util as oa_script

import diffusion.gaussian_diffusion as gd
from diffusion.respace import SpacedDiffusion, space_timesteps
from diffusion.noise_samplers import PVNNoiseSampler
from models.ddpm import Model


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


def _strip_unet_prefix(key: str) -> str:
    return key[len("unet.") :] if key.startswith("unet.") else key


def _compare_tensor(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
    diff = (a - b).abs()
    print(f"{name}: max_diff={diff.max().item():.6g} mean_diff={diff.mean().item():.6g}")


def _collect_grad_map(model: torch.nn.Module) -> dict:
    grads = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        grads[_strip_unet_prefix(name)] = param.grad.detach().cpu()
    return grads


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

# Build OpenAI model + diffusion
openai_model = oa_script.create_model(
    image_size=32,
    num_channels=128,
    num_res_blocks=3,
    learn_sigma=False,
    class_cond=False,
    use_checkpoint=False,
    attention_resolutions="16,8",
    num_heads=4,
    num_heads_upsample=-1,
    use_scale_shift_norm=True,
    dropout=0.1,
)
openai_diff = oa_script.create_gaussian_diffusion(**params)

# Build our model + diffusion
p = {
    "data": {"image_size": 32, "channels": 3},
    "model": {
        "model_channels": 128,
        "num_res_blocks": 3,
        "dropout": 0.1,
        "attn_resolutions": [16, 8],
        "resamp_with_conv": True,
        "num_heads": 4,
        "num_heads_upsample": -1,
        "use_scale_shift_norm": True,
        "learn_sigma": False,
    },
}
our_model = Model(p)
our_diff = create_ours_diffusion(**params)

# Align weights
our_model.load_state_dict({f"unet.{k}": v for k, v in openai_model.state_dict().items()})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
openai_model.to(device)
our_model.to(device)

openai_opt = torch.optim.AdamW(openai_model.parameters(), lr=1e-4, weight_decay=0.0)
our_opt = torch.optim.AdamW(our_model.parameters(), lr=1e-4, weight_decay=0.0)

num_steps = 1000
log_every = 100
base_seed = 1234
drop_seed_offset = 100000

max_loss_diff = 0.0
max_grad_diff = 0.0
max_param_diff = 0.0

openai_model.train()
our_model.train()

def _param_max_diff() -> float:
    ours_params = {_strip_unet_prefix(n): p for n, p in our_model.named_parameters()}
    max_diff = 0.0
    for name, p_oa in openai_model.named_parameters():
        p_ours = ours_params.get(name)
        if p_ours is None:
            continue
        diff = (p_oa.detach() - p_ours.detach()).abs()
        max_diff = max(max_diff, diff.max().item())
    return max_diff

step_iter = range(num_steps)
if tqdm is not None:
    step_iter = tqdm(step_iter, desc="trainstep-check", unit="step")

for step in step_iter:
    torch.manual_seed(base_seed + step)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(base_seed + step)
    B = 4
    x = torch.randn(B, 3, 32, 32, device=device)
    t = torch.randint(0, params["steps"], (B,), device=device)
    noise = torch.randn_like(x)

    openai_opt.zero_grad(set_to_none=True)
    our_opt.zero_grad(set_to_none=True)

    torch.manual_seed(base_seed + step + drop_seed_offset)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(base_seed + step + drop_seed_offset)
    losses_oa = openai_diff.training_losses(openai_model, x, t, noise=noise)
    loss_oa = losses_oa["loss"].mean()

    torch.manual_seed(base_seed + step + drop_seed_offset)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(base_seed + step + drop_seed_offset)
    losses_ours = our_diff.training_losses(our_model, x, t, noise=noise)
    loss_ours = losses_ours["loss"].mean()

    loss_diff = (loss_oa - loss_ours).abs().item()
    max_loss_diff = max(max_loss_diff, loss_diff)

    loss_oa.backward()
    loss_ours.backward()

    if step % log_every == 0 or step == num_steps - 1:
        openai_grads = _collect_grad_map(openai_model)
        our_grads = _collect_grad_map(our_model)
        missing = set(openai_grads) - set(our_grads)
        extra = set(our_grads) - set(openai_grads)
        if missing or extra:
            print(f"step={step} grad_missing={missing} grad_extra={extra}")
        else:
            max_step_grad = 0.0
            for name in openai_grads:
                diff = (openai_grads[name] - our_grads[name]).abs()
                max_step_grad = max(max_step_grad, diff.max().item())
            max_grad_diff = max(max_grad_diff, max_step_grad)

    openai_opt.step()
    our_opt.step()

    if step % log_every == 0 or step == num_steps - 1:
        step_param_diff = _param_max_diff()
        max_param_diff = max(max_param_diff, step_param_diff)
        msg = (
            f"step={step} loss_diff={loss_diff:.6g} "
            f"grad_max_diff={max_grad_diff:.6g} param_max_diff={max_param_diff:.6g}"
        )
        if tqdm is not None and hasattr(step_iter, "write"):
            step_iter.write(msg)
        else:
            print(msg)

print(f"final: max_loss_diff={max_loss_diff:.6g} max_grad_diff={max_grad_diff:.6g} max_param_diff={max_param_diff:.6g}")
