import os
import sys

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

from improved_diffusion.script_util import create_model as oa_create_model
from models.ddpm import Model

# OpenAI model
oa = oa_create_model(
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

# Our model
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
ours = Model(p)

oa_sd = oa.state_dict()
our_sd = ours.state_dict()

# Normalize our keys by stripping the wrapper prefix.
def _strip_unet_prefix(key: str) -> str:
    return key[len("unet.") :] if key.startswith("unet.") else key

our_sd_stripped = {_strip_unet_prefix(k): v for k, v in our_sd.items()}

missing = set(oa_sd) - set(our_sd_stripped)
extra = set(our_sd_stripped) - set(oa_sd)
shape_mismatch = [
    (k, our_sd_stripped[k].shape, oa_sd[k].shape)
    for k in oa_sd
    if k in our_sd_stripped and our_sd_stripped[k].shape != oa_sd[k].shape
]

print("missing:", missing)
print("extra:", extra)
print("shape_mismatch:", shape_mismatch)
print("param_count:", sum(p.numel() for p in ours.parameters()), sum(p.numel() for p in oa.parameters()))

# Functional check: copy weights and compare outputs
ours.load_state_dict({f"unet.{k}": v for k, v in oa_sd.items()})
x = torch.randn(2, 3, 32, 32)
t = torch.randint(0, 1000, (2,))
with torch.no_grad():
    y_oa = oa(x, t)
    y_ours = ours(x, t)
print("max_diff:", (y_oa - y_ours).abs().max().item())
