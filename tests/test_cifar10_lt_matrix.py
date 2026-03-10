from core.config import load_toml
from scripts.run_cifar10_lt_matrix import BASE_CONFIG, MATRIX, build_command


def test_cifar10_lt_base_config_declares_benchmark_defaults():
    cfg = load_toml(BASE_CONFIG)

    assert cfg["benchmark"]["id"] == "cifar10_lt"
    assert cfg["data"]["name"] == "cifar10_lt"
    assert cfg["diffusion"]["noise_sampler"] == "gaussian"
    assert cfg["eval"]["fid"]["feature_extractor"] == "inception_v3"
    assert cfg["eval"]["diagnostics"]["coverage"] is True


def test_cifar10_lt_matrix_contains_required_variants():
    variant_ids = {variant["id"] for variant in MATRIX}

    assert "gaussian" in variant_ids
    assert "stable-a18-b00-elementwise_v" in variant_ids
    assert "stable-a18-b02-elementwise_v" in variant_ids
    assert "stable-a18-b05-elementwise_v" in variant_ids
    assert "stable-a18-b07-elementwise_v" in variant_ids
    assert "stable-a15-b05-elementwise_v" in variant_ids
    assert "stable-a18-b02-isotropic" in variant_ids


def test_cifar10_lt_matrix_only_changes_run_name_and_noise_params():
    allowed_keys = {
        "run.name",
        "diffusion.noise_sampler",
        "diffusion.pvn_alpha",
        "diffusion.pvn_beta",
        "diffusion.pvn_mode",
    }

    for variant in MATRIX:
        override_keys = {override.split("=", 1)[0] for override in variant["overrides"]}
        assert override_keys.issubset(allowed_keys)
        assert "run.name" in override_keys


def test_build_command_expands_overrides_for_variant():
    command = build_command("stable-a18-b02-isotropic")

    assert command[1:4] == ["run.py", "--config", BASE_CONFIG]
    assert "diffusion.pvn_mode='isotropic'" in command
