import torch

from diffusion.noise_samplers import GaussianNoiseSampler


def test_gaussian_noise_sampler_sample_like_supports_generator():
    sampler = GaussianNoiseSampler()
    x = torch.zeros(2, 3, 4, 4, dtype=torch.float32)

    generator_a = torch.Generator().manual_seed(123)
    generator_b = torch.Generator().manual_seed(123)

    sample_a = sampler.sample_like(x, generator=generator_a)
    sample_b = sampler.sample_like(x, generator=generator_b)

    assert sample_a.shape == x.shape
    assert sample_a.dtype == x.dtype
    assert sample_a.device == x.device
    assert torch.equal(sample_a, sample_b)
