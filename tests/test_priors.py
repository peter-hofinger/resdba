"""The edge prior: the thin network wrapper, with a fake model, and the affine fit."""

from types import SimpleNamespace

import torch

from resdba.priors import fit_to_depth, relative_inverse_depth


def test_images_are_resized_to_whole_patches_and_back() -> None:
    sizes = []

    def model(pixel_values: torch.Tensor) -> SimpleNamespace:
        sizes.append(tuple(pixel_values.shape))
        assert pixel_values.dtype == torch.bfloat16
        return SimpleNamespace(predicted_depth=pixel_values[:, 0])

    ramp = torch.linspace(0, 1, 504).expand(5, 378, 504)
    found = relative_inverse_depth(ramp[..., None].expand(-1, -1, -1, 3), model, batch=4)
    assert sizes == [(4, 3, 518, 686), (1, 3, 518, 686)]
    assert found.shape == (5, 378, 504)
    torch.testing.assert_close(found, (ramp - 0.485) / 0.229, atol=0.03, rtol=0)


def test_fit_undoes_scale_and_shift_despite_blurred_edges() -> None:
    generator = torch.Generator().manual_seed(0)
    depth = 1 + 3 * torch.rand(2, 20, 30, generator=generator, dtype=torch.float64)
    blurred = depth.clone()
    blurred[:, :, 14:16] = 10.0
    found = fit_to_depth(7.0 / depth + 2.0, blurred)
    torch.testing.assert_close(found, depth, rtol=2e-3, atol=0)
    # The fit follows the scale of the depth exactly.
    torch.testing.assert_close(fit_to_depth(7.0 / depth + 2.0, 5 * blurred), 5 * found)


def test_fit_stays_positive_where_the_network_goes_below_the_horizon() -> None:
    depth = torch.linspace(1, 9, 100, dtype=torch.float64).reshape(1, 10, 10)
    inverse = 1 / depth
    inverse[0, 0, 0] = -5.0
    found = fit_to_depth(inverse, depth)
    assert (found > 0).all()
    assert found.max() <= 2 * depth.max() + 1e-9
