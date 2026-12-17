"""RoMa v2 for a whole scene: each view encoded once, pairs decoded in batches.

Upstream encodes both images anew for every pair and refines the warp at strides 4, 2
and 1. The encoders see one image at a time, so here they run once per view. The warp is
read from the stride-4 refiner by default: the solver needs a match every few pixels.
"""

from collections.abc import Iterator
from functools import cache

import torch
from torch.nn import functional
from torch.nn.utils.fusion import fuse_conv_bn_eval

REFINERS = (4, 2, 1)  # strides of the upstream warp refiners

CHUNK = 1 << 12  # pixels whose windows are read at once


def lattice_correlation(
    feature0: torch.Tensor,
    feature1: torch.Tensor,
    warp: torch.Tensor,
    _window: torch.Tensor,
    batch: int,
    count: int,
    channels: int,
    radius: int,
    height: int,
    width: int,
    *_rest: object,
) -> torch.Tensor:
    """RoMa v2's local correlation from whole-pixel dot products, same values.

    The window offsets are whole feature pixels, so all ``(2r + 1)^2`` bilinear samples of a
    pixel share one fractional offset. Correlating with the ``(2r + 2)^2`` whole pixels
    around it and interpolating the results is the same as interpolating the features.
    """
    x = (warp[..., 0] + 1) * width / 2 - 0.5
    y = (warp[..., 1] + 1) * height / 2 - 0.5
    left, top = x.floor(), y.floor()
    fx, fy = (x - left)[:, None, None], (y - top)[:, None, None]
    side = 2 * radius + 2
    offset = torch.arange(-radius, radius + 2, device=warp.device)
    u = left.long()[..., None, None] + offset
    v = top.long()[..., None, None] + offset[:, None]
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    start = (torch.arange(batch, device=warp.device) * height * width).view(-1, 1, 1, 1, 1)
    at = start + v.clamp(0, height - 1) * width + u.clamp(0, width - 1)
    half = torch.float16 if warp.is_cuda else feature0.dtype  # CPUs multiply halves slowly
    source, target = (
        f.permute(0, 2, 3, 1).reshape(-1, channels).to(half) for f in (feature0, feature1)
    )
    dots = torch.cat(
        [
            torch.bmm(target[rows], query[..., None])
            for query, rows in zip(
                source.split(CHUNK), at.view(-1, side**2).split(CHUNK), strict=True
            )
        ]
    )
    dots = dots.view(batch, height, width, side, side).to(feature0.dtype) * inside
    dots = dots.permute(0, 3, 4, 1, 2) / channels**0.5
    rows = dots[:, :-1] * (1 - fy) + dots[:, 1:] * fy
    out = rows[:, :, :-1] * (1 - fx) + rows[:, :, 1:] * fx
    return out.reshape(batch, count, height, width)


def fuse_norms(refiner: torch.nn.Module) -> None:
    """Fold each batch norm into the convolution before it and store channels last."""
    for block in (refiner.block1, *refiner.hidden_blocks):
        if isinstance(block.norm, torch.nn.BatchNorm2d):
            block.conv_depthwise = fuse_conv_bn_eval(block.conv_depthwise, block.norm)
            block.norm = torch.nn.Identity()
        block.to(memory_format=torch.channels_last)


class SceneMatcher:
    """RoMa v2 on one set of images, on the device that holds the model."""

    def __init__(self, model: torch.nn.Module, *, size: int, stride: int, batch: int) -> None:
        """Wrap an upstream model; ``stride`` is the last refiner's, ``batch`` in pairs."""
        self.model, self.size, self.batch = model, size, batch
        self.device = next(model.parameters()).device
        self.strides = [s for s in REFINERS if s >= stride]
        self.coarse: list[torch.Tensor] = []
        self.fine: dict[int, torch.Tensor] = {}

    @torch.inference_mode()
    def encode(self, images: torch.Tensor, batch: int = 4) -> torch.Tensor:
        """Encode ``(V, H, W, 3)`` in [0, 1]; return unit descriptors ``(V, C)``."""
        store: list[torch.Tensor] = []
        for at in range(0, len(images), batch):
            square = functional.interpolate(
                images[at : at + batch].to(self.device).permute(0, 3, 1, 2).float(),
                (self.size, self.size),
                mode="bicubic",
                antialias=True,
            )
            fine = self.fine_features(square)
            found = [*self.model.f(square), *(fine[s] for s in self.strides)]
            # Filled in place: joining batches afterwards would hold every feature twice.
            store = store or [x.new_empty((len(images), *x.shape[1:])) for x in found]
            for whole, part in zip(store, found, strict=True):
                whole[at : at + batch] = part
        levels = len(store) - len(self.strides)
        self.coarse = store[:levels]
        self.fine = dict(zip(self.strides, store[levels:], strict=True))
        pooled = self.coarse[-1].float().mean((1, 2))
        return functional.normalize(pooled - pooled.mean(0), dim=-1)

    def fine_features(self, square: torch.Tensor) -> dict[int, torch.Tensor]:
        """Run the fine CNN; keep the strides that are refined."""
        features = self.model.refiner_features(square)
        return {s: features[s] for s in self.strides}

    @torch.inference_mode()
    def decode(
        self, pairs: list[tuple[int, int]]
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield ``pairs (2B, 2)``, warp ``(2B, h, w, 2)``, overlap and precision.

        RoMa states its precision in pixels of its square input at every stride. Here it is
        per unit of the image side, so that it does not depend on the input size.

        The first half of every batch runs from ``i`` to ``j``, the second half back.
        """
        for part in torch.tensor(pairs, device=self.device).split(self.batch):
            i, j = part.unbind(1)
            out = self.model.matcher(
                [level[i].float() for level in self.coarse],
                [level[j].float() for level in self.coarse],
                img_A=None,  # the released head does not read the images
                img_B=None,
                bidirectional=True,
            )
            warp = torch.cat((out["warp_AB"], out["warp_BA"]))
            confidence = torch.cat((out["confidence_AB"], out["confidence_BA"]))
            del out
            source, target = torch.cat((i, j)), torch.cat((j, i))
            scale = torch.full((2,), self.size / self.model.anchor_width, device=self.device)
            for stride in self.strides:
                side = self.size // stride
                warp, confidence = (resized(x, side) for x in (warp, confidence))
                refined = self.model.refiners[str(stride)](
                    f_A=self.fine[stride][source],
                    f_B=self.fine[stride][target],
                    prev_warp=warp,
                    prev_confidence=confidence,
                    scale_factor=scale,
                )
                warp, confidence = refined["warp"], refined["confidence"]
            directed = torch.stack((source, target), dim=1)
            precision = confidence[..., 1:4] * self.size**2
            yield directed, warp, confidence[..., 0].sigmoid(), precision


def resized(maps: torch.Tensor, side: int) -> torch.Tensor:
    """Resize ``(B, h, w, C)`` bilinearly to ``(B, side, side, C)``."""
    if maps.shape[1] == side:
        return maps
    out = functional.interpolate(maps.permute(0, 3, 1, 2), (side, side), mode="bilinear")
    return out.permute(0, 2, 3, 1)


@cache
def load_roma() -> torch.nn.Module:
    """Return the pretrained RoMa v2 (needs the ``eval`` extra), loaded once and made faster.

    Upstream chooses the device, CUDA when available.
    """
    from romav2 import RoMaV2, local_correlation

    local_correlation.native_torch_local_corr = lattice_correlation
    model = RoMaV2()
    for refiner in model.refiners.values():
        fuse_norms(refiner)
    return model
