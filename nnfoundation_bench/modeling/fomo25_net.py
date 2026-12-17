"""FOMO25 network in plain torch (D47), re-exported by ``fomo25`` on first use so that torch
stays a lazy import. Module names match the checkpoint keys after stripping ``model.``."""

import torch
import torch.nn.functional as F
from torch import nn

STAGE_CHANNELS = (32, 64, 128, 256, 512)
LATENT_CHANNELS = 256  # mu_shared and mu_modality each


class ConvNormAct(nn.Module):
    """Upstream ``ConvDropoutNormNonlin`` without dropout (p = 0): Conv3d 3^3 + bias ->
    InstanceNorm3d(affine) -> LeakyReLU(0.01)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, kernel_size=3, padding=1, bias=True)
        self.norm = nn.InstanceNorm3d(c_out, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(1e-2, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DoubleConv(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = ConvNormAct(c_in, c_out)
        self.conv2 = ConvNormAct(c_out, c_out)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class FomoEncoder(nn.Module):
    """Upstream ``UNetEncoder`` (``unet.py``, one input channel, 32 starting filters):
    ``in_conv``, then ``MaxPool3d(2)`` + ``encoder_conv<k>`` for k = 1..4."""

    def __init__(self):
        super().__init__()
        c = STAGE_CHANNELS
        self.in_conv = DoubleConv(1, c[0])
        self.pool1, self.encoder_conv1 = nn.MaxPool3d(2), DoubleConv(c[0], c[1])
        self.pool2, self.encoder_conv2 = nn.MaxPool3d(2), DoubleConv(c[1], c[2])
        self.pool3, self.encoder_conv3 = nn.MaxPool3d(2), DoubleConv(c[2], c[3])
        self.pool4, self.encoder_conv4 = nn.MaxPool3d(2), DoubleConv(c[3], c[4])

    def forward(self, x) -> list:
        """The 5 stage outputs, full resolution first, the bottleneck (stride 16) last."""
        x0 = self.in_conv(x)
        x1 = self.encoder_conv1(self.pool1(x0))
        x2 = self.encoder_conv2(self.pool2(x1))
        x3 = self.encoder_conv3(self.pool3(x2))
        x4 = self.encoder_conv4(self.pool4(x3))
        return [x0, x1, x2, x3, x4]


class FomoFeatures(nn.Module):
    """``FomoEncoder`` plus the ``mu_shared`` / ``mu_modality`` heads of upstream
    ``MultiModalUNetVAE`` (1x1 Conv3d 992 -> 256 each)."""

    def __init__(self):
        super().__init__()
        self.encoder = FomoEncoder()
        self.conv_mu_shared = nn.Conv3d(sum(STAGE_CHANNELS), LATENT_CHANNELS, 1)
        self.conv_mu_modality = nn.Conv3d(sum(STAGE_CHANNELS), LATENT_CHANNELS, 1)

    def forward(self, x, features: str = "bottleneck"):
        """``bottleneck`` (512), ``shared`` / ``modality`` (the means mu, 256 each) or
        ``latent`` (``[mu_shared, mu_modality]``, 512), on the bottleneck grid."""
        stages = self.encoder(x)
        if features == "bottleneck":
            return stages[-1]
        if features not in ("shared", "modality", "latent"):
            raise ValueError(f"Unknown FOMO25 features {features!r}")
        # Every stage average-pooled to the bottleneck grid, in stage order (992 channels).
        grid = stages[-1].shape[2:]
        pooled = torch.cat([F.adaptive_avg_pool3d(s, grid) for s in stages], dim=1)
        if features == "shared":
            return self.conv_mu_shared(pooled)
        if features == "modality":
            return self.conv_mu_modality(pooled)
        return torch.cat([self.conv_mu_shared(pooled), self.conv_mu_modality(pooled)], dim=1)
