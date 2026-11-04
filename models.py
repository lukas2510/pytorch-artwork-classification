"""The two networks trained from scratch: the standard CNN of D-001 (MOD-1) and the residual CNN of D-002 (MOD-2).

build_model takes the model keys of a run's config.json, so evaluate.py can rebuild the network of any run record.
"""

import torch
from torch import nn

STANDARD_WIDTHS = [32, 64, 128, 256, 256]  # five blocks of two 3x3 convolutions, 2x2 max-pooling after each
STANDARD_HIDDEN = 512  # the head: flatten, two hidden fully connected layers of 512w, then the classes
RESIDUAL_WIDTHS = [32, 64, 128, 256]  # the stem has the first width; then four stages of two basic blocks
# Squeeze-and-excitation: reduction ratio 16 as in Hu et al. (2018), but at least 4 hidden units,
# because the narrow stages (32 channels at k = 1, 4 at k = 1/8) would otherwise squeeze to 2 or 0 units.
SE_REDUCTION = 16
SE_MIN_HIDDEN = 4


def scaled(channels, width):
    """Scale a channel count by the width factor, rounded to the nearest integer (k = 1.5 and 1/8 scale exactly)."""
    return max(1, round(channels * width))


def conv_bn(in_channels, out_channels, batch_norm, kernel_size=3, stride=1):
    """A convolution and its batch normalization, as a list of layers.

    Without batch normalization, the convolution gets the bias that batch normalization would make redundant.
    """
    conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2, bias=not batch_norm)
    return [conv, nn.BatchNorm2d(out_channels)] if batch_norm else [conv]


def standard_cnn(width, dropout, batch_norm, num_classes):
    """D-001: a VGG-style pyramid; 256 px halve five times to 8 px, which the head flattens."""
    layers, channels = [], 3
    for base in STANDARD_WIDTHS:
        for _ in range(2):
            layers += conv_bn(channels, scaled(base, width), batch_norm) + [nn.ReLU(inplace=True)]
            channels = scaled(base, width)
        layers.append(nn.MaxPool2d(2))
    hidden = scaled(STANDARD_HIDDEN, width)
    # Dropout after each hidden layer, as VGG places it (slides, page 58); p = 0 is the identity.
    layers += [
        nn.Flatten(),
        nn.Linear(channels * 8 * 8, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
        nn.Linear(hidden, num_classes),
    ]
    return nn.Sequential(*layers)


class SqueezeExcitation(nn.Module):
    """Weight each channel by a factor in [0, 1] computed from the global averages of all channels (slides, 141-147)."""

    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // SE_REDUCTION, SE_MIN_HIDDEN)
        self.excitation = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, channels), nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.excitation(x.mean(dim=(2, 3)))  # squeeze: global average pooling to one value per channel
        return x * weights[:, :, None, None]


class BasicBlock(nn.Module):
    """Two 3x3 convolutions; with shortcuts, the input is added before the last ReLU.

    The shortcut is the identity, or a 1x1 projection where the stride or the channel count changes.
    Without shortcuts the block keeps the same two convolutions but has no addition and no projection (ablation, H3).
    Squeeze-and-excitation reweights the branch before the addition, as in SE-ResNet (slides, page 145).
    """

    def __init__(self, in_channels, out_channels, stride, se, shortcuts, batch_norm):
        super().__init__()
        self.branch = nn.Sequential(
            *conv_bn(in_channels, out_channels, batch_norm, stride=stride), nn.ReLU(inplace=True),
            *conv_bn(out_channels, out_channels, batch_norm),
            *([SqueezeExcitation(out_channels)] if se else []),
        )
        self.shortcuts = shortcuts
        self.projection = nn.Identity()
        if shortcuts and (stride != 1 or in_channels != out_channels):
            projection = conv_bn(in_channels, out_channels, batch_norm, kernel_size=1, stride=stride)
            self.projection = nn.Sequential(*projection)

    def forward(self, x):
        out = self.branch(x)
        if self.shortcuts:
            out = out + self.projection(x)
        return torch.relu(out)


def residual_cnn(width, se, shortcuts, batch_norm, num_classes):
    """D-002: a stem halves 256 px to 128 px; stages 2 to 4 halve it again in their first block, to 16 px."""
    channels = scaled(RESIDUAL_WIDTHS[0], width)
    layers = conv_bn(3, channels, batch_norm) + [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
    for stage, base in enumerate(RESIDUAL_WIDTHS):
        stride = 1 if stage == 0 else 2
        layers += [
            BasicBlock(channels, scaled(base, width), stride, se, shortcuts, batch_norm),
            BasicBlock(scaled(base, width), scaled(base, width), 1, se, shortcuts, batch_norm),
        ]
        channels = scaled(base, width)
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, num_classes)]
    return nn.Sequential(*layers)


def build_model(model, width, *, dropout=None, se=None, shortcuts=None, batch_norm=True, num_classes=29):
    """Build the network for B x 3 x 256 x 256 images, He-initialized (residual CNN without batch norm: see below).

    The keywords mirror config.json, where a setting of the other model is null: None means the model's default
    (dropout 0; no squeeze-and-excitation, shortcuts on), and a setting given for the wrong model is an error.
    """
    if width <= 0:
        raise ValueError(f"width must be positive, not {width}")
    if model == "standard":
        if se is not None or shortcuts is not None:
            raise ValueError("se and shortcuts apply to the residual model only")
        network = standard_cnn(width, 0.0 if dropout is None else dropout, batch_norm, num_classes)
    elif model == "residual":
        if dropout is not None:
            raise ValueError("dropout applies to the standard model only")
        network = residual_cnn(width, bool(se), True if shortcuts is None else shortcuts, batch_norm, num_classes)
    else:
        raise ValueError(f"unknown model {model!r}")
    # He initialization (fan-in, for ReLU) for every convolution and linear layer, biases zero; batch normalization
    # keeps PyTorch's scale 1 and shift 0. The rule is the same for the few layers that no ReLU follows.
    for module in network.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    # Without batch normalization, He init lets each residual addition grow the activations (initial loss about 100
    # instead of ln 29). So the last convolution of each branch starts at zero and every block starts as its shortcut
    # (Fixup, Zhang et al. 2019; SkipInit, De and Smith 2020). Without shortcuts a zero branch would block the signal.
    if model == "residual" and not batch_norm and shortcuts is not False:
        for block in network.modules():
            if isinstance(block, BasicBlock):
                nn.init.zeros_([layer for layer in block.branch if isinstance(layer, nn.Conv2d)][-1].weight)
    return network


def count_parameters(module):
    """Number of trainable parameters (n_params in metrics.json)."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
