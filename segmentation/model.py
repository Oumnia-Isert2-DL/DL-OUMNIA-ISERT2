"""VGG16-BN convolutional features and four skip-connected decoder blocks."""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models import VGG16_BN_Weights
from torchvision.models.vgg import cfgs, make_layers

WEIGHTS = VGG16_BN_Weights.IMAGENET1K_V1


def weight_path():
    return Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.rsplit("/", 1)[1]


def pretrained_features():
    path = weight_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Pretrained weights required at {path}. Download requires permission."
        )
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not digest.startswith("6c64b313"):
        raise ValueError("Cached weights failed the official filename hash check")
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Bind the checkpoint tensors directly. Avoid allocating a second encoder
    # while the large legacy classification checkpoint is resident.
    with torch.device("meta"):
        features = make_layers(cfgs["D"], batch_norm=True)
    features.load_state_dict(
        {
            k.removeprefix("features."): v
            for k, v in state.items()
            if k.startswith("features.")
        },
        strict=True,
        assign=True,
    )
    return features


class DecoderBlock(nn.Module):
    def __init__(self, inputs, skip, outputs):
        super().__init__()
        self.up = nn.ConvTranspose2d(inputs, outputs, 2, stride=2)
        layers = []
        for channels in (outputs + skip, outputs):
            layers.extend(
                [
                    nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                    nn.BatchNorm2d(outputs),
                    nn.ReLU(inplace=True),
                ]
            )
        self.convs = nn.Sequential(*layers)

    def forward(self, x, skip):
        return self.convs(torch.cat([self.up(x), skip], dim=1))


class VGGUNet(nn.Module):
    def __init__(self, weights=WEIGHTS, trainable_stages=(), *, train_encoder_bn=False):
        super().__init__()
        self.train_encoder_bn = train_encoder_bn
        if weights is WEIGHTS:
            features = pretrained_features()
        elif weights is None:
            features = make_layers(cfgs["D"], batch_norm=True)
        else:
            raise ValueError("Unsupported weights")
        # Each block after E1 starts with the preceding spatial max pool.
        bounds = (0, 6, 13, 23, 33, 43)
        self.encoder = nn.ModuleList(
            features[start:end] for start, end in zip(bounds, bounds[1:])
        )
        self.decoder = nn.ModuleList(
            DecoderBlock(*sizes)
            for sizes in [
                (512, 512, 256),
                (256, 256, 128),
                (128, 128, 64),
                (64, 64, 32),
            ]
        )
        self.head = nn.Conv2d(32, 3, 1)
        if any(
            type(stage) is not int or stage not in range(1, 6)
            for stage in trainable_stages
        ):
            raise ValueError("trainable_stages must contain encoder stage numbers 1..5")
        for stage, block in enumerate(self.encoder, 1):
            block.requires_grad_(stage in trainable_stages)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Keep pretrained BN statistics fixed even during selective fine-tuning.
        if not self.train_encoder_bn:
            self.encoder.eval()
        return self

    def forward(self, images):
        skips = []
        x = images
        for block in self.encoder:
            x = block(x)
            skips.append(x)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = block(x, skip)
        return self.head(x)

    def parameter_counts(self):
        encoder = sum(p.numel() for p in self.encoder.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {
            "total": total,
            "encoder": encoder,
            "decoder_head": total - encoder,
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
