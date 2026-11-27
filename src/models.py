"""Backbones for the architecture comparison.

The 5 models, all trained the same way (see HANDOVER.md section 10.3).
All timm names below were checked with timm 1.0.29 (the Kaggle version).

  name            timm model name                                  input   params
  efficientnet    tf_efficientnet_b4.ap_in1k (the SBI paper's)      380    17.6 M
  xception        legacy_xception.tf_in1k (the original Xception)   299    20.8 M
  resnet50        resnet50.a1_in1k                                  224    23.5 M
  vit             vit_base_patch16_224.augreg2_in21k_ft_in1k        224    85.8 M
  mesonet         Meso4, written from scratch below (no pretraining) 256    ~28 K

The official SBI code uses EfficientNet-B4 with AdvProp ImageNet weights
(efficientnet_pytorch, advprop=True). In timm the same weights are "tf_efficientnet_b4.ap_in1k".
"""
import torch
from torch import nn

TIMM_NAMES = {
    "efficientnet": "tf_efficientnet_b4.ap_in1k",
    "xception": "legacy_xception.tf_in1k",
    "resnet50": "resnet50.a1_in1k",
    "vit": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
}

INPUT_SIZE = {
    "efficientnet": 380,
    "xception": 299,
    "resnet50": 224,
    "vit": 224,
    "mesonet": 256,
}


class Meso4(nn.Module):
    """MesoNet-4 (Afchar et al., WIFS 2018), input 256x256.

    4 small conv blocks (8, 8, 16, 16 filters) with batch norm and max pooling,
    then a 16-unit dense layer and the 2-class output, with dropout 0.5.
    """

    def __init__(self, num_classes=2):
        super().__init__()

        def block(c_in, c_out, k, pool):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(pool),
            )

        self.features = nn.Sequential(
            block(3, 8, 3, 2),     # 256 -> 128
            block(8, 8, 5, 2),     # 128 -> 64
            block(8, 16, 5, 2),    # 64 -> 32
            block(16, 16, 5, 4),   # 32 -> 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(16 * 8 * 8, 16),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, num_classes=2, pretrained=True):
    """Return the chosen backbone with a 2-class output (0 = real, 1 = fake)."""
    if name == "mesonet":
        return Meso4(num_classes)
    import timm
    return timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=num_classes)


def data_config(name):
    """Return (input_size, mean, std) for a backbone, as used in its pretraining."""
    if name == "mesonet":
        return INPUT_SIZE[name], (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    import timm
    from timm.data import resolve_data_config
    cfg = resolve_data_config({}, model=timm.create_model(TIMM_NAMES[name], pretrained=False))
    return cfg["input_size"][-1], tuple(cfg["mean"]), tuple(cfg["std"])


def count_params(model):
    """Number of trainable parameters, in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
