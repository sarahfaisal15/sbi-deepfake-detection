"""Backbones for the architecture comparison (TO DO).

The 5 models, all trained the same way (see HANDOVER.md section 10.3):

  name            timm model name (check it exists in timm 1.0.29)   input size
  efficientnet    "tf_efficientnet_b4.ap_in1k"  (the SBI paper's)     380
  xception        "legacy_xception" or "xception41"                   299
  resnet50        "resnet50"                                         224
  vit             "vit_base_patch16_224"                             224
  mesonet         Meso4 / MesoInception4, written from scratch here   256

Check names with: timm.list_models("tf_efficientnet_b4*", pretrained=True)
"""

INPUT_SIZE = {
    "efficientnet": 380,
    "xception": 299,
    "resnet50": 224,
    "vit": 224,
    "mesonet": 256,
}


def build_model(name, num_classes=2):
    """Return the chosen backbone with a 2-class output (TO DO).

    Sketch:
        import timm
        if name == "mesonet":
            return Meso4(num_classes)
        return timm.create_model(TIMM_NAMES[name], pretrained=True, num_classes=num_classes)
    """
    raise NotImplementedError


# class Meso4(torch.nn.Module):
#     """MesoNet (Afchar et al., WIFS 2018): 4 small conv blocks + 2 dense layers."""
