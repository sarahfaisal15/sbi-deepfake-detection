"""Training and validation datasets (TO DO, next step).

Plan (see HANDOVER.md section 10.1):
  - Read the video ids from splits/train.json (720 videos) or splits/val.json (140).
  - List faces/original/<id>/*.png from the AI-Project notebook output.
  - For each face: load it with faces.load_face(), make (real, fake) with sbi.self_blend(),
    crop both around the landmarks with a small random margin, resize to the model's input
    size (380x380 for EfficientNet-B4), and normalise with the backbone's timm data config.
  - Return the pair with labels real = 0, fake = 1, so a batch has N real + N fake.
  - Validation uses a fixed random seed so its SBI fakes are the same every epoch.
"""
import json


def load_split_ids(split_json):
    """Return the video ids in an official FF++ split file.

    The file is a list of [a, b] pairs; the real videos are a.mp4 and b.mp4.
    """
    with open(split_json) as f:
        pairs = json.load(f)
    return sorted({v for pair in pairs for v in pair})


# class SBIDataset(torch.utils.data.Dataset):
#     def __init__(self, face_root, video_ids, size=380, train=True): ...
#     def __len__(self): ...
#     def __getitem__(self, i): ...  # returns real_tensor, fake_tensor
