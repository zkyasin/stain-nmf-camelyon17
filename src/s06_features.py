"""Step 6. Three ways to describe a patch with a vector of numbers.

1. colour: 14 hand-made features (mean and spread of RGB and OD, plus image sharpness).
   Simple and easy to interpret, but very sensitive to staining.
2. resnet: a ResNet-50 trained on everyday photos (ImageNet). 2048 numbers per patch.
3. phikon: a vision transformer trained by Owkin on 40 million pathology patches
   (self-supervised). 768 numbers per patch. It has seen many hospitals and stains.

We compute the three representations for the raw images and for both normalised versions.
The deep networks are frozen: we only use them to turn images into vectors, and all the
learning is done afterwards with the methods of the course.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoImageProcessor, ViTModel

from nmf import rgb_to_od

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH = 128


def colour_features(images):
    feats = []
    for start in range(0, len(images), 500):
        x = images[start:start + 500].astype(np.float64)
        od = rgb_to_od(images[start:start + 500])
        grey = x.mean(axis=3)
        gy, gx = np.gradient(grey, axis=(1, 2))
        sharpness = np.sqrt(gx ** 2 + gy ** 2)
        feats.append(np.column_stack([
            x.mean(axis=(1, 2)), x.std(axis=(1, 2)),          # 3 + 3: colour
            od.mean(axis=(1, 2)), od.std(axis=(1, 2)),        # 3 + 3: optical density
            sharpness.mean(axis=(1, 2)), sharpness.std(axis=(1, 2)),  # 2: texture
        ]))
    return np.vstack(feats)


@torch.no_grad()
def deep_features(images, model, mean, std, take):
    """Resize 96 -> 224 pixels, normalise like the network's training data, embed."""
    mean = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
    out = []
    for start in range(0, len(images), BATCH):
        x = torch.from_numpy(images[start:start + BATCH]).to(DEVICE)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        out.append(take(model((x - mean) / std)).cpu().numpy())
    return np.vstack(out)


def load_networks():
    """The two frozen networks, with the input normalisation each one expects."""
    resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    resnet.fc = torch.nn.Identity()          # keep the 2048-d vector before the classifier
    resnet = resnet.eval().to(DEVICE)
    phikon = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval().to(DEVICE)
    proc = AutoImageProcessor.from_pretrained("owkin/phikon")
    return {
        "resnet": (resnet, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], lambda out: out),
        "phikon": (phikon, proc.image_mean, proc.image_std,
                   lambda out: out.last_hidden_state[:, 0]),   # CLS token
    }


def all_features(images, networks):
    """The three representations of a set of images."""
    feats = {"colour": colour_features(images)}
    for name, (model, mean, std, take) in networks.items():
        feats[name] = deep_features(images, model, mean, std, take)
    return feats


def main():
    networks = load_networks()
    versions = {
        "raw": np.load("../data/sample.npz")["images"],
        "nmf": np.load("../data/images_nmf.npy"),
        "macenko": np.load("../data/images_macenko.npy"),
    }
    for name, images in versions.items():
        feats = all_features(images, networks)
        for key, value in feats.items():
            assert np.isfinite(value).all(), (name, key)
            print(name, key, value.shape)
        np.savez(f"../data/features_{name}.npz", **feats)


if __name__ == "__main__":
    main()
