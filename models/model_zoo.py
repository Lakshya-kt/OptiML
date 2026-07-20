"""
Model Zoo
---------
Returns architectures used in the compression benchmark.
weights=None avoids any network download - models train from scratch on the
target dataset, so this works fully offline.
"""
import torch
import torch.nn as nn
import torchvision.models as tvm


def get_model(name: str, num_classes: int = 10) -> nn.Module:
    name = name.lower()

    if name == "resnet18":
        m = tvm.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m

    if name == "resnet50":
        m = tvm.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m

    if name == "mobilenet_v3_small":
        m = tvm.mobilenet_v3_small(weights=None, num_classes=num_classes)
        return m

    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=None, num_classes=num_classes)
        return m

    if name == "vit_tiny":
        # torchvision has no vit_tiny preset, so we build one directly.
        return TinyViT(num_classes=num_classes)

    raise ValueError(f"Unknown model: {name}")


class TinyViT(nn.Module):
    """Small ViT built by hand (patch embed + a few transformer blocks)."""

    def __init__(self, img_size=32, patch_size=4, dim=128, depth=4, heads=4, num_classes=10):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 4,
                                            batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        b = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # B, N, D
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return self.head(x)


MODEL_REGISTRY = ["resnet18", "resnet50", "mobilenet_v3_small", "efficientnet_b0", "vit_tiny"]
