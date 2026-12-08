"""Template: extract features from YOUR trained model.

    padprobe extract --manifest manifest.csv --model py:examples/my_model.py:build \
        --out feats_mymodel.npz

`build(device)` returns (preprocess, forward):
    preprocess  PIL image -> CHW float tensor (use the transform your model was trained with)
    forward     (N, C, H, W) tensor -> (N, D) features

For an end-to-end trained detector, take the layer before the final classifier:
that is the representation the detector actually decides from. A forward hook
avoids editing the model code.
"""

import torch
import torchvision.transforms as T

CHECKPOINT = "path/to/your_model.pth"
FEATURE_LAYER = "backbone"      # name of the module whose OUTPUT you want, see model.named_modules()


def load_model():
    # Replace with however you construct your network.
    from torchvision.models import resnet50
    m = resnet50(num_classes=2)
    state = torch.load(CHECKPOINT, map_location="cpu")
    m.load_state_dict(state.get("state_dict", state))
    return m


def build(device):
    model = load_model().eval().to(device)
    layer = dict(model.named_modules())[FEATURE_LAYER]
    store = {}
    layer.register_forward_hook(lambda mod, inp, out: store.__setitem__("h", out))

    preprocess = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def forward(x):
        model(x)
        h = store["h"]
        if h.ndim == 4:                    # conv map -> global average pool
            h = h.mean((2, 3))
        elif h.ndim == 3:                  # ViT tokens -> CLS token
            h = h[:, 0]
        return h

    return preprocess, forward
