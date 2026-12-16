"""The model: which network, how images enter it, how it is saved.

Our solution in short (details in the About tab of the app):
  * every network starts from its ImageNet weights, gets a new head (dropout + Linear with 5 outputs)
    and is fully fine-tuned (all layers free, smaller learning rate for the old layers);
  * the final model is an ensemble of several fine-tuned networks (the three allowed architectures);
  * at prediction time each image is seen under the 8 "flip / quarter-turn" views (test-time augmentation)
    and all the probabilities are averaged.
"""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 256                                                    # native size of the photos
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def make_eval_transform(size=IMAGE_SIZE):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean=MEAN, std=STD)])


# What every image goes through before entering the network (validation, test, app).
eval_transform = make_eval_transform(IMAGE_SIZE)


def head_of(model, name):
    """Return (parent, attribute) of the last Linear layer, so it can be read or replaced."""
    if name == "resnet18":
        return model, "fc"
    return model.classifier, str(len(model.classifier) - 1)


def build_model(name, pretrained=True, dropout=0.3):
    """Return the network `name` with 5 outputs, one+ per class. All the layers are trainable."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # TO_DO 1 (a): a new last layer with len(CLASSES) outputs, preceded by dropout.
    if name == "resnet18":
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, len(CLASSES)))
    else:
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, len(CLASSES))
        # mobilenet_v3 has its own dropout before the last layer; efficientnet too: only set its strength
        for layer in model.classifier:
            if isinstance(layer, nn.Dropout):
                layer.p = dropout

    # TO_DO 1 (b): every layer stays free (requires_grad=True by default): the 500 images are enough to
    # adapt the whole network when the old layers use a small learning rate (see train.py).
    for p in model.parameters():
        p.requires_grad = True
    return model


def head_parameters(model, name):
    parent, attr = head_of(model, name)
    layer = getattr(parent, attr) if name == "resnet18" else parent[int(attr)]
    return list(layer.parameters())


class Ensemble(nn.Module):
    """Averages the probabilities of several networks. forward() returns log(mean probabilities), so a
    softmax on top gives back the mean probabilities."""

    def __init__(self, members, size=IMAGE_SIZE, names=None):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.size = size
        self.names = list(names) if names else [None] * len(members)

    def forward(self, x):
        probs = torch.stack([m(x).float().softmax(dim=1) for m in self.members]).mean(dim=0)
        return probs.clamp_min(1e-8).log()


def views(x):
    """The 8 flip / quarter-turn versions of a batch (x: N,3,H,W). Rubbish has no 'up': all are valid."""
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        yield r
        yield r.flip(3)


@torch.no_grad()
def predict(model, images, tta=True):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()
    device = next(model.parameters()).device
    size = getattr(model, "size", IMAGE_SIZE)

    # TO_DO 2: images -> probabilities.
    tf = make_eval_transform(size)
    batch = torch.stack([tf(img.convert("RGB")) for img in images]).to(device)
    batches = list(views(batch)) if tta else [batch]
    probs = torch.stack([model(b).float().softmax(dim=1) for b in batches]).mean(dim=0)
    return probs.cpu()


def save_model(model, name, path="model.pt"):
    torch.save({"name": name, "weights": model.state_dict()}, path)


def save_ensemble(members, path="model.pt", size=IMAGE_SIZE):
    """members: list of (architecture name, network)."""
    torch.save({"size": size,
                # weights are stored in half precision: the file stays under GitHub's 100 MB limit
                "members": [{"name": n, "weights": {k: (v.cpu().half() if v.is_floating_point() else v.cpu())
                                                    for k, v in m.state_dict().items()}} for n, m in members]}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    if "members" not in saved:                      # a single network (format of the template)
        model = build_model(saved["name"], pretrained=False)
        model.load_state_dict(saved["weights"])
        return model.eval()
    nets = []
    for m in saved["members"]:
        net = build_model(m["name"], pretrained=False)
        net.load_state_dict(m["weights"])
        nets.append(net)
    return Ensemble(nets, saved.get("size", IMAGE_SIZE), [m["name"] for m in saved["members"]]).eval()
