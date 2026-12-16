"""Train the model and keep it in model.pt.

    python train.py                   # FINAL recipe: trains the ensemble on all 500 images -> model.pt
    python train.py --cv --model efficientnet_b0 --folds 5      # experiment: stratified cross-validation
    python train.py --help

Training uses only data/train. Every random choice is seeded, so the results can be reproduced.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import (CLASSES, IMAGE_SIZE, MEAN, STD, MODELS, Ensemble, build_model, head_parameters, make_eval_transform,
                   predict, save_ensemble, views)

# Your settings (defaults = our final recipe, found with the experiments listed in README.md / About tab).
MODEL = "efficientnet_b0"           # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3                # new head
BACKBONE_LR_MULT = 0.5              # old layers learn 2x slower than the new head (0.2: 76.0%, 0.5: 78.6%, 1.0: 76.8% in CV)
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
WORKERS = 4


# ------------------------------------------------------------------ data augmentation (TO_DO 5)
class RandomQuarterTurn:
    """Rotate by 0, 90, 180 or 270 degrees: a piece of rubbish has no 'up'."""
    def __call__(self, img):
        return img.rotate(90 * random.randint(0, 3), expand=True)


def make_train_transform(size=IMAGE_SIZE, strength=1.0):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(max(0.1, 1 - 0.65 * strength), 1.0), ratio=(0.75, 1.333)),
        T.RandomHorizontalFlip(),
        RandomQuarterTurn(),
        T.RandomRotation(20, interpolation=T.InterpolationMode.BILINEAR),
        T.ColorJitter(brightness=0.35 * strength, contrast=0.35 * strength, saturation=0.35 * strength, hue=0.06 * strength),
        T.RandomGrayscale(0.08),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.15),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD),
        T.RandomErasing(p=0.25 * strength, scale=(0.02, 0.2), value="random"),
    ])


train_transform = make_train_transform()


class Photos(Dataset):
    """All the images, decoded once and kept in memory (500 small images)."""
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def load_train_images(folder="data/train"):
    ds = ImageFolder(folder)
    assert ds.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    return [Image.open(p).convert("RGB") for p, _ in ds.samples], [y for _, y in ds.samples]


def folds(labels, k, seed):
    """Stratified k folds: list of (train indices, validation indices)."""
    rng, per_fold = random.Random(seed), [[] for _ in range(k)]
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            per_fold[j % k].append(i)
    return [([i for f in range(k) if f != v for i in per_fold[f]], per_fold[v]) for v in range(k)]


def make_loaders(images, labels, train_ids, val_ids, size, strength, batch_size=BATCH_SIZE):
    tr = Photos([images[i] for i in train_ids], [labels[i] for i in train_ids], make_train_transform(size, strength))
    train_loader = DataLoader(tr, batch_size, shuffle=True, drop_last=True, num_workers=WORKERS, persistent_workers=WORKERS > 0)
    val_loader = None
    if val_ids:
        va = Photos([images[i] for i in val_ids], [labels[i] for i in val_ids], make_eval_transform(size))
        val_loader = DataLoader(va, batch_size)
    return train_loader, val_loader


# ------------------------------------------------------------------ training
def mix_batch(images, labels, p, alpha=1.0):
    """CutMix or MixUp (50/50) with probability p. Returns images, labels_a, labels_b, lambda."""
    if random.random() > p:
        return images, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(images.size(0), device=images.device)
    if random.random() < 0.5:                                           # MixUp
        images = lam * images + (1 - lam) * images[perm]
    else:                                                               # CutMix
        H, W = images.shape[2:]
        cut = math.sqrt(1 - lam)
        h, w = int(H * cut), int(W * cut)
        cy, cx = random.randint(0, H - 1), random.randint(0, W - 1)
        y0, y1, x0, x1 = max(cy - h // 2, 0), min(cy + h // 2, H), max(cx - w // 2, 0), min(cx + w // 2, W)
        images = images.clone()
        images[:, :, y0:y1, x0:x1] = images[perm][:, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    return images, labels, labels[perm], lam


def train_one_epoch(model, loader, optimizer, loss_fn, scheduler=None, scaler=None, mix=0.0):
    """One pass over the training images. Return the average loss."""
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step: reset the gradients, outputs and loss, backpropagate, update the weights.
        images, la, lb, lam = mix_batch(images, labels, mix) if mix > 0 else (images, labels, labels, 1.0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
            outputs = model(images)
            loss = lam * loss_fn(outputs, la) + (1 - lam) * loss_fn(outputs, lb)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: add to `correct` the number of images whose highest output is the right class.
        correct += (model(images).argmax(dim=1) == labels).sum().item()

    return correct / len(loader.dataset)


@torch.no_grad()
def probabilities(model, loader, tta=True):
    """Probabilities (n, 5) and labels of a loader, with the 8 test-time views if tta."""
    model.eval()
    P, Y = [], []
    for images, labels in loader:
        images = images.to(DEVICE)
        bs = list(views(images)) if tta else [images]
        P.append(torch.stack([model(b).float().softmax(1) for b in bs]).mean(0).cpu())
        Y.append(labels)
    return torch.cat(P), torch.cat(Y)


def make_optimizer(model, name, lr, mult, wd):
    head_ids = {id(p) for p in head_parameters(model, name)}
    head = [p for p in model.parameters() if id(p) in head_ids]
    body = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW([{"params": body, "lr": lr * mult}, {"params": head, "lr": lr}], weight_decay=wd)


def fit(name, images, labels, train_ids, val_ids, a, seed, log=True):
    """Train one network. Return (model, validation probabilities or None, validation labels or None)."""
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    train_loader, val_loader = make_loaders(images, labels, train_ids, val_ids, a.size, a.strength, a.batch)
    model = build_model(name, dropout=a.dropout).to(DEVICE)
    mult = a.mult_r18 if name == "resnet18" else a.mult             # each architecture has its own best value
    opt = make_optimizer(model, name, a.lr, mult, a.wd)
    total = a.epochs * len(train_loader)
    warm = len(train_loader)                                            # 1 epoch of warm-up, then cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=a.ls)
    scaler = torch.amp.GradScaler() if DEVICE == "cuda" else None
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, opt, loss_fn, sched, scaler, a.mix)
        if log and val_loader is not None and (epoch % 5 == 0 or epoch == a.epochs):
            print(f"    epoch {epoch}/{a.epochs}  loss {loss:.3f}  val acc {evaluate(model, val_loader):.1%}  ({time.time() - t0:.0f} s)", flush=True)
    if val_loader is None:
        return model, None, None
    P, Y = probabilities(model, val_loader, tta=a.tta)
    return model, P, Y


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL, choices=MODELS)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LEARNING_RATE)
    p.add_argument("--mult", type=float, default=BACKBONE_LR_MULT)
    p.add_argument("--mult-r18", type=float, default=0.2, help="backbone lr multiplier for resnet18 (0.2: 75.4%, 0.5: 73.4% in CV)")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--size", type=int, default=IMAGE_SIZE)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--ls", type=float, default=0.1, help="label smoothing")
    p.add_argument("--mix", type=float, default=0.5, help="probability of CutMix/MixUp per batch")
    p.add_argument("--strength", type=float, default=1.0, help="augmentation strength")
    p.add_argument("--no-tta", dest="tta", action="store_false")
    p.add_argument("--cv", action="store_true", help="cross-validation instead of final training")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--only-folds", type=int, default=None, help="run only the first n folds (quicker)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None, help="name of this experiment (saves its out-of-fold probabilities)")
    p.add_argument("--final", default="efficientnet_b0,resnet18,efficientnet_b0,resnet18",
                   help="comma-separated architectures of the final ensemble (one network per item)")
    p.add_argument("--out", default="model.pt")
    return p


def run_cv(a):
    images, labels = load_train_images()
    splits = folds(labels, a.folds, 1234)[: a.only_folds or a.folds]
    accs, oof_p, oof_i = [], [], []
    t0 = time.time()
    for f, (tr, va) in enumerate(splits):
        print(f"[{a.tag or a.model}] fold {f + 1}/{len(splits)}", flush=True)
        _, P, Y = fit(a.model, images, labels, tr, va, a, a.seed + f)
        acc = (P.argmax(1) == Y).float().mean().item()
        accs.append(acc); oof_p.append(P); oof_i += va
        print(f"  fold {f + 1}: accuracy (with TTA={a.tta}) {acc:.1%}", flush=True)
    print(f"[{a.tag or a.model}] CV accuracy {np.mean(accs):.2%} +- {np.std(accs):.2%}  ({time.time() - t0:.0f} s)  folds {[round(x, 3) for x in accs]}")
    if a.tag:
        Path("runs").mkdir(exist_ok=True)
        torch.save({"p": torch.cat(oof_p), "idx": oof_i, "acc": accs, "args": vars(a)}, f"runs/{a.tag}.pt")
        with open("runs/results.jsonl", "a") as fh:
            fh.write(json.dumps({"tag": a.tag, "cv": float(np.mean(accs)), "std": float(np.std(accs)), "folds": accs, "args": vars(a)}) + "\n")


def run_final(a):
    """Train every member of the ensemble on ALL the training images and save them together."""
    images, labels = load_train_images()
    ids = list(range(len(images)))
    members = []
    for k, name in enumerate(a.final.split(",")):
        print(f"member {k + 1}: {name}", flush=True)
        model, _, _ = fit(name, images, labels, ids, [], a, seed=100 + k)
        members.append((name, model.cpu()))
    save_ensemble(members, a.out, a.size)
    print(f"Saved {len(members)} networks in {a.out}. Now try it: streamlit run app.py")


if __name__ == "__main__":
    args = args_parser().parse_args()
    print(f"device {DEVICE} | {vars(args)}", flush=True)
    run_cv(args) if args.cv else run_final(args)
