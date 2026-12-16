"""Ensemble analysis of out-of-fold probabilities saved in runs/ : python ens.py tag1 tag2 ..."""
import sys, itertools, torch
from train import load_train_images
_, labels = load_train_images(); y = torch.tensor(labels)
R = {}
for t in sys.argv[1:]:
    d = torch.load(f"runs/{t}.pt"); o = torch.argsort(torch.tensor(d["idx"])); R[t] = d["p"][o]
for t, p in R.items(): print(f"{t:35s} {(p.argmax(1)==y).float().mean():.3f}")
for k in range(2, len(R) + 1):
    for c in itertools.combinations(R, k):
        p = sum(R[t] for t in c) / k
        print(f"ENS {'+'.join(c):80s} {(p.argmax(1)==y).float().mean():.3f}")
