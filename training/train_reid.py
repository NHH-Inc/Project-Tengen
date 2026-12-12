"""Train the robot re-identification embedder, export it to ONNX for ingest/vision/reid.py.

Data: the folder `ingest.vision.reid.export_crops` writes -- <root>/<team>/<match>_<track>_<frame>.png.
Every attributed match adds to it, and every human correction makes it cleaner, so the embedder
improves as the system is used rather than needing a separate labelling effort.

Method (standard person/vehicle ReID recipe, nothing exotic):
  * backbone: ImageNet-pretrained ResNet-18 (torchvision), global pool, 128-d projection, L2 norm;
  * P x K batches: P teams, K crops each, so every batch has positives and negatives;
  * batch-hard triplet loss (+ a small label-smoothed ID loss) -- the hardest positive and the
    hardest negative per anchor;
  * held-out *matches* (not crops) for validation, so the score measures generalisation to new
    footage: rank-1 and mAP of query crops against a gallery from other matches.

Robots change little within an event but a lot between seasons, so train per season.

    pip install torch torchvision onnx
    python training/train_reid.py --data data/reid-crops --out data/reid-v1.onnx --epochs 30

Needs a GPU for reasonable speed (a few minutes on one; hours on CPU).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def build_index(root: Path, min_per_team: int = 4):
    by_team: dict[str, list[Path]] = defaultdict(list)
    for team_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for image in team_dir.glob("*.png"):
            by_team[team_dir.name].append(image)
    return {t: v for t, v in by_team.items() if len(v) >= min_per_team}


def split_by_match(index: dict[str, list[Path]], val_share: float = 0.15, seed: int = 0):
    matches = sorted({p.name.split("_")[0] for paths in index.values() for p in paths})
    rng = random.Random(seed)
    rng.shuffle(matches)
    val = set(matches[: max(1, int(len(matches) * val_share))])
    train = {t: [p for p in v if p.name.split("_")[0] not in val] for t, v in index.items()}
    valid = {t: [p for p in v if p.name.split("_")[0] in val] for t, v in index.items()}
    return {t: v for t, v in train.items() if len(v) >= 2}, {t: v for t, v in valid.items() if v}


def main(argv=None) -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision
    from PIL import Image
    from torchvision import transforms

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--p", type=int, default=16, help="teams per batch")
    parser.add_argument("--k", type=int, default=4, help="crops per team per batch")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--size", type=int, nargs=2, default=[128, 256], help="w h")
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    index = build_index(args.data)
    train, valid = split_by_match(index)
    teams = sorted(train)
    team_id = {t: i for i, t in enumerate(teams)}
    print(f"{len(teams)} teams, {sum(map(len, train.values()))} train crops, "
          f"{sum(map(len, valid.values()))} validation crops, device {device}")

    w, h = args.size
    augment = transforms.Compose([
        transforms.Resize((h, w)), transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.2, 0.02), transforms.RandomResizedCrop((h, w), scale=(0.7, 1.0)),
        transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3),
    ])
    plain = transforms.Compose([transforms.Resize((h, w)), transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            backbone = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
            backbone.fc = nn.Identity()
            self.backbone = backbone
            self.project = nn.Sequential(nn.Linear(512, args.dim), nn.BatchNorm1d(args.dim))
            self.classify = nn.Linear(args.dim, len(teams))

        def forward(self, x):
            return F.normalize(self.project(self.backbone(x)), dim=1)

    model = Net().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    steps_per_epoch = max(1, sum(map(len, train.values())) // (args.p * args.k))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.epochs * steps_per_epoch)

    def batch():
        chosen = random.sample(teams, min(args.p, len(teams)))
        images, labels = [], []
        for t in chosen:
            for path in random.choices(train[t], k=args.k):
                images.append(augment(Image.open(path).convert("RGB")))
                labels.append(team_id[t])
        return torch.stack(images).to(device), torch.tensor(labels, device=device)

    def batch_hard(emb, labels):
        dist = torch.cdist(emb, emb)
        same = labels[:, None] == labels[None, :]
        hardest_pos = (dist * same.float()).max(dim=1).values
        hardest_neg = (dist + same.float() * 1e4).min(dim=1).values
        return F.relu(hardest_pos - hardest_neg + args.margin).mean()

    @torch.no_grad()
    def evaluate():
        model.eval()
        feats, labels, matches = [], [], []
        for t, paths in valid.items():
            for p in paths:
                feats.append(model(plain(Image.open(p).convert("RGB"))[None].to(device))[0].cpu())
                labels.append(t)
                matches.append(p.name.split("_")[0])
        if len(feats) < 2:
            return {}
        f = torch.stack(feats)
        sims = f @ f.T
        hits, aps = 0, []
        for i in range(len(f)):
            gallery = [j for j in range(len(f)) if matches[j] != matches[i]]
            if not gallery or not any(labels[j] == labels[i] for j in gallery):
                continue
            order = sorted(gallery, key=lambda j: -float(sims[i, j]))
            hits += labels[order[0]] == labels[i]
            relevant = [k for k, j in enumerate(order) if labels[j] == labels[i]]
            aps.append(sum((n + 1) / (k + 1) for n, k in enumerate(relevant)) / len(relevant))
        model.train()
        return {"rank1": hits / max(len(aps), 1), "mAP": sum(aps) / max(len(aps), 1), "queries": len(aps)}

    best = -1.0
    for epoch in range(args.epochs):
        total = 0.0
        for _ in range(steps_per_epoch):
            images, labels = batch()
            emb = model(images)
            loss = batch_hard(emb, labels) + 0.1 * F.cross_entropy(model.classify(emb), labels, label_smoothing=0.1)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss)
        score = evaluate()
        print(f"epoch {epoch + 1}/{args.epochs}  loss {total / steps_per_epoch:.4f}  {score}")
        if score and score["mAP"] > best:
            best = score["mAP"]
            model.eval()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.onnx.export(model, torch.zeros(1, 3, h, w, device=device), str(args.out),
                              input_names=["image"], output_names=["embedding"], opset_version=17)
            Path(str(args.out) + ".json").write_text(json.dumps(
                {"input_size": [w, h], "dim": args.dim, "validation": score, "teams": len(teams)}), encoding="utf-8")
            model.train()
            print(f"  saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
