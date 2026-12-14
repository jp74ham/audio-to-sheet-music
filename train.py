"""Train the transcription model on the frame targets made by build_targets.py.

    python train.py --smoke                 # 2 quick epochs on a few clips: catches errors
    python train.py                         # full training
    python train.py --epochs 40 --batch-size 48 --crop 400
    python train.py --resume checkpoints/last.pt

Expected layout (the same --root you gave build_targets.py):
    Dataset/targets/index.csv  and the .npz files next to it
    Dataset/<dataset>/.../<X>_logstft/*.npy
    Dataset/<dataset>/.../<X>_swift_arrays/*.npy      (or Dataset/swift_arrays/...)

LOSSES (all averaged only over frames that have a label, see dataset.py)
    pitch, note value, accidental : cross-entropy on frames where a note sounds
    onset, offset                 : binary cross-entropy, rare positives up-weighted,
                                    targets softened to 0.5 on the neighbouring frames
    rest                          : binary cross-entropy on labelled frames
    measure start                 : binary cross-entropy, skipped for unmetered clips
The metadata CSVs only placed the labels in time (build_targets.py); nothing
here reads them.

SPEED
    the data lives on the GPU, bf16 autocast, cudnn.benchmark, fused AdamW,
    one-cycle learning rate, no DataLoader workers. A progress line is
    printed every --log-every batches and a summary at the end of every epoch.
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dataset import SplitData
from model import TranscriptionModel

WEIGHTS = {"pitch": 1.0, "onset": 1.0, "offset": 1.0, "dur": 0.5,
           "rest": 0.5, "alter": 0.2, "measure": 0.3}
POS_WEIGHT = {"onset": 4.0, "offset": 4.0, "measure": 15.0}
DUR_COUNTS = [
    3541, 18816, 755, 44215, 25054, 24166,
    9016, 5724, 3845, 4467, 2286, 1664,
    1132, 1191, 748, 681, 526, 461
]


def get_duration_weights(device):
    counts = torch.tensor(DUR_COUNTS, dtype=torch.float32, device=device)
    weights = 1.0 / torch.sqrt(counts)
    return weights / weights.mean() 

def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m{sec % 60:02d}s" if sec >= 3600 else \
           f"{sec // 60}m{sec % 60:02d}s"


def soften(t):
    """Hard 0/1 event labels -> 1 on the event frame, 0.5 on its two neighbours."""
    pooled = F.max_pool1d(t.unsqueeze(1), 3, 1, 1).squeeze(1)
    return torch.where(t > 0, torch.ones_like(t), 0.5 * pooled)


def masked_ce(logits, target, mask, class_weights=None):
    C = logits.shape[-1]

    loss = F.cross_entropy(
        logits.reshape(-1, C).float(),
        target.reshape(-1).clamp(min=0),
        weight=class_weights,
        reduction="none"
    )

    m = mask.reshape(-1).float()
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def masked_bce(logit, target, mask, pos_weight=None):
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=logit.device)
    loss = F.binary_cross_entropy_with_logits(logit.float(), target, pos_weight=pw,
                                              reduction="none")
    m = mask.float()
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def compute_loss(out, b):
    dur_weights = get_duration_weights(out["dur"].device)
    state = b["state"]
    lab = state >= 0                                   # frames with a label
    note = state == 1
    parts = {
        "pitch": masked_ce(out["pitch"], b["pitch"], note & (b["pitch"] >= 0)),
        "dur": masked_ce(
            out["dur"],
            b["dur"],
            note & (b["dur"] >= 0),
            class_weights=dur_weights
        ),
        "alter": masked_ce(out["alter"], b["alter"], note & (b["alter"] >= 0)),
        "onset": masked_bce(out["onset"], soften(b["onset"]), lab, POS_WEIGHT["onset"]),
        "offset": masked_bce(out["offset"], soften(b["offset"]), lab, POS_WEIGHT["offset"]),
        "rest": masked_bce(out["rest"], (state == 0).float(), lab),
        "measure": masked_bce(out["measure"], soften(b["measure"]),
                              b["valid"] & b["metered"][:, None], POS_WEIGHT["measure"]),
    }
    total = sum(WEIGHTS[k] * v for k, v in parts.items())
    return total, parts


@torch.no_grad()
def update_metrics(m, out, b):
    state = b["state"]
    lab, note = state >= 0, state == 1

    for key in ("pitch", "dur", "alter"):             # accuracy on note frames
        mask = note & (b[key] >= 0)
        m["n_" + key] = m.get("n_" + key, 0) + mask.sum()
        m["c_" + key] = m.get("c_" + key, 0) + ((out[key].argmax(-1) == b[key]) & mask).sum()
    rest_pred = out["rest"] > 0
    m["n_rest"] = m.get("n_rest", 0) + lab.sum()
    m["c_rest"] = m.get("c_rest", 0) + ((rest_pred == (state == 0)) & lab).sum()
    for key in ("onset", "offset"):                    # event F1 with +-1 frame tolerance
        t, p = b[key] > 0, out[key] > 0
        t_d = F.max_pool1d(t.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0
        p_d = F.max_pool1d(p.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0
        m[key + "_tp_p"] = m.get(key + "_tp_p", 0) + (p & t_d & lab).sum()
        m[key + "_np"] = m.get(key + "_np", 0) + (p & lab).sum()
        m[key + "_tp_r"] = m.get(key + "_tp_r", 0) + (t & p_d & lab).sum()
        m[key + "_nt"] = m.get(key + "_nt", 0) + (t & lab).sum()


def finish_metrics(m):
    g = lambda k: float(m.get(k, 0))
    r = {}
    for key in ("pitch", "dur", "alter", "rest"):
        r[key + "_acc"] = g("c_" + key) / max(g("n_" + key), 1)
    for key in ("onset", "offset"):
        p = g(key + "_tp_p") / max(g(key + "_np"), 1)
        c = g(key + "_tp_r") / max(g(key + "_nt"), 1)
        r[key + "_f1"] = 2 * p * c / max(p + c, 1e-9)
    return r


@torch.no_grad()
def evaluate(model, data, args, device):
    model.eval()
    m, loss_sum, n = {}, 0.0, 0
    order = torch.arange(data.n_clips)
    for i in range(0, data.n_clips, args.eval_batch):
        b = data.get_batch(order[i:i + args.eval_batch], args.crop, random_crop=False)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
            out = model(b["x"], b["sw"])
        loss, _ = compute_loss(out, b)
        loss_sum += float(loss) * len(b["x"])
        n += len(b["x"])
        update_metrics(m, out, b)
    return loss_sum / max(n, 1), finish_metrics(m)


def read_index(path, splits):
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    return {s: [r for r in rows if r["split"] == s] for s in splits}


def main():
    ap = argparse.ArgumentParser(description="Train the transcription model.")
    ap.add_argument("--root", type=Path, default=Path("Dataset"))
    ap.add_argument("--targets", type=Path, help="default: <root>/targets")
    ap.add_argument("--swift-root", type=Path, action="append", default=[],
                    help="extra folder to look for Swift arrays in (can repeat)")
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--crop", type=int, default=400, help="frames per training window (~9 s)")
    ap.add_argument("--lr", type=float, default=2e-3, help="peak learning rate")
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=6, help="stop after this many epochs without improvement")
    ap.add_argument("--log-every", type=int, default=50, help="print a line every N batches")
    ap.add_argument("--gpu-data-gb", type=float, default=6.0,
                    help="keep the data on the GPU if it needs less than this")
    ap.add_argument("--no-amp", dest="amp", action="store_false", help="disable bf16 mixed precision")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--smoke", action="store_true", help="tiny quick run to check everything works")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: PyTorch cannot see a GPU, training on the CPU will be very slow.")
        args.amp = False
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}, bf16 mixed precision: {args.amp}")

    targets = args.targets or args.root / "targets"
    rows = read_index(targets / "index.csv", ("train", "validation"))
    if args.smoke:
        rows = {k: v[:: max(1, len(v) // 96)][:96] for k, v in rows.items()}
        args.epochs, args.log_every = 2, 1
    print(f"Recordings with targets: train {len(rows['train'])}, validation {len(rows['validation'])}")
    roots = [args.root, args.root / "swift_arrays", *args.swift_root]
    print("Loading data...", flush=True)
    train = SplitData(rows["train"], args.root, targets, roots, device, "train", args.gpu_data_gb)
    val = SplitData(rows["validation"], args.root, targets, roots, device, "val", args.gpu_data_gb)

    model = TranscriptionModel().to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            fused=device.type == "cuda")
    steps_per_epoch = math.ceil(train.n_clips / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.15)
    start_epoch, best, bad_epochs = 1, float("inf"), 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"Resumed from {args.resume} (epoch {ck['epoch']}, best val loss {best:.4f})")
    args.out.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        perm = torch.randperm(train.n_clips)
        t_ep = t_log = time.time()
        run, run_parts, run_n = 0.0, {}, 0
        for step in range(steps_per_epoch):
            clips = perm[step * args.batch_size:(step + 1) * args.batch_size]
            b = train.get_batch(clips, args.crop, random_crop=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
                out = model(b["x"], b["sw"])
            loss, parts = compute_loss(out, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run = run + loss.detach()
            for k, v in parts.items():
                run_parts[k] = run_parts.get(k, 0) + v.detach()
            run_n += 1
            if (step + 1) % args.log_every == 0 or step + 1 == steps_per_epoch:
                now = time.time()                       # .item() below waits for the GPU
                avg = float(run) / run_n
                per_batch = (now - t_log) / run_n
                eta = per_batch * (steps_per_epoch - step - 1)
                comp = " ".join(f"{k} {float(v) / run_n:.2f}" for k, v in run_parts.items())
                print(f"  epoch {epoch} batch {step + 1}/{steps_per_epoch} | loss {avg:.3f} "
                      f"({comp}) | {per_batch:.3f} s/batch | epoch {fmt(now - t_ep)}, "
                      f"eta {fmt(eta)}", flush=True)
                run, run_parts, run_n, t_log = 0.0, {}, 0, time.time()
        train_time = time.time() - t_ep
        val_loss, met = evaluate(model, val, args, device)
        improved = val_loss < best
        best = min(best, val_loss)
        bad_epochs = 0 if improved else bad_epochs + 1
        print(f"Epoch {epoch}/{args.epochs} done in {fmt(time.time() - t_ep)} "
              f"(train {fmt(train_time)}) | val loss {val_loss:.3f}{' *best*' if improved else ''} | "
              f"pitch acc {met['pitch_acc']:.3f} | note-value acc {met['dur_acc']:.3f} | "
              f"accidental acc {met['alter_acc']:.3f} | rest acc {met['rest_acc']:.3f} | "
              f"onset F1 {met['onset_f1']:.3f} | offset F1 {met['offset_f1']:.3f} | "
              f"total {fmt(time.time() - t_start)}", flush=True)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "epoch": epoch, "best": best, "val_loss": val_loss}
        torch.save(ck, args.out / "last.pt")
        if improved:
            torch.save(ck, args.out / "best.pt")
        if bad_epochs >= args.patience:
            print(f"No improvement for {args.patience} epochs, stopping early.")
            break
    print(f"Finished in {fmt(time.time() - t_start)}. Best validation loss {best:.3f} "
          f"(saved in {args.out / 'best.pt'}).")


if __name__ == "__main__":
    sys.exit(main())