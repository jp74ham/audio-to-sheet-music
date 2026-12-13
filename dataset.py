"""Loads LogSTFT + Swift arrays + targets for one split and serves batches.

Everything is read from disk ONCE and kept in memory (on the GPU if it fits),
so training never waits on files or on DataLoader worker processes (which are
slow to start on Windows). Your whole dataset is only a few GB: LogSTFT is
stored as float16 (about 288 bytes per frame).

Batches are cut on the device: each clip gets a random window of `crop`
frames (clips shorter than that are padded, and the padding is ignored by the
loss because its state is set to -1 = unknown).

Where files are looked for, for a recording  singing/Chinese/ZH_wavs/x.wav :
    LogSTFT : <root>/singing/Chinese/ZH_wavs_logstft/x.npy
    Swift   : <root>/singing/Chinese/ZH_swift_arrays/x.npy
              (also tried under <root>/swift_arrays/... and any --swift-root)
              violin/wind use 'wav' -> 'swift_arrays'
    Targets : <targets>/singing/Chinese/ZH_wavs/x.npz   (from build_targets.py)
"""
import time
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from vocab import alter_classes, dur_classes, pitch_classes

DT = 512 / 22050          # seconds per frame


def swift_folder(wav_folder_name):
    n = wav_folder_name
    return n[:-5] + "_swift_arrays" if n.lower().endswith("_wavs") else "swift_arrays"


def find_arrays(root, wav, swift_roots):
    """-> (logstft path, swift path or None, first swift path tried)."""
    wav = PurePosixPath(wav)
    folder, parent = wav.parent, wav.parent.parent
    lg = Path(root).joinpath(*parent.parts, folder.name + "_logstft", wav.stem + ".npy")
    cands = [Path(r).joinpath(*parent.parts, swift_folder(folder.name), wav.stem + ".npy")
             for r in swift_roots]
    for c in cands:
        if c.exists():
            return lg, c, cands[0]
    return lg, None, cands[0]


class SplitData:
    def __init__(self, rows, root, targets_root, swift_roots, device, name="data",
                 gpu_budget_gb=6.0):
        t0 = time.time()
        self.name, self.device = name, device
        keep, skipped = [], Counter()
        first_missing = {}
        for r in rows:
            lg, sw, tried = find_arrays(root, r["wav"], swift_roots)
            tg = Path(targets_root).joinpath(*PurePosixPath(r["target"]).parts)
            if not lg.exists():
                skipped["no_logstft"] += 1
                first_missing.setdefault("no_logstft", lg)
            elif sw is None:
                skipped["no_swift"] += 1
                first_missing.setdefault("no_swift", tried)
            elif not tg.exists():
                skipped["no_target"] += 1
                first_missing.setdefault("no_target", tg)
            else:
                keep.append((r, lg, sw, tg))
        for k, n in skipped.items():
            print(f"  [{name}] WARNING: {n} recordings skipped ({k}); e.g. {first_missing[k]}")
        if not keep:
            raise RuntimeError(f"[{name}] no usable recordings; see warnings above")

        total = sum(int(r["frames"]) for r, *_ in keep)
        X = np.empty((total, 144), np.float16)
        S = np.empty((total, 10), np.float16)
        tgt = {"state": np.empty(total, np.int8), "pitch": np.empty(total, np.int16),
               "alter": np.empty(total, np.int8), "dur": np.empty(total, np.int8),
               "onset": np.empty(total, np.uint8), "offset": np.empty(total, np.uint8),
               "measure": np.empty(total, np.uint8)}
        off, ln, metered, dsname = [], [], [], []
        used, bad = 0, 0
        for i, (r, lg, sw, tg) in enumerate(keep, 1):
            T = int(r["frames"])
            a, b = np.load(lg, allow_pickle=False), np.load(sw, allow_pickle=False)
            with np.load(tg, allow_pickle=False) as z:
                z = {k: z[k] for k in ("state", "pitch", "alter", "dur", "onset",
                                       "offset", "measure")}
            if not (a.shape == (T, 144) and b.shape == (T, 10)
                    and all(len(v) == T for v in z.values())):
                bad += 1
                continue
            sl = slice(used, used + T)
            X[sl], S[sl] = a, b
            tgt["state"][sl] = z["state"]
            tgt["pitch"][sl] = pitch_classes(z["pitch"])
            tgt["alter"][sl] = alter_classes(z["alter"])
            tgt["dur"][sl] = dur_classes(z["dur"])
            for k in ("onset", "offset", "measure"):
                tgt[k][sl] = z[k]
            off.append(used)
            ln.append(T)
            metered.append(r["time_signature"] not in ("unmetered", ""))
            dsname.append(r["dataset"])
            used += T
            if i % 2000 == 0:
                print(f"  [{name}] loaded {i}/{len(keep)} recordings ({time.time() - t0:.0f}s)",
                      flush=True)
        if bad:
            print(f"  [{name}] WARNING: {bad} recordings skipped (array lengths disagree)")
        X, S = X[:used], S[:used]
        tgt = {k: v[:used] for k, v in tgt.items()}

        nbytes = X.nbytes + S.nbytes + sum(v.nbytes for v in tgt.values())
        on_gpu = device.type == "cuda" and nbytes <= gpu_budget_gb * 1e9
        self.store = torch.device("cuda") if on_gpu else torch.device("cpu")
        tt = lambda a: torch.from_numpy(a).to(self.store)
        self.X, self.S = tt(X), tt(S)
        self.state, self.pitch, self.alter = tt(tgt["state"]), tt(tgt["pitch"]), tt(tgt["alter"])
        self.dur, self.onset = tt(tgt["dur"]), tt(tgt["onset"])
        self.offset, self.measure = tt(tgt["offset"]), tt(tgt["measure"])
        self.off = torch.tensor(off, dtype=torch.long, device=self.store)
        self.len = torch.tensor(ln, dtype=torch.long, device=self.store)
        self.metered = torch.tensor(metered, dtype=torch.bool, device=self.store)
        self.n_clips = len(off)

        note = tgt["state"] == 1
        cover = lambda k: float((tgt[k][note] >= 0).mean()) if note.any() else 0.0
        by_ds = ", ".join(f"{k} {v}" for k, v in sorted(Counter(dsname).items()))
        print(f"  [{name}] {self.n_clips} clips ({by_ds}), {used:,} frames = "
              f"{used * DT / 3600:.1f} h, {nbytes / 1e9:.2f} GB on {self.store.type}, "
              f"loaded in {time.time() - t0:.0f}s")
        print(f"  [{name}] labelled frames: {float((tgt['state'] >= 0).mean()):.0%}; "
              f"of note frames, usable pitch {cover('pitch'):.1%}, "
              f"note value {cover('dur'):.1%}, accidental {cover('alter'):.1%}; "
              f"unmetered clips: {int((~self.metered).sum())}")

    def get_batch(self, clips, L, random_crop):
        """clips: LongTensor of clip numbers. Returns a dict of tensors on self.device."""
        sd = self.store
        clips = clips.to(sd)
        off, ln = self.off[clips], self.len[clips]
        B = clips.numel()
        if random_crop:
            maxs = (ln - L).clamp(min=0)
            s = torch.minimum((torch.rand(B, device=sd) * (maxs + 1).float()).long(), maxs)
        else:
            s = torch.zeros_like(ln)
        pos = s[:, None] + torch.arange(L, device=sd)[None, :]        # position inside clip
        valid = pos < ln[:, None]
        idx = torch.where(valid, off[:, None] + pos, off[:, None])    # padding reads frame 0
        v = valid.unsqueeze(-1)
        state = self.state[idx].long()
        b = {
            "x": self.X[idx].float() * v,
            "sw": self.S[idx].float() * v,
            "state": torch.where(valid, state, torch.full_like(state, -1)),
            "pitch": self.pitch[idx].long(),
            "alter": self.alter[idx].long(),
            "dur": self.dur[idx].long(),
            "onset": self.onset[idx].float() * valid,
            "offset": self.offset[idx].float() * valid,
            "measure": self.measure[idx].float() * valid,
            "valid": valid,
            "metered": self.metered[clips],
        }
        if sd != self.device:
            b = {k: t.to(self.device, non_blocking=True) for k, t in b.items()}
        return b