"""Full model: audio branch + Swift branch -> fusion -> output heads.

    LogSTFT (B, T, 144) --> AudioBranch    --> (B, T, 256) --\\
                                                               FusionBlock --> (B, T, 256) --> heads
    Swift   (B, T, 10)  --> SwiftProjection --> (B, T, 64)  --/

Every head reads the same fused vector for each frame:
    pitch    (B, T, N_PITCH)   class scores (MIDI 36..96)
    dur      (B, T, N_DUR)     note length in beats, as classes (see vocab.py)
    alter    (B, T, N_ALTER)   flat / natural / sharp
    onset    (B, T)            logit: a note starts on this frame
    offset   (B, T)            logit: a note ends on this frame
    rest     (B, T)            logit: this frame is a rest / silence
    measure  (B, T)            logit: a measure starts on this frame
The outputs are raw scores (logits). Probabilities come from softmax / sigmoid,
which the loss functions in train.py apply.

Needs audio_branch.py, swift_branch.py and fusion.py in the same folder.
"""
import torch
import torch.nn as nn

from audio_branch import AudioBranch
from fusion import FusionBlock
from swift_branch import SwiftProjection
from vocab import N_ALTER, N_DUR, N_PITCH


class TranscriptionModel(nn.Module):
    def __init__(self, audio_dim=256, swift_dim=64, hidden=256, dropout=0.2,
                 fusion_dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        self.audio = AudioBranch(out_dim=audio_dim, dropout=dropout)
        self.swift = SwiftProjection(out_dim=swift_dim, dropout=dropout)
        # Wider dilations than the first version: note lengths are measured in
        # beats, so each frame needs a few seconds of context to infer tempo.
        self.fusion = FusionBlock(audio_dim, swift_dim, hidden,
                                  dilations=fusion_dilations, dropout=dropout)
        self.pitch = nn.Linear(hidden, N_PITCH)
        self.dur = nn.Linear(hidden, N_DUR)
        self.alter = nn.Linear(hidden, N_ALTER)
        self.onset = nn.Linear(hidden, 1)
        self.offset = nn.Linear(hidden, 1)
        self.rest = nn.Linear(hidden, 1)
        self.measure = nn.Linear(hidden, 1)

    def forward(self, logstft, swift):
        h = self.fusion(self.audio(logstft), self.swift(swift))   # (B, T, hidden)
        return {
            "pitch": self.pitch(h),
            "dur": self.dur(h),
            "alter": self.alter(h),
            "onset": self.onset(h).squeeze(-1),
            "offset": self.offset(h).squeeze(-1),
            "rest": self.rest(h).squeeze(-1),
            "measure": self.measure(h).squeeze(-1),
        }


if __name__ == "__main__":
    model = TranscriptionModel()
    out = model(torch.randn(2, 400, 144), torch.randn(2, 400, 10))
    for k, v in out.items():
        print(f"{k:8s}", tuple(v.shape))
    print(sum(p.numel() for p in model.parameters()), "parameters")