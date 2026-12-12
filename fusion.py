"""Fusion block: concatenate feature sequences -> temporal 1D CNN + dense layers.

    audio_seq (B, T, 256) --\
                             concat -> (B, T, 320) -> Conv1d layers -> dense
    swift_seq (B, T, 64)  --/                                  |
                                                      (B, T, hidden)

The output is one shared vector per frame. All six output heads (pitch, onset,
offset, note value, rest, accidentals) will read from it.
"""
import torch
import torch.nn as nn


class FusionBlock(nn.Module):
    def __init__(self, audio_dim=256, swift_dim=64, hidden=256,
                 kernel_size=5, dilations=(1, 2), dense_layers=2,
                 dropout=0.2):
        super().__init__()
        in_dim = audio_dim + swift_dim
        p = kernel_size // 2

        # First conv maps the concatenated vector (320) down to `hidden`.
        self.inp = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size, padding=p),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        # Further temporal convs with dilation, each with a residual.
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel_size, dilation=d,
                          padding=d * p),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            ) for d in dilations
        ])
        # Dense layers act on each frame independently (applied on (B, T, C)).
        dense = []
        for _ in range(dense_layers):
            dense += [nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout)]
        self.dense = nn.Sequential(*dense)
        self.out_dim = hidden

    def forward(self, audio_seq, swift_seq):
        assert audio_seq.shape[:2] == swift_seq.shape[:2], (
            f"frame mismatch: audio {tuple(audio_seq.shape)} vs "
            f"swift {tuple(swift_seq.shape)}")

        x = torch.cat([audio_seq, swift_seq], dim=-1)   # (B, T, 320)
        x = x.transpose(1, 2)                           # (B, 320, T)
        x = self.inp(x)
        for conv in self.convs:
            x = x + conv(x)
        x = x.transpose(1, 2)                           # (B, T, hidden)
        return self.dense(x)


if __name__ == "__main__":
    fusion = FusionBlock()
    out = fusion(torch.randn(4, 400, 256), torch.randn(4, 400, 64))
    print(out.shape)                                    # torch.Size([4, 400, 256])