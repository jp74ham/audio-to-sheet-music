"""Audio CNN branch: LogSTFT -> audio feature sequence.

    (B, T, 144)  LogSTFT from wav_to_logstft
      -> FrequencyEncoder: 2x (Conv2d + ReLU + freq-only pool) + freq pooling
      -> (B, T, ch2 * 18)  one flat vector per frame
      -> TemporalCNN: 1D convs over time
      -> (B, T, out_dim)   the "audio feature sequence"

Time resolution is never reduced, so T stays aligned with the Swift branch.
"""
import torch
import torch.nn as nn


class FrequencyEncoder(nn.Module):
    """(B, T, 144) -> (B, T, ch2 * n_freq_out). Pools frequency only."""

    def __init__(self, n_freq=144, ch1=16, ch2=32, freq_pool=2):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, ch1, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),      # 144 -> 72
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(ch1, ch2, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),      # 72 -> 36
        )
        self.freq_pool = nn.MaxPool2d(kernel_size=(1, freq_pool))   # 36 -> 18
        self.n_freq_out = n_freq // 2 // 2 // freq_pool
        self.out_dim = ch2 * self.n_freq_out

    def forward(self, x):
        x = x.unsqueeze(1)                         # (B, 1, T, 144)
        x = self.block1(x)                         # (B, ch1, T, 72)
        x = self.block2(x)                         # (B, ch2, T, 36)
        x = self.freq_pool(x)                      # (B, ch2, T, 18)
        B, C, T, F = x.shape
        return x.permute(0, 2, 1, 3).reshape(B, T, C * F)


class TemporalCNN(nn.Module):
    """(B, T, in_dim) -> (B, T, out_dim). 1D convs along time.

    The first conv doubles as the projection from in_dim to out_dim, so no
    separate Linear layer is needed. The remaining layers use dilation to see
    further in time without extra parameters. Receptive field with the
    defaults (kernel 5, dilations 1, 2, 4): 5 + 8 + 16 = 29 frames ~ 0.67 s.
    Padding keeps T unchanged. Not causal: each frame sees past and future.
    """

    def __init__(self, in_dim, out_dim=256, kernel_size=5,
                 dilations=(1, 2, 4), dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Conv1d(in_dim, out_dim, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList()
        for d in dilations:
            self.layers.append(nn.Sequential(
                nn.Conv1d(out_dim, out_dim, kernel_size, dilation=d,
                          padding=d * (kernel_size // 2)),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ))

    def forward(self, x):
        x = x.transpose(1, 2)                      # (B, in_dim, T) for Conv1d
        x = self.inp(x)
        for layer in self.layers:
            x = x + layer(x)                       # residual connection
        return x.transpose(1, 2)                   # (B, T, out_dim)


class AudioBranch(nn.Module):
    """LogSTFT (B, T, 144) -> audio feature sequence (B, T, out_dim)."""

    def __init__(self, n_freq=144, ch1=16, ch2=32, freq_pool=2, out_dim=256,
                 dropout=0.2):
        super().__init__()
        self.freq_enc = FrequencyEncoder(n_freq, ch1, ch2, freq_pool)
        self.temporal = TemporalCNN(self.freq_enc.out_dim, out_dim,
                                    dropout=dropout)
        self.out_dim = out_dim

    def forward(self, x):
        return self.temporal(self.freq_enc(x))


if __name__ == "__main__":
    model = AudioBranch()
    out = model(torch.randn(4, 400, 144))
    print(out.shape)                               # torch.Size([4, 400, 256])
    print(sum(p.numel() for p in model.parameters()), "parameters")