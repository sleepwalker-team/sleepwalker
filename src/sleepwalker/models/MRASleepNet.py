"""Implementation of MRASleepNet.

Paper: MRASleepNet: A multi-resolution attention network for sleep stage classification using single-channel EEG by Yu, Rui and Zhou, Zhuhuang and Wu, Shuicai and Gao, Xiaorong and Bin, Guangyu in Journal of Neural Engineering 2022, http://iopscience.iop.org/article/10.1088/1741-2552/aca2de

NOTE: The original pytorch code + the paper were used as a basis for this implementation. Also see: https://github.com/YuRui8879/MRASleepNet/tree/master
"""
import torch
from jaxtyping import Float
from torch import nn
from torch.nn import functional as F

from sleepwalker.models.BaseModel import BaseModel, ClassifierModel, EmbeddingModel
from sleepwalker.models.preprocessors.NormalizeAlongDim import NormalizeAlongDim


class CNNBlock(nn.Module):
    """Residual convolutional block used in the MRASleepNet front-end."""
    def __init__(self,in_ch: int,out_ch: int,filter_size: int,stride: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch,out_ch,filter_size,stride,filter_size//2,bias=False)
        self.conv2 = nn.Conv1d(out_ch,out_ch * 2,1,bias = False)
        self.conv3 = nn.Conv1d(out_ch * 2,out_ch,1,bias = False)
        self.convt = nn.Conv1d(in_ch,out_ch,1,stride,bias=False)

        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.bn2 = nn.BatchNorm1d(out_ch * 2)
        self.bn3 = nn.BatchNorm1d(out_ch)
        self.bnt = nn.BatchNorm1d(out_ch)

    def forward(self,x: Float[torch.Tensor, "batch channels time"]) -> Float[torch.Tensor, "batch out_channels out_time"]:
        shortcut = self.bnt(self.convt(x))
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x += shortcut
        return self.relu(x)

class FE(nn.Module):
    """Feature extractor stack used before the multi-resolution attention block."""
    def __init__(self, in_channel: int) -> None:
        super().__init__()
        self.conv1 = CNNBlock(in_channel,64,49,2)
        self.conv2 = CNNBlock(64,128,7,2)
        self.conv3 = CNNBlock(128,128,7,2)
        self.maxpool1 = nn.MaxPool1d(2,2)
        self.maxpool2 = nn.MaxPool1d(4,4)
        self.dropout = nn.Dropout(0.3)

    def forward(self,x: Float[torch.Tensor, "batch channels time"]) -> Float[torch.Tensor, "batch out_channels out_time"]:
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = self.dropout(x)
        x = self.conv3(x)
        return self.dropout(x)

class MRA(nn.Module):
    """Multi-resolution attention block."""
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(128,128,7,1,3)
        self.conv2 = nn.Conv1d(128,128,25,1,12)
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Conv1d(128,32,1,bias=False)
        self.fc1 = nn.Conv1d(32,128,1,bias=False)
        self.fc2 = nn.Conv1d(32,128,1,bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.softmax = nn.Softmax(-1)

    def forward(self,x: Float[torch.Tensor, "batch channels time"]) -> Float[torch.Tensor, "batch channels time"]:
        ch1 = self.bn1(self.conv1(x))
        ch2 = self.bn2(self.conv2(x))
        x = ch1 + ch2
        x = self.avgpool(x)
        x = self.relu(self.fc(x))
        wch1 = self.fc1(x)
        wch2 = self.fc2(x)
        attn = self.softmax(torch.cat((wch1,wch2),-1))
        x1 = ch1 * attn[:,:,0].unsqueeze(-1)
        x2 = ch2  * attn[:,:,1].unsqueeze(-1)
        return x1 + x2

class SpatialGatingUnit(nn.Module):
    """Spatial gating unit used by the gMLP block."""
    def __init__(self, d_ffn: int, seq_len: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_ffn)
        self.spatial_proj = nn.Conv1d(seq_len, seq_len, kernel_size=1)
        nn.init.constant_(self.spatial_proj.get_parameter("bias"), 1.0)

    def forward(self, x: Float[torch.Tensor, "batch time width"]) -> Float[torch.Tensor, "batch time gated"]:
        u, v = x.chunk(2, dim=-1)
        v = self.norm(v)
        v = self.spatial_proj(v)
        return u * v

class gMLPBlock(nn.Module):
    """gMLP-style block used after the attention stage."""
    def __init__(self, d_model: int, d_ffn: int, seq_len: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.channel_proj1 = nn.Linear(d_model, d_ffn * 2)
        self.sgu = SpatialGatingUnit(d_ffn, seq_len)
        self.channel_proj2 = nn.Linear(d_ffn, d_model)

    def forward(self, x: Float[torch.Tensor, "batch time width"]) -> Float[torch.Tensor, "batch time width"]:
        residual = x
        x = self.norm(x)
        x = F.gelu(self.channel_proj1(x))
        x = self.sgu(x)
        x = self.channel_proj2(x)
        return x + residual

class MRASleepNet(BaseModel, EmbeddingModel, ClassifierModel):
    """MRASleepNet model.

    Paper: MRASleepNet: a multi-resolution attention network for sleep stage classification using single-channel EEG by Yu et al. in Journal of Neural Engineering, 2022
    Code: https://github.com/YuRui8879/MRASleepNet

    Model size: ~1.2 Mio parameters which matches the original implementation

    Expected performance (sleep-edf-20 / sleep-edf-78) in the paper:
    - Accuracy:     84.5 / 81.4
    - Macro F1:     0.789 / 0.754
    - Cohens Kappa: 0.786 / 0.743
    """
    def __init__(self, *, ts_len: int, n_channels: int | None = None, n_features: int | None = None, classes: list[str] | None = None, sequence_len: int = 1) -> None:
        """Construct the MRASleepNet architecture.

        Args:
            ts_len: Input sequence length in samples.
            n_channels: Number of input channels.
            n_features: Alias for `n_channels`.
            classes: Optional output class names.
            sequence_len: Number of center-aligned epochs to return.
        """
        super().__init__(preprocessors=[NormalizeAlongDim(1)])
        n_channels = n_channels if n_channels is not None else n_features
        if n_channels is None:
            raise ValueError("MRASleepNet requires n_channels or n_features.")
        self.n_channels = n_channels
        self.ts_len = ts_len
        self.classes = list(classes) if classes is not None else None
        self.sequence_len = int(sequence_len)
        if self.sequence_len < 1:
            raise ValueError("sequence_len must be at least 1.")

        self.fe = FE(self.n_channels)
        self.mra = MRA()
        self.gp = nn.AdaptiveAvgPool1d(1)
        self.convt = nn.Conv1d(self.n_channels,64,self.ts_len,bias=False)
        self.bnt = nn.BatchNorm1d(64)

        with torch.no_grad():
            x = torch.zeros( (1, self.n_channels, self.ts_len ) )  # (B, D, T)
            x = self.fe(x)
            x = self.mra(x)
            seq_len = x.shape[2]

        self.gmlp1 = gMLPBlock(128,256,seq_len)
        self._feature_dim = 192

        if self.classes is not None:
            self.fc = nn.Sequential(
                nn.Linear(192,128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, self.sequence_len * len(self.classes)),
            )
        else:
            self.fc = None

    def encode(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch features"]:
        """Compute MRASleepNet features from one input batch."""
        batch_size, T, D = x.shape
        x = x.swapaxes(1,2) # (B, D, T)
        xt = self.bnt(self.convt(x)).view(batch_size,-1)
        x = self.fe(x)
        x = self.mra(x)
        x = x.swapaxes(1,2)
        x = self.gmlp1(x)
        x = x.swapaxes(1,2)
        x = self.gp(x).view(batch_size,-1)
        return torch.cat((x,xt),1)

    def feature_dim(self) -> int:
        """Return the dimensionality of the produced feature vector."""
        return self._feature_dim

    def input_spec(self) -> tuple[tuple[int, ...], dict[str, int | str]]:
        """Describe the raw BTC input shape expected by ``forward``."""
        return (
            (1, self.ts_len, self.n_channels),
            {"layout": "BTC", "ts_len": self.ts_len, "n_channels": self.n_channels},
        )

    def compute(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch steps classes"]:
        """Encode preprocessed inputs and map them to class predictions."""
        x = self.encode(x)
        if self.fc is None or self.classes is None:
            raise ValueError("MRASleepNet classification requires classes to be set.")
        return self.fc(x).view(x.shape[0], self.sequence_len, len(self.classes))
