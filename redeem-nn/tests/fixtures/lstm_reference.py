"""Writes lstm_small.safetensors: random 2-layer bidirectional and unidirectional
torch.nn.LSTM(5, 4, batch_first=True) weights with an input and the output, h_n and c_n.

    python lstm_reference.py   # torch 2.x, safetensors
"""
import torch
from safetensors.torch import save_file

torch.manual_seed(0)
tensors = {}
for tag, bidirectional in [("bi", True), ("uni", False)]:
    lstm = torch.nn.LSTM(5, 4, num_layers=2, batch_first=True, bidirectional=bidirectional)
    x = torch.randn(3, 7, 5)
    with torch.no_grad():
        y, (hn, cn) = lstm(x)
    tensors.update({f"{tag}.rnn.{k}": v for k, v in lstm.state_dict().items()})
    tensors.update({f"{tag}.{k}": v for k, v in dict(x=x, y=y, hn=hn, cn=cn).items()})
save_file({k: v.contiguous() for k, v in tensors.items()}, "lstm_small.safetensors")
