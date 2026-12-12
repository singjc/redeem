# redeem-tracescore

TraceScore (OpenDIA Pretrained Assessment of Lineshapes) is the Candle trace signal model crate.
It owns memory-mapped v1/v2 dump readers, consensus label joins, augmentations, the Candle
model, training losses, and the OpenDIA deployment contract.

ONNX inputs are `frag [B,12,32,8]`, `ms1 [B,3,32]`, `fmeta [B,12,5]`, `scalars [B,K]`, and
`run [B,R]`. Outputs are `logit [B]` and `embedding [B,32]`. The v1 bring-up uses marginal
RT and IM traces from the existing OpenDIA dumps; v2 uses the full RT x IM fragment tensor.
