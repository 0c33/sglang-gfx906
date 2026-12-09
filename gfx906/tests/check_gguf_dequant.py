"""SGLang dequantize_gguf_weight vs the gguf package reference, per tensor."""
import sys
import numpy as np, torch, gguf
from gguf.quants import dequantize
from sglang.srt.layers.quantization.gguf import dequantize_gguf_weight

r = gguf.GGUFReader(sys.argv[1])
names = sys.argv[2:]
for t in r.tensors:
    if t.name not in names:
        continue
    ref = torch.from_numpy(np.array(dequantize(t.data, t.tensor_type), dtype=np.float32))
    q = torch.from_numpy(np.array(t.data)).cuda()
    got = dequantize_gguf_weight(q, int(t.tensor_type), torch.float32).cpu()
    got = got.reshape(ref.shape) if got.numel() == ref.numel() else got
    if got.shape != ref.shape:
        print(f"{t.name} {t.tensor_type.name}: SHAPE got {tuple(got.shape)} ref {tuple(ref.shape)}")
        continue
    err = (got - ref).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    print(f"{t.name} {t.tensor_type.name} {tuple(ref.shape)}: max|err| {err:.3e} cos {cos:.6f}", flush=True)
