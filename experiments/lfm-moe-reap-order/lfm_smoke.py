"""Smoke actual LFM architecture on tiny random weights (not a pretrained bench)."""
import json
import torch
from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM
from lfm_hooks import blocks, calibrate, compact
from reap_kernel import retain
import numpy as np

torch.manual_seed(17)
config=Lfm2MoeConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
    moe_intermediate_size=32, num_hidden_layers=3, num_dense_layers=1,
    num_attention_heads=4, num_key_value_heads=2,
    num_experts=8, num_experts_per_tok=2, use_expert_bias=True,
    layer_types=["conv","full_attention","conv"])
m=Lfm2MoeForCausalLM(config).eval()
m.set_experts_implementation("eager")
x=torch.randint(0,64,(1,12))
n=lambda:sum(p.numel() for p in m.parameters())
base=n()
before=m(x,use_cache=False).logits.detach()
cal=calibrate(m,[x,torch.randint(0,64,(1,15))])
assert all(sum(x["hits"])==54 for x in cal)
compact(m,[list(range(8)) for _ in blocks(m)])
torch.testing.assert_close(m(x,use_cache=False).logits,before)
assert base==n()
masks=[retain(np.array(v["score"]),.5,2).tolist() for v in cal]
compact(m,masks)
after=m(x,use_cache=False).logits
assert n()<base and after.shape==before.shape and torch.isfinite(after).all()
after.square().mean().backward()
assert all(b.experts.down_proj.grad is not None for b in blocks(m))
m.save_pretrained("tiny-reaped")
reload=Lfm2MoeForCausalLM.from_pretrained("tiny-reaped").eval()
reload.set_experts_implementation("eager")
torch.testing.assert_close(reload(x,use_cache=False).logits,after)
print(json.dumps({"base":base,"compacted":n(),"masks":masks,"calibration":cal,"scope":"random tiny actual architecture; not pretrained"}))
