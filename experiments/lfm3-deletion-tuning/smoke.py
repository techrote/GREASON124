import argparse, hashlib, json, os, time
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

REV = "1da06bec6a819da10b54c67e5c90972b46d81871"
PIN = {
    "configuration_lfm3.py": "a3cc0e726e8f4656f8468df5c8445f26e6dc8464",
    "lfm3_conv.py": "a1b67afdb605452f5a99751862863d5460a1fa69",
    "modeling_lfm3.py": "0ccffc7ed179c2e3aaa19ab93bba735abb1d124d",
    "config.json": "99c878848ecd01f7b599148315c84634b5c5c656",
    "generation_config.json": "828e9a1ac7789d8b38af0dfe573ab6362598745b",
    "tokenizer_config.json": "562b1ed0762f36c964646b8737081ced6af40754",
    "special_tokens_map.json": "5d871daaacbf26aaa9cb47c2935f30e797ee35a7",
    "chat_template.jinja": "d0747b8b5fc99eaecfe02a04eefcff75eb181334",
}
def emit(stage, **kw):
    print(json.dumps({"stage": stage, **kw}), flush=True)

def maxdiff(a, b):
    return (a.float() - b.float()).abs().max().item()

class GateSubset(nn.Module):
    """Research smoke: mask logits for a fixed subset of one frozen linear."""
    def __init__(self, base, ids):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.register_buffer("ids", ids)
        self.logit = nn.Parameter(torch.full((len(ids),), .06, dtype=torch.float32, device=ids.device))
        self.mode = "keep"
        self.alpha = 30.
        self.hard = None

    def forward(self, x):
        if self.mode == "keep":
            return self.base(x)
        w = self.base.weight
        orig = w.reshape(-1).index_select(0, self.ids)
        m = self.logit.mul(self.alpha).sigmoid() if self.mode == "soft" else self.hard
        patched = w.reshape(-1).scatter(0, self.ids, orig * m.to(w.dtype))
        return F.linear(x, patched.reshape_as(w), self.base.bias)

def synthetic():
    base = nn.Linear(4, 2, bias=True)
    with torch.no_grad():
        base.weight.copy_(torch.tensor([[1.,-2.,.5,3.],[-3.,.25,1.,2.]]));base.bias.copy_(torch.tensor([.25,-.125]))
    g = GateSubset(base, torch.tensor([1,4], dtype=torch.long))
    x = torch.tensor([[2.,3.,4.,5.]])
    ref = base(x).detach()
    assert torch.equal(g(x), ref)
    g.mode="hard";g.hard=torch.tensor([True,True]);assert torch.equal(g(x),ref)
    g.hard=torch.tensor([False,True]);assert torch.equal(g(x),ref+torch.tensor([[6.,0.]]))
    g.mode="soft";g(x).square().sum().backward()
    assert (g.logit.grad != 0).all() and base.weight.grad is None and base.bias.grad is None
    g.mode="keep";assert torch.equal(g(x),ref)
    emit("synthetic", exact_all_keep=True, exact_restore=True, signed_deletion_delta=6., mask_only_gradient=True)

def real(root, device, steps):
    for name,digest in PIN.items():
        b=(root/name).read_bytes()
        assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==digest, name
    # Text-only run: ignore unrelated globally installed optional GPU media extensions.
    for optional in ('torchvision', 'torchaudio'):
        if optional not in sys.modules:
            sys.modules[optional] = None
    from transformers import AutoModelForCausalLM, AutoTokenizer
    use_cuda = device=="cuda"
    if use_cuda:
        assert torch.cuda.is_available()
        free,total=torch.cuda.mem_get_info();assert free>10*(1<<30), "need 10 GiB free on selected GPU"
        torch.cuda.set_per_process_memory_fraction(.60)
        torch.cuda.reset_peak_memory_stats()
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    else:
        torch.set_num_threads(min(os.cpu_count() or 4, 4))
        dtype=torch.float32
        assert steps<=1,"CPU guard allows one step only"
    torch.manual_seed(42)
    since=time.monotonic()
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=True,
                                          use_safetensors=True, dtype=dtype, attn_implementation="eager")
    m.to(device).eval().requires_grad_(False)
    layers=m.model.layers
    assert len(layers)==24
    original=[(p,p._version) for p in m.parameters()]
    inputs=[tokenizer(t,return_tensors="pt").input_ids.to(device) for t in (
        "A connects to B. B connects to C. Can A reach C? Yes.",
        "D connects to E. F connects to G. Can D reach G? No.")]
    assert all(4<=x.shape[1]<=32 for x in inputs)
    def predict(t):
        return m(input_ids=t,use_cache=False).logits
    with torch.no_grad():
        ref=[predict(t).float().cpu() for t in inputs]
    layer=layers[12].feed_forward
    base=layer.w1
    assert tuple(base.weight.shape)==(7680,2048)
    ids=torch.randperm(base.weight.numel(),generator=torch.Generator().manual_seed(42))[:8192].to(device)
    g=GateSubset(base,ids);layer.w1=g
    with torch.no_grad():
        g.mode="hard";g.hard=torch.ones(len(ids),dtype=torch.bool,device=device)
        keep=max(maxdiff(predict(t).cpu(),y) for t,y in zip(inputs,ref));assert keep==0.,keep
        g.hard[:256]=False
        delete=max(maxdiff(predict(t).cpu(),y) for t,y in zip(inputs,ref));assert delete>0.,delete
        g.mode="keep"
        restore=max(maxdiff(predict(t).cpu(),y) for t,y in zip(inputs,ref));assert restore==0.,restore
    emit("real_forward", revision=REV, device=device, dtype=str(dtype), layer=12, sampled=len(ids),
         exact_keep_maxdiff=keep, known_deletion_maxdiff=delete, restore_maxdiff=restore,
         seconds=round(time.monotonic()-since,2))
    optimizer=torch.optim.AdamW([g.logit],lr=.02,weight_decay=0.)
    g.mode="soft"
    loss_rows=[]
    for k in range(steps):
        assert time.monotonic()-since < 160,"bounded smoke timed out before next step"
        optimizer.zero_grad(set_to_none=True)
        t=inputs[k%len(inputs)]
        o=predict(t)[:,:-1,:].float()
        loss=F.cross_entropy(o.reshape(-1,o.shape[-1]),t[:,1:].reshape(-1))
        loss.backward()
        grad = g.logit.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().max().item()>0.
        optimizer.step()
        if use_cuda: torch.cuda.synchronize()
        loss_rows.append([round(loss.item(),7),grad.abs().max().item()])
        emit("step", index=k+1, loss=loss_rows[-1][0], gradient_max=loss_rows[-1][1])
    assert all(p.grad is None and p._version == v for p,v in original)
    g.mode="hard";g.hard=g.logit.detach()>0
    with torch.no_grad():
        ref_hard=predict(inputs[0]).float().cpu()
        packed = (g.hard.to("cpu", torch.uint8).numpy()).tobytes()
        g.hard = torch.frombuffer(bytearray(packed),dtype=torch.uint8).bool().to(device)
        assert torch.equal(ref_hard,predict(inputs[0]).float().cpu())
    emit("summary", revision=REV, steps=steps, device=device, dtype=str(dtype), base_unchanged=True,
         hard_mask_roundtrip=True, mask_deleted=int((~g.hard).sum().item()), mask_subset=len(ids),
         peak_allocated_mib=(torch.cuda.max_memory_allocated()//(1<<20) if use_cuda else None),
         peak_reserved_mib=(torch.cuda.max_memory_reserved()//(1<<20) if use_cuda else None),
         seconds=round(time.monotonic()-since,2), torch=torch.__version__,
         gpu=(torch.cuda.get_device_name() if use_cuda else None))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--steps", type=int, choices=range(1,17), default=4)
    a=p.parse_args()
    synthetic()
    if a.checkpoint: real(a.checkpoint,a.device,a.steps)
