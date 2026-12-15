"""LFM2.5 fused eager-expert calibration adapter; validates layout before use."""
import torch
from torch.nn import functional as F

def blocks(model):
    out=[]
    for _, m in model.named_modules():
        if type(m).__name__ == "Lfm2MoeSparseMoeBlock":
            e=m.experts
            if e.gate_up_proj.ndim!=3 or e.down_proj.ndim!=3 or m.gate.weight.shape[0]!=e.num_experts:
                raise ValueError("Unexpected LFM expert layout")
            out.append(m)
    if not out:
        raise ValueError("No supported expert blocks found")
    return out

@torch.no_grad()
def calibrate(model, token_batches):
    sums,counts,hooks=[],[],[]
    for block in blocks(model):
        e=block.experts
        s=torch.zeros(e.num_experts,dtype=torch.float64)
        c=torch.zeros(e.num_experts,dtype=torch.int64)
        def capture(mod,args,s=s,c=c):
            x,indices,gates=args
            for idx in indices.unique().tolist():
                row,slot=torch.where(indices==idx)
                gate,up=F.linear(x[row],mod.gate_up_proj[idx]).chunk(2,-1)
                out=F.linear(mod.act_fn(gate)*up,mod.down_proj[idx])
                s[idx]+=(gates[row,slot].float()*out.float().norm(dim=-1)).double().sum().cpu()
                c[idx]+=len(row)
        sums.append(s); counts.append(c); hooks.append(e.register_forward_pre_hook(capture))
    try:
        model.eval()
        for token_ids in token_batches:
            # Calibration samples must be unpadded: do not score padding tokens.
            model.model(input_ids=token_ids,use_cache=False)
    finally:
        for h in hooks: h.remove()
    if any(not c.sum() for c in counts):
        raise RuntimeError("Missing calibration data for an expert block")
    return [{"score":(s/c.clamp_min(1)).tolist(),"hits":c.tolist()} for s,c in zip(sums,counts)]

@torch.no_grad()
def compact(model, masks):
    """Physically compact in-place outside optimizers; keep top-k unchanged."""
    layers=blocks(model)
    if len(layers)!=len(masks) or len(set(map(len,masks)))!=1:
        raise ValueError("All routed layers need masks of identical width")
    for m,ids in zip(layers,masks):
        if not m.gate.top_k<=len(ids)<=m.experts.num_experts or any(not 0<=i<m.experts.num_experts for i in ids) or ids!=sorted(set(ids)):
            raise ValueError("Invalid retained expert IDs")
    def take(x,ids):
        return x.index_select(0,torch.tensor(ids,device=x.device))
    for m,ids in zip(layers,masks):
        e=m.experts
        for obj,name in ((e,"gate_up_proj"),(e,"down_proj"),(m.gate,"weight")):
            w=getattr(obj,name)
            setattr(obj,name,torch.nn.Parameter(take(w,ids),requires_grad=w.requires_grad))
        if m.use_expert_bias:
            m.expert_bias=take(m.expert_bias,ids)
        e.num_experts=m.gate.num_experts=len(ids)
    model.config.num_experts=len(masks[0])
