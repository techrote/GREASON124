"""Same-runner warm inference and literal-token loss for a previously ranked real MoE."""
import argparse, hashlib, json, math, statistics, time
from pathlib import Path
REPO="LiquidAI/LFM2.5-8B-A1B-Base"
REV="6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8"
DOCS=(
 ("mechanism","A brass dial clicked once when the spindle came to rest. The apprentice tightened the screw only after switching off the motor."),
 ("ledger","The dispatch ledger listed three shipments. The third was returned unopened, while the other two were delivered to the warehouse."),
 ("weather","By sunrise the low cloud had cleared from the eastern ridge. The climbers left the shelter and crossed the quiet field."),
 ("dialogue","Which handle opens the cabinet? The older caretaker pointed to the wooden handle beside the red label."),
 ("sequence","The technician first recorded the serial number. She then disconnected the power, removed the cover and placed the loose screws in a tray."),
 ("code","def running_sum(values):\n    total = 0\n    for value in values:\n        total += value\n    return total\n"),
 ("arithmetic","The stall had eight apples and sold three. It now has five apples. A second stall had seven pears and sold two."),
 ("contrast","Members of the reserve team can attend practice. Only the active team may take part in the final match."),
)
FRESH=(
 ("survey","The surveyor borrowed a level to check the south wall. The numbers agreed with the west marks but not with the blueprint."),
 ("narrative","Mina heard the first bell from the library steps. She finished her notes, folded the page, and left before the second bell."),
 ("wildlife","The bird removed a strip of bark and then returned to the same branch. Below the nest lay a pile of split twigs."),
 ("recipe","Warm the stock gently, stir in the rice, and wait until the grains take up the liquid. Add the herbs after turning off the heat."),
 ("ambiguity","The council kept the ferry running until the new bridge opened. Only the night crossing was cancelled during the repairs."),
 ("code_filter","def positive_values(items):\n    for item in items:\n        if item > 0:\n            yield item\n"),
 ("arithmetic_count","A cable was cut into four pieces of equal length. The original cable was twenty metres long, so each piece measured five metres."),
 ("instruction","Do not use the plastic latch to lift the lid. Close the valve, take hold of the steel handle, and lift slowly."),
 ("advice","The shop owner advised waiting until the paint was dry before refitting the parts. The screws should turn easily without forcing them."),
 ("puzzle","The square token was too large for the left slot. The round token fitted both slots, but only the right slot had a matching symbol."),
 ("provenance","The second letter had a red seal but no return address. It was placed with the unverified papers rather than with the official minutes."),
 ("time","Once the final train had passed through, the station clock stopped at eleven. The porter wrote down the time and locked the office."),
)
def mem():
    rows={}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:","VmHWM:","RssAnon:","RssFile:")):
            k,v,*_=line.split();rows[k[:-1]]=int(v)
    return rows
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--arm",required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--model-dir",type=Path,required=True)
    ap.add_argument("--mask-file",type=Path);ap.add_argument("--adapter",type=Path);args=ap.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from lfm_hooks import compact
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    root=args.model_dir
    assert root.name==REV
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.bfloat16,trust_remote_code=False).eval()
    m.set_experts_implementation("eager")
    loads=time.perf_counter()-start; load_mem=mem(); base=sum(p.numel() for p in m.parameters())
    ad=None
    if args.adapter:
        from safetensors.torch import load_file
        ad=hashlib.sha256(args.adapter.read_bytes()).hexdigest()
        updates=load_file(str(args.adapter))
        names=dict(m.named_parameters())
        assert len(updates)==3 and len([k for k in updates if k.endswith("gate.weight")])==2
        with torch.no_grad():
            for k,value in updates.items():
                assert value.shape==names[k].shape and value.dtype==names[k].dtype
                names[k].copy_(value)
    md=None;cs=0.
    if args.arm!="stock":
        drop=int(args.arm.removeprefix("prune"))/100
        assert drop in (.25,.50,.75)
        md=hashlib.sha256(args.mask_file.read_bytes()).hexdigest()
        spec=json.loads(args.mask_file.read_text())
        assert spec["model"]==REPO and spec["revision"]==REV and spec["drop"]==drop
        t0=time.perf_counter();compact(m,spec["masks"]);cs=time.perf_counter()-t0
    compact_mem=mem(); retained=sum(p.numel() for p in m.parameters())
    times=[];detail=[]
    with torch.inference_mode():
        # Warm both arms using identical shapes. No decode claim from prefill timing.
        for _ in range(2):
            x=torch.tensor([tok.encode(DOCS[0][1],add_special_tokens=False)])
            m.model(input_ids=x,use_cache=False)
        warm_mem=mem()
        for k,doc in DOCS+FRESH:
            ids=torch.tensor([tok.encode(doc,add_special_tokens=False)])
            lt=time.perf_counter()
            h=m.model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
            elapsed=time.perf_counter()-lt
            # Score literal next tokens, no multiple-choice format and no floor.
            loss=[]
            for i in range(0,len(h),8):
                hd=h[i:i+8]
                logits=m.lm_head(hd).float()
                loss.extend(F.cross_entropy(logits,ids[0,i+1:i+1+len(hd)],reduction="none").tolist())
            detail.append(dict(id=k,tokens=len(loss),nll=sum(loss),prefill_seconds=elapsed))
            times.append(elapsed)
            print(json.dumps({"arm":args.arm,"doc":detail[-1]}),flush=True)
    nll=sum(r["nll"] for r in detail); tokens=sum(r["tokens"] for r in detail)
    panel={}
    old_ids={name for name,_ in DOCS}
    for key,subset in (("original",[d for d in detail if d["id"] in old_ids]),("fresh",[d for d in detail if d["id"] not in old_ids])):
        count=sum(d["tokens"] for d in subset)
        loss=sum(d["nll"] for d in subset)/count
        panel[key]=dict(tokens=count,documents=len(subset),mean_nll=loss,perplexity=math.exp(loss))
    report=dict(panels=panel,adapter_sha256=ad,arm=args.arm,revision=REV,base_params=base,retained_params=retained,
                nominal_bf16_bytes=retained*2,active_top_k=m.config.num_experts_per_tok,
                load_seconds=loads,compaction_seconds=cs,mask_sha256=md,
                load_memory=load_mem,post_compact_memory=compact_mem,warm_memory=warm_mem,end_memory=mem(),
                warm_prefill_p50_s=statistics.median(times),heldout_mean_nll=nll/tokens,
                perplexity=math.exp(nll/tokens),scored_tokens=tokens,documents=detail)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("documents",)},indent=2))
if __name__=="__main__":main()
