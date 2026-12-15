"""Reconstruct an LFM2 riddle fine-tune from its exact baseline and replacement last block."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from lfm_pilot import REPO, REV, WEIGHT


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_model",type=Path)
    p.add_argument("replacement",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    if args.output.exists():
        p.error("output must not already exist")
    if sha(args.source_model/"model.safetensors")!=WEIGHT:
        raise ValueError("incorrect baseline model")
    if not (args.source_model/"LICENSE").is_file():
        raise ValueError("original model license is required beside the baseline")
    model=AutoModelForCausalLM.from_pretrained(args.source_model,trust_remote_code=False,local_files_only=True,
                                               use_safetensors=True,torch_dtype=torch.float32)
    state=dict(model.named_parameters())
    prefix=f"model.layers.{len(model.model.layers)-1}."
    required={name for name in state if name.startswith(prefix)}
    with safe_open(args.replacement,framework="pt",device="cpu") as patch:
        meta=patch.metadata() or {}
        if (meta.get("base"),meta.get("revision"),meta.get("base_sha256"))!=(REPO,REV,WEIGHT):
            raise ValueError("replacement metadata is not bound to this baseline")
        if not required or set(patch.keys())!=required:
            raise ValueError("replacement is not exactly one complete last block")
        with torch.no_grad():
            for name in sorted(required):
                a=patch.get_tensor(name)
                if a.shape!=state[name].shape or not a.is_floating_point() or not torch.isfinite(a).all():
                    raise ValueError(f"invalid replacement tensor {name}")
                state[name].copy_(a)
    tok=AutoTokenizer.from_pretrained(args.source_model,trust_remote_code=False,local_files_only=True)
    model.save_pretrained(args.output,safe_serialization=True)
    tok.save_pretrained(args.output)
    shutil.copyfile(args.source_model/"LICENSE",args.output/"LICENSE")
    for name in ("README.md","NOTICE"):
        if (args.source_model/name).is_file():
            shutil.copyfile(args.source_model/name,args.output/("UPSTREAM-"+name))
    (args.output/"MODIFICATIONS.json").write_text(json.dumps(dict(
        upstream=REPO,revision=REV,baseline_model_sha256=WEIGHT,replacement_sha256=sha(args.replacement),
        modified="Last transformer block replaced; model reserialized in float32. All other tensor values from pinned baseline."),
        indent=2)+"\n")

if __name__=="__main__":
    main()
