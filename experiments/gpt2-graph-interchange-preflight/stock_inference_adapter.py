"""Stock-only GPT-2 yes/no logits for the frozen receiver/donor relay fixture."""
import argparse
import hashlib
import itertools
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

MODEL_ID = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
MODEL_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
TOKENIZER_SHA256 = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
CONFIG_SHA256 = "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"
TOKENIZER_CONFIG_SHA256 = "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f"
FIXTURE_SHA256 = "ac3a2ec254be870f104ebaca0bacc3d4bcaa0c79353e76f8c1dd5c66bc3e909c"
ANSWER_IDS = (645, 3763)  # raw logits, ordered no/yes
SLOTS = ("pass0", "pass1", "inverse0", "inverse1", "mask0", "mask1",
         "donorRelay", "donorIndependent")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def frozen_rows(tokenizer_path):
    # Import the authoritative preflight; the mock tests need no tokenizers.
    from receiver_suffix_preflight import FAMILIES, ROLES, render, geometry, op, audit
    from tokenizers import Tokenizer

    require(digest(tokenizer_path) == TOKENIZER_SHA256, "tokenizer hash mismatch")
    receipt = audit(tokenizer_path)
    require(receipt["canonical_sha256"] == FIXTURE_SHA256, "preflight moved")
    tok = Tokenizer.from_file(str(tokenizer_path))
    require([tok.encode(" no").ids, tok.encode(" yes").ids] ==
            [[ANSWER_IDS[0]], [ANSWER_IDS[1]]], "changed answer IDs")
    table, groups = [], {}
    for family, names, first, second in FAMILIES:
        for bits, hint, independent in itertools.product(
                itertools.product((0, 1), repeat=4), ("yes", "no"), (0, 1)):
            head = render(names, (first, second), bits, hint, independent)
            relay = op(second, op(first, *bits[:2]), op(first, *bits[2:]))
            body, twins = [], []
            group_id = "/".join((family, "".join(map(str, bits)), hint, str(independent)))
            roles = {}
            for role, mask in itertools.product(ROLES, (0, 1)):
                prompt = f"{head} Route: {role}; Mask: {mask}; Read Target. Answer:"
                k, ids = geometry(tok, prompt)
                answer = {"pass": relay, "inverse": 1 - relay, "mask": mask}[role]
                require(k == 41 and len(ids) == 57, "receiver geometry mismatch")
                for label, answer_id in zip((" no", " yes"), ANSWER_IDS):
                    require(tok.encode(prompt + label).ids == list(ids) + [answer_id],
                            "unstable receiver answer boundary")
                body.append((role, mask, k, ids, answer))
                roles[role + str(mask)] = ids
            for read, slot in (("relay", "donorRelay"), ("Independent", "donorIndependent")):
                prompt = f"{head} Route: pass; Mask: 0; Read {read}. Answer:"
                k, ids = geometry(tok, prompt)
                for label, answer_id in zip((" no", " yes"), ANSWER_IDS):
                    require(tok.encode(prompt + label).ids == list(ids) + [answer_id],
                            "unstable donor answer boundary")
                twins.append((k, ids))
                roles[slot] = ids
                require(k == body[0][2] and ids[:k+1] == body[0][3][:k+1],
                        "donor upstream IDs drifted")
            table.append((family, bits, hint, independent, relay, body, twins))
            groups[group_id] = roles
    observed = hashlib.sha256(json.dumps(table, separators=(",", ":")).encode()).hexdigest()
    require(observed == FIXTURE_SHA256, "inference table differs from frozen preflight")
    validate_groups(groups)
    return groups, receipt

def validate_groups(groups):
    expected = {"/".join((f, format(b, "04b"), h, str(i)))
                for f, b, h, i in itertools.product(
                    ("fit", "holdout"), range(16), ("yes", "no"), (0, 1))}
    require(set(groups) == expected, "missing or extra prefix groups")
    seen = set()
    for group, roles in groups.items():
        require(set(roles) == set(SLOTS), f"missing or extra slots: {group}")
        for slot, ids in roles.items():
            require(isinstance(ids, (tuple, list)) and ids and
                    all(type(t) is int and 0 <= t < 50257 for t in ids),
                    f"invalid token IDs: {group} {slot}")
            key = tuple(ids)
            require(key not in seen, f"duplicate prompt IDs: {group} {slot}")
            seen.add(key)
    require(len(seen) == 1024, "wrong total prompt count")

def infer_rows(groups, predict_batch, batch_size):
    """Callback receives only IDs, never prompt IDs, roles, labels, masks or gold."""
    require(type(batch_size) is int and 1 <= batch_size <= 32, "batch size must be 1..32")
    validate_groups(groups)
    by_length = defaultdict(list)
    for group, roles in groups.items():
        for slot in SLOTS:
            ids = tuple(roles[slot])
            by_length[len(ids)].append((group, slot, ids))
    output = {group: {} for group in groups}
    for length in sorted(by_length):
        rows = by_length[length]
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            scores = predict_batch([ids for _, _, ids in batch])
            require(len(scores) == len(batch), "wrong model batch output")
            for (group, slot, _), pair in zip(batch, scores):
                require(len(pair) == 2 and all(math.isfinite(x) for x in pair),
                        f"non-finite or wrong-size raw logits: {group} {slot}")
                output[group][slot] = [float(x) for x in pair]
    require(sum(len(x) for x in output.values()) == 1024, "incomplete logits")
    return output

def score_stock(model_dir, output, batch_size, threads):
    # Fixture and all local file identities are checked BEFORE loading model weights.
    groups, fixture = frozen_rows(model_dir / "tokenizer.json")
    names = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
    hashes = {name: digest(model_dir / name) for name in names}
    require(hashes["model.safetensors"] == MODEL_SHA256, "wrong original stock weights")
    require(hashes["tokenizer.json"] == TOKENIZER_SHA256, "wrong tokenizer")
    require(hashes["config.json"] == CONFIG_SHA256, "wrong stock config")
    require(hashes["tokenizer_config.json"] == TOKENIZER_CONFIG_SHA256, "wrong tokenizer config")
    require(not (model_dir / "adapter_config.json").exists() and
            not (model_dir / "model.safetensors.index.json").exists(), "ambiguous checkpoint directory")
    require(1 <= threads <= 8, "threads must be 1..8")
    require(1 <= batch_size <= 32, "batch size must be 1..32")
    import torch
    import transformers
    import tokenizers
    import safetensors
    from transformers import AutoModelForCausalLM
    require(torch.__version__.split("+")[0] == "2.7.1" and
            transformers.__version__ == "4.53.3" and tokenizers.__version__ == "0.21.4" and
            safetensors.__version__ == "0.6.2", "runtime version differs from pinned stock experiment")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model, info = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.float32, output_loading_info=True)
    c = model.config
    require((c.model_type, c.vocab_size, c.n_positions, c.n_embd, c.n_layer, c.n_head)
            == ("gpt2", 50257, 1024, 768, 12, 12), "incompatible GPT-2 config")
    require(not info.get("unexpected_keys") and not info.get("mismatched_keys") and
            not info.get("error_msgs"), f"stock model load mismatch: {info}")
    require(set(info.get("missing_keys", ())) <= {"lm_head.weight"} and
            model.get_input_embeddings().weight.data_ptr() ==
            model.get_output_embeddings().weight.data_ptr(), "stock head is not tied")
    require(all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()),
            "unexpected model placement/dtype")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    def predict_batch(ids):
        inputs = torch.tensor(ids, dtype=torch.long)
        with torch.inference_mode():
            logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
            require(logits.shape == (len(ids), 1, c.vocab_size), "wrong final-token logit geometry")
            return logits[:, -1, list(ANSWER_IDS)].tolist()

    scores = infer_rows(groups, predict_batch, batch_size)
    receipt = {"meaning": "unpatched stock behavior, not transfer",
               "model_id": MODEL_ID + "@" + REVISION, "model_sha256": MODEL_SHA256,
               "model_files_sha256": hashes, "manifest_sha256": FIXTURE_SHA256,
               "fixture_receipt": fixture, "answer_token_ids": list(ANSWER_IDS),
               "runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
                           "tokenizers": tokenizers.__version__, "safetensors": safetensors.__version__,
                           "device": "cpu", "dtype": "float32", "threads": threads,
                           "batch_size": batch_size},
               "groups": scores}
    # Never replace an existing result or leave a partial valid-looking file on failure.
    output = output.resolve()
    require(not output.exists(), "output already exists")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                     dir=output.parent, prefix=".stock-", suffix=".tmp") as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(receipt, tmp, allow_nan=False, indent=2, sort_keys=True)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp_path, output)  # no replacement, same directory/filesystem
        finally:
            tmp_path.unlink(missing_ok=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    score_stock(a.model_dir, a.output, a.batch, a.threads)

if __name__ == "__main__":
    main()
