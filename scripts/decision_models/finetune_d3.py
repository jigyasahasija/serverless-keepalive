# pyright: reportMissingImports=false
# Fine-tune a D3 decision model (e.g. D3 Mini) on our two questions, on a PACE GPU (scripts/pace/d3_finetune.sbatch).
#
# D3 renders each question into a prompt, reads the backbone's final-norm state at the last prompt token, and scores
# the question's options with a 255-way readout matrix (d3_runtime.py in the model repository). Its packaged model
# refuses training, so this script drives the same runtime pieces with gradients on:
#
#   --mode head   the backbone stays frozen; only the readout is trained, on hidden states computed once.
#   --mode lora   low-rank adapters on the backbone's linear layers, trained together with the readout.
#
# Training data comes from training days 0-6 (azure_finetune_train.jsonl), and the epoch or step to keep is chosen on
# days 7-8 (azure_finetune_val.jsonl). The kept model then answers the 3,000 test requests (azure_requests.jsonl),
# which are written in score_d3.py's format, so scripts/decision_models/analyze.py compares them with everything else.
# --mode none answers the test requests with the unmodified model through this same code, as the like-for-like base.
#
#   python scripts/decision_models/finetune_d3.py --model-dir <D3 snapshot> --mode head --name d3-mini-ft-head
import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint
from transformers import AutoModel

YES = 1  # a yes/no question's options are (no, yes) in that order (d3_format.to_answer reads the yes share at 1)


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in open(path)]
    return rows[:limit] if limit else rows


def encode(rt, rows: list[dict]) -> dict:
    """One item per (decision, question): token ids, option count, option keys and, when known, the answer's index."""
    items = {"seq": [], "count": [], "target": [], "decision": [], "question": [], "keys": []}
    for r in rows:
        prep = rt.prepare(r["state"], r["questions"])
        if prep.errors:
            raise ValueError(f"decision {r['decision']}: {prep.errors}")
        for key in prep.keys:
            q = prep.questions[key]
            items["seq"].append(prep.sequences[key])
            items["count"].append(len(q.keys))
            items["decision"].append(r["decision"])
            items["question"].append(key)
            items["keys"].append(list(q.keys) if q.kind == "choice" else ["no", "yes"])
            if "answers" in r:
                a = r["answers"][key]
                items["target"].append((YES if a == "yes" else 1 - YES) if q.kind == "noul" else list(q.keys).index(a))
    return items


class Scorer(torch.nn.Module):
    """The runtime's text path (embeddings, PromptEncoder, last-token state, readout) with autograd allowed."""

    def __init__(self, rt):
        super().__init__()
        self.rt = rt
        self.readout = torch.nn.Parameter(rt.readout.detach().clone().float())
        self.temperature = float(rt.temperature)
        self.sdpa = sys.modules[type(rt).__module__].sdpa_backends

    def hidden(self, seqs: list[list[int]]) -> torch.Tensor:
        rt, width = self.rt, max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), rt.pad_id, dtype=torch.long)
        present = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):  # left padding, as in D3.logits
            ids[i, width - len(s):] = torch.as_tensor(s)
            present[i, width - len(s):] = 1
        ids, present = ids.to(rt.device), present.to(rt.device)
        with self.sdpa(rt.device):
            embeds = rt.backbone.get_input_embeddings()(ids)
            if rt.encoder is not None:
                return rt.encoder(embeds, present)[:, -1].float()
            return rt.backbone(input_ids=ids, attention_mask=present, use_cache=False).last_hidden_state[:, -1].float()

    def logits(self, hidden: torch.Tensor, counts) -> torch.Tensor:
        z = hidden @ self.readout.T
        limit = torch.as_tensor(list(counts), device=z.device)[:, None]
        invalid = torch.arange(z.shape[1], device=z.device)[None] >= limit
        return z.masked_fill(invalid, float("-inf")) / self.temperature


def make_trainable_copies(module: torch.nn.Module) -> None:
    """Weights loaded under torch.inference_mode cannot take part in autograd; replace them with plain copies."""
    with torch.no_grad():
        for p in module.parameters():
            if p.is_inference():
                p.data = p.data.clone()
        for b in module.buffers():
            if b.is_inference():
                b.data = b.data.clone()


def batches(n: int, size: int, rng: np.random.Generator | None = None):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, size):
        yield order[i:i + size]


@torch.no_grad()
def hidden_states(scorer: Scorer, items: dict, batch: int) -> torch.Tensor:
    # Sorting by length keeps padding low; the result is put back in item order
    order = np.argsort([len(s) for s in items["seq"]])
    out = torch.empty((len(order), scorer.readout.shape[1]))
    for idx in batches(len(order), batch):
        rows = order[idx]
        out[rows] = scorer.hidden([items["seq"][i] for i in rows]).cpu()
    return out


def val_loss(scorer: Scorer, items: dict, hidden: torch.Tensor | None, batch: int) -> float:
    total, n = 0.0, len(items["seq"])
    with torch.no_grad():
        for idx in batches(n, batch):
            h = hidden[idx].to(scorer.rt.device) if hidden is not None else scorer.hidden([items["seq"][i] for i in idx])
            z = scorer.logits(h, [items["count"][i] for i in idx])
            total += torch.nn.functional.cross_entropy(z, torch.as_tensor([items["target"][i] for i in idx], device=z.device),
                                                       reduction="sum").item()
    return total / n


def train_head(scorer: Scorer, train: dict, val: dict, args) -> None:
    t0 = time.time()
    h_train, h_val = hidden_states(scorer, train, args.batch), hidden_states(scorer, val, args.batch)
    print(f"hidden states for {len(h_train):,} + {len(h_val):,} prompts in {time.time() - t0:.0f}s", flush=True)
    init = scorer.readout.detach().clone()
    opt = torch.optim.AdamW([scorer.readout], lr=args.lr, weight_decay=0.0)
    y = torch.as_tensor(train["target"])
    best = (val_loss(scorer, val, h_val, 4096), 0, init.clone())
    print(f"epoch 0: validation loss {best[0]:.4f}", flush=True)
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        for idx in batches(len(y), 512, rng):
            h = h_train[idx].to(scorer.rt.device)
            z = scorer.logits(h, [train["count"][i] for i in idx])
            # Pull toward the released readout, so the few trained rows do not drift on 30k examples
            loss = torch.nn.functional.cross_entropy(z, y[idx].to(z.device)) + args.l2 * (scorer.readout - init).pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = val_loss(scorer, val, h_val, 4096)
        print(f"epoch {epoch}: validation loss {v:.4f}", flush=True)
        if v < best[0]:
            best = (v, epoch, scorer.readout.detach().clone())
    with torch.no_grad():
        scorer.readout.copy_(best[2])
    print(f"kept epoch {best[1]} (validation loss {best[0]:.4f})", flush=True)


def train_lora(scorer: Scorer, train: dict, val: dict, args) -> None:
    from peft import LoraConfig, inject_adapter_in_model

    lm = scorer.rt.backbone.language_model
    make_trainable_copies(scorer.rt.backbone)
    names = sorted({n.rsplit(".", 1)[-1] for n, m in lm.named_modules() if isinstance(m, torch.nn.Linear)})
    print(f"LoRA on linear layers named {names}", flush=True)
    inject_adapter_in_model(LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=names), lm)
    for n, p in scorer.rt.backbone.named_parameters():
        p.requires_grad = "lora_" in n
        if "lora_" in n:
            p.data = p.data.float()
    # Recompute each layer's activations in the backward pass: storing them for 32 layers fills a 48 GB GPU.
    # Only the layers' own flag is set, since the D3 wrapper refuses train() and LoRA dropout should stay off.
    from transformers.modeling_layers import GradientCheckpointingLayer
    ckpt = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    for m in lm.modules():
        if isinstance(m, GradientCheckpointingLayer):
            m.gradient_checkpointing, m._gradient_checkpointing_func, m.training = True, ckpt, True
    params = [p for p in scorer.rt.backbone.parameters() if p.requires_grad] + [scorer.readout]
    print(f"{sum(p.numel() for p in params):,} trainable parameters", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(train["seq"]) / args.batch) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(args.seed)

    def snapshot():
        lora = {n: p.detach().clone() for n, p in lm.named_parameters() if "lora_" in n}
        return lora, scorer.readout.detach().clone()

    def restore(state):
        lora, readout = state
        own = dict(lm.named_parameters())
        with torch.no_grad():
            for n, v in lora.items():
                own[n].copy_(v)
            scorer.readout.copy_(readout)

    best = (val_loss(scorer, val, None, args.batch), 0, snapshot())
    print(f"step 0: validation loss {best[0]:.4f}", flush=True)
    step, t0 = 0, time.time()
    for _ in range(args.epochs):
        for idx in batches(len(train["seq"]), args.batch, rng):
            z = scorer.logits(scorer.hidden([train["seq"][i] for i in idx]), [train["count"][i] for i in idx])
            loss = torch.nn.functional.cross_entropy(z, torch.as_tensor([train["target"][i] for i in idx], device=z.device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % args.eval_every == 0 or step == steps:
                v = val_loss(scorer, val, None, args.batch)
                print(f"step {step}/{steps} ({time.time() - t0:.0f}s): train loss {loss.item():.4f}, "
                      f"validation loss {v:.4f}", flush=True)
                if v < best[0]:
                    best = (v, step, snapshot())
    restore(best[2])
    print(f"kept step {best[1]} (validation loss {best[0]:.4f})", flush=True)
    if args.save:
        torch.save({"lora": best[2][0], "readout": best[2][1].cpu()}, args.save)


@torch.no_grad()
def answer(scorer: Scorer, items: dict, batch: int) -> list[dict]:
    out: dict[int, dict] = {}
    order = np.argsort([len(s) for s in items["seq"]])
    for idx in batches(len(order), batch):
        rows = order[idx]
        z = scorer.logits(scorer.hidden([items["seq"][i] for i in rows]), [items["count"][i] for i in rows])
        probs = torch.softmax(z, dim=-1).cpu().numpy()
        for i, p in zip(rows, probs):
            d, q, keys = items["decision"][i], items["question"][i], items["keys"][i]
            rec = out.setdefault(d, {"decision": d})
            if q == "long_gap":
                rec["p_long"] = float(p[YES])
            else:
                rec[q] = {k: float(v) for k, v in zip(keys, p[:len(keys)])}
    return list(out.values())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True, help="local D3 snapshot (the Hugging Face cache folder)")
    p.add_argument("--data", default="data/decision_models")
    p.add_argument("--mode", choices=["none", "head", "lora"], required=True)
    p.add_argument("--name", required=True, help="model name in the output, e.g. d3-mini-ft-head")
    p.add_argument("--max-train", type=int, default=None, help="use only the first N training decisions")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save", default=None, help="where to save the LoRA adapters and readout")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.epochs = args.epochs or (30 if args.mode == "head" else 1)
    args.lr = args.lr or (1e-3 if args.mode == "head" else 1e-4)
    torch.manual_seed(args.seed)
    data = Path(args.data)

    t0 = time.time()
    model = AutoModel.from_pretrained(args.model_dir, trust_remote_code=True, device="cuda:0")  # D3 needs an index
    rt = model.runtime
    scorer = Scorer(rt)
    print(f"loaded {args.model_dir} on {rt.device} in {time.time() - t0:.0f}s", flush=True)
    test = encode(rt, read_jsonl(data / "azure_requests.jsonl"))
    if args.mode != "none":
        train = encode(rt, read_jsonl(data / "azure_finetune_train.jsonl", args.max_train))
        val = encode(rt, read_jsonl(data / "azure_finetune_val.jsonl"))
        print(f"{len(train['seq']):,} training prompts, {len(val['seq']):,} validation prompts; "
              f"longest {max(map(len, train['seq']))} tokens", flush=True)
        (train_head if args.mode == "head" else train_lora)(scorer, train, val, args)
    t0 = time.time()
    answers = answer(scorer, test, args.batch * 4)
    out = data / f"azure_{args.name}.jsonl"
    with open(out, "w") as f:
        for a in answers:
            f.write(json.dumps({**a, "model": f"local/{args.name}"}) + "\n")
    print(f"{args.name}: answered {len(answers):,} test decisions in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
