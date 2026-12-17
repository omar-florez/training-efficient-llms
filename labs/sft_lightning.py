"""Supervised fine-tuning of a causal LM with PyTorch Lightning + FSDP.

One script for one GPU or many:
    python sft_lightning.py --model Qwen/Qwen3-1.7B-Base --precision bf16-mixed --devices 1   # one A100
    python sft_lightning.py --model Qwen/Qwen3-1.7B-Base --precision bf16-mixed --devices 8   # one 8-GPU node
    python sft_lightning.py --model Qwen/Qwen3-0.6B-Base --precision 16-mixed  --devices 2   # two T4s (fp16)

Practices built in (Efficient Training of LLMs, Ch. 14-18 and 23):
  * loss only on assistant tokens, from a chat template we control;
  * loss normalized by the number of target tokens in the whole optimizer step, across
    gradient-accumulation micro-batches and across ranks (not a mean of per-batch means);
  * FSDP full sharding per decoder layer, activation recomputation per layer;
  * mixed precision with fp32 master weights and fp32 gradient reduction;
  * gradient clipping on the sharded gradients (the FSDP root's clip_grad_norm_), after unscaling;
  * AdamW without decay on norms, biases and embeddings; warmup + cosine schedule;
  * periodic checkpoints that resume training, token-weighted validation loss, throughput logging,
    and an export to a standard Hugging Face folder at the end.

Input data: JSONL files with one {"messages": [{"role": ..., "content": ...}, ...]} per line.
"""
import argparse, json, math, os, time
from functools import partial

import torch
import torch.nn.functional as F
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import FSDPStrategy
from torch.utils.data import DataLoader, Dataset, DistributedSampler

IGNORE = -100

# --------------------------------------------------------------------------- data

# ChatML. A base model has no chat format yet: we choose the one we will train and serve with.
def render_pieces(messages):
    """Yield (text, trainable) pieces. Only assistant content and its end marker are trained."""
    for m in messages:
        if m["role"] == "assistant":
            yield "<|im_start|>assistant\n", False
            yield m["content"] + "<|im_end|>", True
            yield "\n", False
        else:
            yield f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", False


def build_example(messages, tok, max_len):
    """Tokenize piece by piece so the label mask is exact; returns None if too long or nothing to learn."""
    ids, labels = [], []
    for text, train in render_pieces(messages):
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if train else [IGNORE] * len(t)
    if len(ids) > max_len or all(l == IGNORE for l in labels):
        return None
    return {"input_ids": ids, "labels": labels}


class SFTDataset(Dataset):
    def __init__(self, path, tok, max_len):
        self.rows, self.dropped = [], 0
        with open(path) as f:
            for line in f:
                ex = build_example(json.loads(line)["messages"], tok, max_len)
                if ex is None:
                    self.dropped += 1
                else:
                    self.rows.append(ex)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def pad(batch, pad_id):
    n = max(len(r["input_ids"]) for r in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, r in enumerate(batch):
        k = len(r["input_ids"])
        ids[i, :k] = torch.tensor(r["input_ids"]); lab[i, :k] = torch.tensor(r["labels"]); att[i, :k] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def collate_step(batch, pad_id, micro_bs):
    """One DataLoader item = one optimizer step's worth of examples for this rank.
    Sorting by length before splitting into micro-batches groups similar lengths (less padding)."""
    batch = sorted(batch, key=lambda r: len(r["input_ids"]))
    return [pad(batch[i:i + micro_bs], pad_id) for i in range(0, len(batch), micro_bs)]


# --------------------------------------------------------------------------- model

class SFTModule(L.LightningModule):
    def __init__(self, model, lr, weight_decay, warmup_ratio, total_steps, data=None):
        super().__init__()
        self.model = model
        self.data = data                             # (train_ds, val_ds, pad_id, per_rank, micro_bs, shuffle, seed)
        self.lr, self.wd, self.warmup_ratio, self.total_steps = lr, weight_decay, warmup_ratio, total_steps
        self.automatic_optimization = False          # we normalize the loss across micro-batches ourselves
        self.val_sum, self.val_n = 0.0, 0.0
        self.t_last, self.grad_norm = None, float("nan")

    def token_loss_sum(self, mb):
        logits = self.model(input_ids=mb["input_ids"], attention_mask=mb["attention_mask"]).logits
        y = mb["labels"][:, 1:]
        return F.cross_entropy(logits[:, :-1].float().flatten(0, 1), y.flatten(),
                               ignore_index=IGNORE, reduction="sum"), (y != IGNORE).sum()

    def training_step(self, micro_batches, batch_idx):
        opt, sched = self.optimizers(), self.lr_schedulers()
        # Every target token in the optimizer step, on every rank, counts the same.
        n_local = sum((mb["labels"][:, 1:] != IGNORE).sum() for mb in micro_batches).float()
        n_global = self.trainer.strategy.reduce(n_local.clone(), reduce_op="sum")
        world = self.trainer.world_size              # FSDP/DDP average gradients over ranks; undo that
        loss_sum = torch.zeros((), device=self.device)
        for mb in micro_batches:
            s, _ = self.token_loss_sum(mb)
            self.manual_backward(s * world / n_global)
            loss_sum += s.detach()
        opt.step()                                   # clipping happens in on_before_optimizer_step
        opt.zero_grad(set_to_none=True)
        sched.step()
        loss = self.trainer.strategy.reduce(loss_sum, reduce_op="sum") / n_global
        n_tok_step = self.trainer.strategy.reduce(
            sum(mb["attention_mask"].sum() for mb in micro_batches).float(), reduce_op="sum")
        now = time.time()
        tok_s = n_tok_step.item() / (now - self.t_last) if self.t_last else float("nan")
        self.t_last = now
        pad_eff = sum(mb["attention_mask"].sum() for mb in micro_batches).item() / \
            sum(mb["attention_mask"].numel() for mb in micro_batches)
        self.log_dict({"train_loss": loss, "target_tokens": n_global, "tokens_per_s": tok_s,
                       "grad_norm": self.grad_norm, "padding_efficiency": pad_eff}, prog_bar=True)

    def on_before_optimizer_step(self, optimizer):
        # Called after the fp16 scaler unscales the gradients. With FSDP the gradients are sharded:
        # only the root FSDP module's clip_grad_norm_ computes the true global norm.
        root = self.trainer.strategy.model
        if isinstance(self.trainer.strategy, FSDPStrategy):
            gn = root.clip_grad_norm_(1.0)
        else:
            gn = torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.grad_norm = float(gn)

    def validation_step(self, mb, batch_idx):
        s, n = self.token_loss_sum(mb)
        self.val_sum += s.detach(); self.val_n += n.float()

    def on_validation_epoch_end(self):
        s = self.trainer.strategy.reduce(torch.as_tensor(self.val_sum, device=self.device).float(), reduce_op="sum")
        n = self.trainer.strategy.reduce(torch.as_tensor(self.val_n, device=self.device).float(), reduce_op="sum")
        self.log("val_loss", s / n.clamp(min=1), prog_bar=True, sync_dist=False)
        self.val_sum, self.val_n = 0.0, 0.0

    # Our own DistributedSampler, built after the process group exists: the data order depends only on the
    # seed and the epoch, never on how many GPUs run the job (Lightning's injected sampler is turned off).
    def train_dataloader(self):
        train_ds, _, pad_id, per_rank, micro_bs, shuffle, seed = self.data
        sampler = DistributedSampler(train_ds, num_replicas=self.trainer.world_size, rank=self.trainer.global_rank,
                                     shuffle=shuffle, seed=seed, drop_last=True)
        return DataLoader(train_ds, batch_size=per_rank, sampler=sampler, drop_last=True, num_workers=2,
                          collate_fn=partial(collate_step, pad_id=pad_id, micro_bs=micro_bs))

    def val_dataloader(self):
        _, val_ds, pad_id, _, micro_bs, _, _ = self.data
        sampler = DistributedSampler(val_ds, num_replicas=self.trainer.world_size, rank=self.trainer.global_rank,
                                     shuffle=False)
        return DataLoader(val_ds, batch_size=micro_bs, sampler=sampler, num_workers=2,
                          collate_fn=partial(pad, pad_id=pad_id))

    def configure_optimizers(self):
        # With FSDP, Lightning calls this after wrapping (use_orig_params=True keeps the names).
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim < 2 or "norm" in n or "embed" in n else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": self.wd},
                                 {"params": no_decay, "weight_decay": 0.0}],
                                lr=self.lr, betas=(0.9, 0.95), eps=1e-8)   # not fused: fp16 must unscale first
        warm = max(1, int(self.warmup_ratio * self.total_steps))
        def f(step):
            if step < warm:
                return (step + 1) / warm
            t = (step - warm) / max(1, self.total_steps - warm)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))   # cosine to 10%
        sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


# --------------------------------------------------------------------------- export

def export_hf(trainer, module, tok, out_dir, model_ctor):
    """Gather full weights on rank 0 and save a standard Hugging Face folder."""
    strategy = trainer.strategy
    if isinstance(strategy, FSDPStrategy):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(strategy.model, StateDictType.FULL_STATE_DICT, cfg):
            sd = strategy.model.state_dict()
    else:
        sd = module.state_dict()
    if trainer.global_rank == 0:
        sd = {k.replace("_checkpoint_wrapped_module.", "").replace("_fsdp_wrapped_module.", "").removeprefix("model."): v
              for k, v in sd.items() if k.startswith("model.")}
        hf = model_ctor()
        missing, unexpected = hf.load_state_dict(sd, strict=False)
        missing = [k for k in missing if "lm_head" not in k]          # tied to the embeddings
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        hf.save_pretrained(out_dir); tok.save_pretrained(out_dir)
        print(f"exported to {out_dir}")
    strategy.barrier()


# --------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tiny", action="store_true", help="random tiny model (tests)")
    ap.add_argument("--train", default="train.jsonl"); ap.add_argument("--val", default="val.jsonl")
    ap.add_argument("--out", default="sft_out")
    ap.add_argument("--precision", default="bf16-mixed", choices=["bf16-mixed", "16-mixed", "32-true"])
    ap.add_argument("--accelerator", default="gpu"); ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--num_nodes", type=int, default=1)
    ap.add_argument("--strategy", default="fsdp", choices=["fsdp", "ddp", "auto"])
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--micro_bs", type=int, default=2)
    ap.add_argument("--global_bs", type=int, default=64, help="sequences per optimizer step, all ranks")
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--val_every", type=int, default=50); ap.add_argument("--ckpt_every", type=int, default=100)
    ap.add_argument("--no_shuffle", action="store_true"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3Config
    L.seed_everything(a.seed, workers=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    if a.tiny:
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=2, head_dim=32, tie_word_embeddings=True)
        ctor = lambda: AutoModelForCausalLM.from_config(cfg)
        torch.manual_seed(a.seed); model = ctor()
    else:
        cfg = AutoConfig.from_pretrained(a.model)
        ctor = lambda: AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)  # fp32 master weights
    model.config.use_cache = False
    layer_cls = type(model.model.layers[0])                    # e.g. Qwen3DecoderLayer

    world = a.devices * a.num_nodes
    per_rank = a.global_bs // world
    assert per_rank * world == a.global_bs and per_rank % a.micro_bs == 0, \
        "global_bs must divide into devices x micro_bs"
    train_ds, val_ds = SFTDataset(a.train, tok, a.max_len), SFTDataset(a.val, tok, a.max_len)
    print(f"train {len(train_ds)} (dropped {train_ds.dropped} > {a.max_len} tokens), val {len(val_ds)}; "
          f"global batch {a.global_bs} = {world} ranks x {per_rank // a.micro_bs} accumulation x {a.micro_bs} micro")
    steps_per_epoch = len(train_ds) // a.global_bs
    total = a.max_steps if a.max_steps > 0 else steps_per_epoch * a.epochs

    if a.strategy == "fsdp":
        from torch.distributed.fsdp import MixedPrecision
        half = {"bf16-mixed": torch.bfloat16, "16-mixed": torch.float16}.get(a.precision)
        mp = MixedPrecision(param_dtype=half, reduce_dtype=torch.float32, buffer_dtype=half) if half else None
        strategy = FSDPStrategy(auto_wrap_policy={layer_cls}, activation_checkpointing_policy={layer_cls},
                                sharding_strategy="FULL_SHARD", state_dict_type="sharded",
                                mixed_precision=mp, limit_all_gathers=True)
    else:
        strategy = a.strategy

    module = SFTModule(model, a.lr, a.weight_decay, a.warmup_ratio, total,
                       data=(train_ds, val_ds, pad_id, per_rank, a.micro_bs, not a.no_shuffle, a.seed))
    ckpt = ModelCheckpoint(dirpath=os.path.join(a.out, "checkpoints"), every_n_train_steps=a.ckpt_every,
                           save_last=True, save_top_k=-1)
    trainer = L.Trainer(accelerator=a.accelerator, devices=a.devices, num_nodes=a.num_nodes, strategy=strategy,
                        precision=a.precision, max_steps=total, val_check_interval=min(a.val_every, steps_per_epoch),
                        check_val_every_n_epoch=None if a.val_every else 1,
                        logger=CSVLogger(a.out, name="logs"), callbacks=[ckpt, LearningRateMonitor("step")],
                        log_every_n_steps=1, enable_model_summary=False, num_sanity_val_steps=0,
                        use_distributed_sampler=False)
    trainer.fit(module, ckpt_path="last" if a.resume else None)
    export_hf(trainer, module, tok, os.path.join(a.out, "hf"), ctor)


if __name__ == "__main__":
    main()
