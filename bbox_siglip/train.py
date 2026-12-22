"""Train BBox-SigLIP: SigLIP2 and the new box encoder, fine-tuned together on annotated images.

The queries of a batch come from bbox_siglip.data. The loss is SigLIP's sigmoid loss, averaged over three kinds of
pairs: a query with the image it was made from (match), the same query with every other image of the batch (no
match), and a moved-window query with its own image (no match). The batch is the images of all GPUs together.

BBox-SigLIP was trained with the defaults below on 8 GPUs, 256 images a step, 200,000 steps:

    torchrun --nproc_per_node 8 -m bbox_siglip.train --data FOLDER --out runs/bbox-siglip

BBox-SigLIP-20k stopped the same run early: --steps 20000 --schedule-steps 328628. Without torchrun the file runs on
one GPU, or on the CPU.

--data is a folder of Parquet files or a dataset on the Hub, with the columns of
Ki-Seki/bbox-siglip-train-examples (100 training images: enough to run this file, not to train a model). OUT gets a
model folder every --save-every steps, which bbox_siglip.evaluate scores, and last.pt, which --resume continues.
"""

import argparse
import json
import math
import os
import shutil
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoProcessor

from . import modeling_bbox_siglip
from .data import Draws, Examples, collate, parquet_files
from .encode import PATCHES
from .modeling_bbox_siglip import BBoxSiglipModel

NEW = ("box_encoder.", "fusion.")


class Gather(torch.autograd.Function):
    """The tensors of all GPUs, joined in rank order. Backwards, each GPU receives the gradient of its own part,
    summed over what every GPU computed with it."""

    @staticmethod
    def forward(ctx, tensor):
        parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, tensor)
        return torch.cat(parts)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        dist.all_reduce(grad)
        return grad.chunk(dist.get_world_size())[dist.get_rank()]


def sigmoid_loss(queries, images, scale, bias, query_image, image_ids, moved):
    """SigLIP's sigmoid loss, the mean over the supervised pairs of the whole batch.

    queries [Q, d]: this GPU's query vectors; query_image [Q]: the id of the image each was made from; moved [Q]:
    whether it is a moved-window query. images [N, d] and image_ids [N]: this GPU's images, joined here with those of
    the other GPUs. A query with its own window matches its image and no other; a moved window is paired with its
    own image only, as a mismatch. Stand-in images (id -1) enter no pair.
    """
    world = dist.get_world_size() if dist.is_initialized() else 1
    if world > 1:
        images, image_ids = Gather.apply(images), Gather.apply(image_ids)
    logits = (queries.float() @ images.float().T) * scale.float() + bias.float()
    own = query_image[:, None] == image_ids[None, :]
    match = own & ~moved[:, None]
    used = (own | ~moved[:, None]) & (image_ids >= 0)[None, :]
    total = (F.softplus(torch.where(match, -logits, logits)) * used).sum()
    pairs = used.sum().float()
    if world > 1:  # the mean over all GPUs' pairs: DDP averages the GPUs' gradients, hence the factor
        dist.all_reduce(pairs)
        total = total * world
    return total / pairs.clamp(min=1)


def save_model(model, processor, folder):
    """A model folder as on the Hub: AutoModel.from_pretrained(folder, trust_remote_code=True) loads it."""
    model.config.auto_map = {"AutoModel": "modeling_bbox_siglip.BBoxSiglipModel"}
    model.save_pretrained(folder)
    processor.tokenizer.save_pretrained(folder)
    processor.image_processor.max_num_patches = PATCHES
    processor.image_processor.save_pretrained(folder)
    shutil.copyfile(modeling_bbox_siglip.__file__, os.path.join(folder, "modeling_bbox_siglip.py"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="folder of Parquet files, or a dataset on the Hub")
    ap.add_argument("--out", required=True, help="run folder: checkpoint-<step>/, last.pt, log.jsonl")
    ap.add_argument("--base", default="google/siglip2-base-patch16-naflex", help="SigLIP2 model to start from")
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--schedule-steps", type=int, help="length of the learning-rate schedule (default: --steps)")
    ap.add_argument("--batch", type=int, default=32, help="images per GPU")
    ap.add_argument("--lr", type=float, default=1e-6, help="peak learning rate of the two encoders")
    ap.add_argument("--new-lr", type=float, default=1e-4, help="peak learning rate of the box encoder and the fusion")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=8, help="data workers per GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt if it exists")
    a = ap.parse_args()

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:  # started by torchrun
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    os.makedirs(a.out, exist_ok=True)

    torch.manual_seed(a.seed)  # every GPU starts from the same new layers
    model = BBoxSiglipModel.from_pretrained(a.base).to(device)
    processor = AutoProcessor.from_pretrained(a.base)

    groups = []  # weight decay on matrices only; the new layers have their own learning rate
    for lr, new in ((a.lr, False), (a.new_lr, True)):
        params = [p for n, p in model.named_parameters() if n.startswith(NEW) == new]
        groups.append({"params": [p for p in params if p.ndim > 1], "lr": lr, "weight_decay": 0.01})
        groups.append({"params": [p for p in params if p.ndim <= 1], "lr": lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)
    total = a.schedule_steps or a.steps

    def factor(step):  # linear warm-up, then cosine decay to a tenth of the peak
        if step < a.warmup:
            return (step + 1) / a.warmup
        return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1, (step - a.warmup) / max(1, total - a.warmup))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)

    step = 0
    if a.resume and os.path.exists(f"{a.out}/last.pt"):
        state = torch.load(f"{a.out}/last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step = state["step"]
        print(f"resumed at step {step}", flush=True)

    data = Examples(parquet_files(a.data), processor, model.config.text_config.max_position_embeddings, a.seed)
    loader = torch.utils.data.DataLoader(
        data,
        batch_size=a.batch,
        sampler=Draws(len(data), a.seed, rank, world, skip=step * a.batch),
        num_workers=a.workers,
        collate_fn=collate,
        pin_memory=True,
    )
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    if rank == 0:
        print(f"{len(data):,} images, {world} x {a.batch} a step, {a.steps:,} steps on {device.type}", flush=True)

    model.train()
    batches, t0, running = iter(loader), time.time(), []
    while step < a.steps:
        batch = next(batches)
        images = {k: v.to(device, non_blocking=True) for k, v in batch["images"].items()}
        ids, boxes = batch["input_ids"].to(device), batch["boxes"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            image_vectors, query_vectors, scale, bias = net(input_ids=ids, boxes=boxes, **images)
        loss = sigmoid_loss(
            query_vectors,
            image_vectors,
            scale,
            bias,
            batch["query_image"].to(device),
            batch["image_ids"].to(device),
            batch["moved"].to(device),
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if rank != 0:
            continue
        running.append(loss.item())
        if step % 100 == 0 or step == a.steps:
            entry = {"step": step, "loss": sum(running) / len(running), "gradient_norm": norm.item()}
            entry["learning_rate"] = sched.get_last_lr()[0]
            print(json.dumps(entry), f"{(time.time() - t0) / len(running):.2f} s/step", flush=True)
            with open(f"{a.out}/log.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
            t0, running = time.time(), []
        if step % a.save_every == 0 or step == a.steps:
            save_model(model, processor, f"{a.out}/checkpoint-{step}")
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}
            torch.save(state, f"{a.out}/last.pt")
    if rank == 0:
        print("TRAIN_DONE", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
