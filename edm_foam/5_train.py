import argparse
import copy
import csv
import math
import os
from importlib import import_module
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

dataset = import_module("1_dataset")
SongUNet = import_module("2_network").SongUNet
EDMPrecond = import_module("3_preconditioning").EDMPrecond
EDMLoss = import_module("4_loss").EDMLoss

def make_loaders(args, rank, world):
    #Reuse the exact 450/50 split and normalization defined in 1_dataset.py
    train, val = dataset.create_dataloaders(batch_size=args.batch_size, num_workers=0)
    # truncate the shuffled list to a multiple of world size before splitting
    sampler = DistributedSampler(train.dataset, num_replicas=world, rank=rank, shuffle=True, seed=42, drop_last=True)
    train = DataLoader(train.dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, pin_memory=True)
    val = DataLoader(val.dataset, batch_size=args.batch_size, sampler=range(rank, len(val.dataset), world), num_workers=0)
    return train, val

def global_mean(total, count):
    #reduce both the loss sum and image count, including unequal validation shards
    stats = torch.stack([total, total.new_tensor(count)])
    dist.all_reduce(stats)
    return (stats[0] / stats[1]).item()

@torch.no_grad()
def validate(ema, loader, loss_fn, device, rank):
    # repeat the same validation noise each epoch without resetting traning RNG
    total = torch.zeros((), device=device)
    count = 0
    with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
        torch.manual_seed(100000 + rank)
        for clean_x in loader:
            clean_x = clean_x.to(device)
            total += loss_fn(ema, clean_x) * len(clean_x)
            count += len(clean_x)
        return global_mean(total, count)

def train(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    train_loader, val_loader = make_loaders(args, rank, world)
    if not len(train_loader):
        raise ValueError("Empty training shard")

    torch.manual_seed(42)
    model = EDMPrecond(SongUNet(), sigma_data=0.936296).to(device)
    denoiser = DDP(model, device_ids=[0] if device.type == "cuda" else None)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    loss_fn = EDMLoss(P_mean=-1.2, P_std=1.2)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=args.lr)
    out = args.out
    best, step, start = math.inf, 0, 0

    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        start, step = state["epoch"], state["step"]
        del state
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        print(f"Output: {out} | ranks: {world} | batch per rank: {args.batch_size}")
        print(f"Training images/epoch: {len(train_loader.sampler)*world} | "
              f"steps/epoch: {len(train_loader)} | validation: {len(val_loader.dataset)}")
        with (out / "loss.csv").open("w") as f:
            csv.writer(f).writerow(["epoch", "step", "train_loss", "ema_val_loss"])
    dist.barrier()

    for epoch in range(start, args.epochs):
        #shuffle the training dataset, which training images each GPU receives
        train_loader.sampler.set_epoch(epoch)
        # set the training random seed, control random noise levels, gaussian noise, deopout and other pytorch random operations
        torch.manual_seed(1234 + epoch * world + rank)
        denoiser.train()
        total = torch.zeros((), device=device)
        count = 0
        for clean_x in train_loader:
            clean_x = clean_x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(denoiser, clean_x)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss on rank {rank}")
            loss.backward() # DDP averages parameter gradients across ranks
            optimizer.step()
            step += 1

            #short warm-up prevents the initial random model dominating the EMA
            decay = min(0.999, (step - 1) / (step + 9))
            with torch.no_grad():
                for avg, current in zip(ema.parameters(), model.parameters()):
                    avg.lerp_(current, 1 - decay)
            total += loss.detach() * len(clean_x)
            count += len(clean_x)

        train_loss = global_mean(total, count)
        val_loss = validate(ema, val_loader, loss_fn, device, rank)
        if not math.isfinite(val_loss):
            raise FloatingPointError("Nonfinite validation loss")
        if rank == 0:
            print(f"Epoch {epoch+1}/{args.epochs} | step {step} |"
                  f"train {train_loss:.6f} | EMA validation {val_loss:.6f}")
            with (out / "loss.csv").open("a") as f:
                csv.writer(f).writerow([epoch+1, step, train_loss, val_loss])
            if val_loss < best:
                best = val_loss
                torch.save({"ema": ema.state_dict(), "sigma_data": model.sigma_data, "epoch": epoch+1, "val_loss": best}, out / "best.tmp")
                (out / "best.tmp").replace(out / "best_ema.pt")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch+1, "step": step, "best": best, "sigma_data": model.sigma_data}, out / "latest.tmp")
            (out / "latest.tmp").replace(out / "latest.pt")
        dist.barrier()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5, help="Total epochs including resumed epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Images per GPU")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--resume", type=Path, help="Previous latest.pt, restores Adam learning rate")       
    args = parser.parse_args()
    rank = int(os.environ["SLURM_PROCID"])
    world = int(os.environ["SLURM_NTASKS"])
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU per Slurm task. Check GPU binding")
    torch.cuda.set_device(0)
    print(f"Rank {rank}/{world} | {torch.cuda.get_device_name(0)}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    try:
        train(args, torch.device("cuda:0"))
    finally:
        dist.destroy_process_group()




