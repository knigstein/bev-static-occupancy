"""LSS v2 trainer for 2×T4.

validate  train on train, score TTA IoU on val
final     restart from ImageNet on train+val for the epoch chosen on val
infer     write submission.zip from a final checkpoint
"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from data import Frames
from evaluation import forward, move, objective, submit, validate
from model import LSSv2, warmup

DATA_ROOT = Path("/kaggle/temp/lss_data")
OUTPUT_DIR = Path("/kaggle/working")


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validate", "final", "infer"], default="validate")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=2, help="Global batch. DataParallel keeps one frame per T4.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-checkpoint", action="store_true", help="Keep all backbone activations. Risks OOM on T4.")
    parser.add_argument("--no-bda", action="store_true", help="Train without yaw/scale BEV augmentation.")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    val_run = args.stage == "validate"
    source = None
    if not val_run:
        path = args.checkpoint or out / ("best.pt" if args.stage == "final" else "final.pt")
        source = torch.load(path, map_location="cpu", weights_only=True)
        if args.stage == "final" and source["stage"] != "validate":
            raise ValueError("Final training needs a checkpoint selected on held-out validation")
    raw = LSSv2(pretrained=args.stage != "infer" and not args.resume).to(device)
    if device.type == "cuda":
        warmup()
        raw.backbone.checkpoint = not args.no_checkpoint
    net = nn.DataParallel(raw) if torch.cuda.device_count() >= 2 else raw
    print(
        "device", device, "GPUs", torch.cuda.device_count(),
        "checkpoint", raw.backbone.checkpoint, "bda", not args.no_bda, flush=True,
    )

    def loader(dataset, shuffle=False):
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            pin_memory=device.type == "cuda",
        )

    if args.stage == "infer":
        raw.load_state_dict(source["model"])
    else:
        train = Frames(args.data_root, "train", augment=True, bda=not args.no_bda)
        if val_run:
            valid = loader(Frames(args.data_root, "val"))
        else:
            train = ConcatDataset([train, Frames(args.data_root, "val", augment=True, bda=not args.no_bda)])
        train = loader(train, shuffle=True)
        horizon = args.epochs if val_run else source["horizon"]
        epochs = horizon if val_run else source["epoch"]
        optimizer = torch.optim.AdamW(
            [
                {"params": raw.backbone.parameters(), "lr": 1e-4},
                {"params": raw.head_parameters(), "lr": 5e-4},
            ],
            weight_decay=1e-4,
        )
        warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.05, total_iters=len(train))
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=horizon)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best, start = -1.0, 1
        if args.resume:
            state = torch.load(args.resume, map_location="cpu", weights_only=True)
            if (state["stage"], state["horizon"], state["epochs"], state["steps"]) != (
                args.stage, horizon, epochs, len(train)
            ):
                raise ValueError("Resume settings differ")
            raw.load_state_dict(state["model"])
            for item, key in ((optimizer, "optimizer"), (warm, "warm"), (cosine, "cosine"), (scaler, "scaler")):
                item.load_state_dict(state[key])
            best, start = state["best"], state["epoch"] + 1
            del state
        for epoch in range(start, epochs + 1):
            tick = time.monotonic()
            net.train()
            total = 0.0
            for batch in tqdm(train, desc=f"epoch {epoch}", mininterval=10):
                batch = move(batch, device)
                optimizer.zero_grad(set_to_none=True)
                loss = objective(forward(net, batch, device), batch["grid"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(raw.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                if epoch == 1:
                    warm.step()
                total += loss.item()
            if epoch > 1:
                cosine.step()
            log = dict(epoch=epoch, train_loss=total / len(train))
            record = dict(model=raw.state_dict(), stage=args.stage, epoch=epoch, horizon=horizon)
            if val_run:
                metrics = validate(net, valid, device)
                log.update(metrics)
                if metrics["tta"]["val_IoU"] > best:
                    best = metrics["tta"]["val_IoU"]
                    save(dict(record, metrics=metrics), out / "best.pt")
            elif epoch == epochs:
                save(dict(record, metrics=source["metrics"]), out / "final.pt")
            log["seconds"] = round(time.monotonic() - tick, 1)
            print(json.dumps(log), flush=True)
            with (out / f"{args.stage}.jsonl").open("a") as file:
                file.write(json.dumps(log) + "\n")
            save(
                dict(
                    record,
                    best=best,
                    epochs=epochs,
                    steps=len(train),
                    optimizer=optimizer.state_dict(),
                    warm=warm.state_dict(),
                    cosine=cosine.state_dict(),
                    scaler=scaler.state_dict(),
                ),
                out / f"{args.stage}_last.pt",
            )
    if not val_run:
        test = Frames(args.data_root, "test")
        result = submit(
            net,
            loader(test),
            device,
            source["metrics"]["tta"]["best_threshold"],
            out / "submission.zip",
            (test.path / "info.csv").read_bytes(),
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
