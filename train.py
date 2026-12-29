"""Train SeleRT, select on validation MSE and evaluate the selected model once."""
import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import FILES, splits
from models.SeleRT import Model


PRESETS = json.loads(Path(__file__).with_name("presets.json").read_text())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=sorted(PRESETS))
    parser.add_argument("--root", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--legacy-prompts", action="store_true",
                        help="Reproduce the old timestamp fields and frequency lookup")
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on CUDA")
    parser.add_argument("--smoke", action="store_true",
                        help="Check one training batch and one validation batch only")
    for key in ("seed", "epochs", "batch_size", "patience", "e_layers", "d_model", "d_ff"):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    parser.add_argument("--percent", type=int, choices=[10, 100])
    for key in ("learning_rate", "dropout", "reg_weight"):
        parser.add_argument("--" + key.replace("_", "-"), type=float)
    args = parser.parse_args(argv)
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if min(args.epochs, args.batch_size, args.patience, args.e_layers, args.d_model, args.d_ff) < 1:
        parser.error("Counts and dimensions must be positive")
    name, horizon = args.preset.split("-")
    args.data, args.pred_len = name, int(horizon)
    args.data_path = Path(FILES[name]).name if args.legacy_prompts else name
    args.task_name = "long_term_forecast"
    args.seq_len, args.patch_len, args.stride = 96, 16, 8
    args.llm_model, args.llm_dim, args.llm_layers, args.n_heads = "GPT2", 768, 6, 8
    return args


@torch.no_grad()
def evaluate(model, loader, device, smoke=False):
    model.eval()
    square = absolute = count = 0
    for x, marks, target in loader:
        pred = model(x.to(device), marks.to(device), None, None, mode="eval")
        err = pred - target.to(device)
        square += err.square().sum().item()
        absolute += err.abs().sum().item()
        count += err.numel()
        if smoke:
            break
    return {"mse": square / count, "mae": absolute / count}


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires CUDA")
    training, validation, test = splits(args)
    args.enc_in = training.values.size(1)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, drop_last=True)
    if not len(loader):
        raise ValueError("Training split smaller than one batch")
    valid_loader = DataLoader(validation, batch_size=args.batch_size)
    model = Model(args).to(device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.learning_rate, epochs=args.epochs,
        steps_per_epoch=len(loader), pct_start=.2)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    best, best_epoch = float("inf"), 0
    if not args.smoke:
        suffix = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run = args.output / f"{args.preset}-p{args.percent}-s{args.seed}-{suffix}"
        run.mkdir(parents=True, exist_ok=False)
        (run / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        print("Run directory", run, flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, marks, y in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                forecast, consistency = model(x.to(device), marks.to(device), None, None)
                loss = torch.nn.functional.mse_loss(forecast, y.to(device)) + consistency
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            if args.smoke:
                break
        val = evaluate(model, valid_loader, device, args.smoke)
        if not math.isfinite(val["mse"]):
            raise FloatingPointError("Non-finite validation loss")
        if args.smoke:
            print("Smoke test passed", device, "forecast shape", tuple(forecast.shape))
            return
        record = json.dumps(dict(epoch=epoch, validation=val))
        print(record, flush=True)
        with (run / "epochs.jsonl").open("a") as stream:
            print(record, file=stream)
        if val["mse"] < best:
            best, best_epoch = val["mse"], epoch
            torch.save(model.state_dict(), run / "best.pth")
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(torch.load(run / "best.pth", map_location="cpu", weights_only=True))
    result = dict(epoch=best_epoch, validation_mse=best,
                  test=evaluate(model, DataLoader(test, batch_size=args.batch_size), device))
    (run / "result.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    train(parse_args())
