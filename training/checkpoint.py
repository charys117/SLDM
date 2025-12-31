import os
import torch
import typing as t


def save_checkpoint(
    path: str,
    model,
    optimizer,
    epoch: int,
    step: int,
    extra: dict | None = None,
    ema=None,
    scheduler=None,
):
    """
    Save a torch checkpoint dict with keys:
      - "model": model.state_dict()
      - "optimizer": optimizer.state_dict()  (if optimizer is not None)
      - "epoch": epoch
      - "step": step
      - "extra": extra (optional)
      - "ema": ema.state_dict() (optional)
      - "scheduler": scheduler.state_dict() (optional)
    Use torch.save. Ensure directory exists if needed.
    """
    checkpoint: dict[str, t.Any] = {
        "model": model.state_dict(),
        "epoch": epoch,
        "step": step,
    }
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    if extra is not None:
        checkpoint["extra"] = extra
    if ema is not None:
        checkpoint["ema"] = ema.state_dict()
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()

    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model,
    optimizer=None,
    map_location: t.Union[str, torch.device] = "cpu",
    ema=None,
    scheduler=None,
) -> dict:
    """
    Load checkpoint, restore model state.
    If optimizer is provided and checkpoint has "optimizer", restore it too.
    If ema is provided and checkpoint has "ema", restore it too.
    If scheduler is provided and checkpoint has "scheduler", restore it too.
    Return the loaded checkpoint dict (including epoch/step/extra).
    """
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model"])

    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if ema is not None and checkpoint.get("ema") is not None:
        ema.load_state_dict(checkpoint["ema"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    return checkpoint
