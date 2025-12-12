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
):
    """
    Save a torch checkpoint dict with keys:
      - "model": model.state_dict()
      - "optimizer": optimizer.state_dict()  (if optimizer is not None)
      - "epoch": epoch
      - "step": step
      - "extra": extra (optional)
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

    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model,
    optimizer=None,
    map_location: t.Union[str, torch.device] = "cpu",
) -> dict:
    """
    Load checkpoint, restore model state.
    If optimizer is provided and checkpoint has "optimizer", restore it too.
    Return the loaded checkpoint dict (including epoch/step/extra).
    """
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model"])

    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

    return checkpoint

