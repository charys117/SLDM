import torch
import typing as t


def to_device(batch: t.Any, device: t.Union[str, torch.device]) -> t.Any:
    """
    Recursively move tensors in `batch` to `device`.
    Supported batch types:
      - torch.Tensor
      - tuple/list of elements
      - dict of elements
    Non-tensor values are returned as-is.
    """
    if torch.is_tensor(batch):
        return batch.to(device)
    if isinstance(batch, tuple):
        return tuple(to_device(x, device) for x in batch)
    if isinstance(batch, list):
        return [to_device(x, device) for x in batch]
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    return batch


def _infer_batch_size(batch: t.Any) -> int:
    """
    Best effort: if batch is a Tensor, batch_size = batch.shape[0]
    If batch is (x, y, ...) and x is Tensor, use x.shape[0]
    If dict, try first tensor value.
    Raise ValueError if cannot infer.
    """
    if torch.is_tensor(batch):
        if batch.dim() == 0:
            raise ValueError("Cannot infer batch size from scalar tensor.")
        return int(batch.shape[0])

    if isinstance(batch, (tuple, list)):
        for item in batch:
            try:
                return _infer_batch_size(item)
            except ValueError:
                continue
        raise ValueError("Cannot infer batch size from sequence batch.")

    if isinstance(batch, dict):
        for item in batch.values():
            try:
                return _infer_batch_size(item)
            except ValueError:
                continue
        raise ValueError("Cannot infer batch size from mapping batch.")

    raise ValueError("Cannot infer batch size from batch.")


@torch.no_grad()
def eval_one_epoch(model, loader, loss_fn, device) -> float:
    """
    model.eval(); iterate over loader; compute mean loss.
    loss_fn signature: loss_fn(model, batch) -> scalar tensor
    Move batch to device using to_device.
    Return average loss weighted by batch size.
    """
    model.eval()
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        batch = to_device(batch, device)
        loss = loss_fn(model, batch)
        loss_value = float(loss.item()) if torch.is_tensor(loss) else float(loss)
        batch_size = _infer_batch_size(batch)
        total_loss += loss_value * batch_size
        total_examples += batch_size

    if total_examples == 0:
        return 0.0
    return total_loss / total_examples


def train_one_epoch(
    model,
    loader,
    optimizer,
    loss_fn,
    device,
    grad_clip: t.Optional[float] = None,
) -> float:
    """
    model.train(); iterate over loader; compute gradients and optimize.
    - optimizer.zero_grad(set_to_none=True)
    - loss.backward()
    - optional grad clipping via torch.nn.utils.clip_grad_norm_
    - optimizer.step()
    Return average loss weighted by batch size.
    """
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        loss_value = float(loss.item()) if torch.is_tensor(loss) else float(loss)
        batch_size = _infer_batch_size(batch)
        total_loss += loss_value * batch_size
        total_examples += batch_size

    if total_examples == 0:
        return 0.0
    return total_loss / total_examples

