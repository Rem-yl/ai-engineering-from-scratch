import time

import torch
import torch.nn as nn


class Timer:
    """Context manager for measuring elapsed wall-clock time.

    Usage::

        with Timer("forward") as t:
            output = model(x)
        # prints: [forward] 0.1234s

    Args:
        name: Label printed alongside the elapsed time.
    """

    def __init__(self, name: str = "") -> None:
        """Initialize the timer.

        Args:
            name: Label for the timing output.
        """
        self.name = name

    def __enter__(self) -> "Timer":
        """Start the timer and return self.

        Returns:
            The Timer instance (self).
        """
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        """Stop the timer and print the elapsed duration.

        Args:
            *args: Exception info (exc_type, exc_value, traceback), unused.
        """
        elapsed = time.perf_counter() - self.start
        print(f"[{self.name}] {elapsed:.4f}s")


def debug_print(name: str, tensor: torch.Tensor) -> None:
    """Print tensor debugging info: shape, dtype, device, min, max, mean, has_nan.

    Args:
        name: Human-readable label for the tensor.
        tensor: The tensor to inspect.

    Returns:
        None — output is printed to stdout.

    Example:
        >>> t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> debug_print("t", t)
        t: shape=torch.Size([2, 2]), dtype=torch.float32, device=cpu, min=1.0000, max=4.0000, mean=2.5000, has_nan=False

        >>> t_nan = torch.tensor([1.0, float("nan"), 3.0])
        >>> debug_print("t_nan", t_nan)
        t_nan: shape=torch.Size([3]), dtype=torch.float32, device=cpu, min=nan, max=nan, mean=nan, has_nan=True
    """
    print(
        f"{name}: shape={tensor.shape}, dtype={tensor.dtype}, "
        f"device={tensor.device}, "
        f"min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, "
        f"mean={tensor.mean().item():.4f}, "
        f"has_nan={tensor.isnan().any().item()}"
    )


def check_shapes(model: nn.Module, sample_input: torch.Tensor) -> None:
    """Print input/output shapes for every module in a forward pass.

    Registers forward hooks on all submodules, runs one forward pass in
    ``torch.no_grad()`` mode, then removes the hooks.  Useful for catching
    silent shape mismatches during model development.

    Args:
        model: The ``nn.Module`` whose submodule shapes should be traced.
        sample_input: A dummy input tensor whose batch dimension matches the
            model's expected input shape.

    Returns:
        None — shape information is printed to stdout.

    Example:
        >>> simple = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        >>> x = torch.randn(1, 4)
        >>> check_shapes(simple, x)
        Input: torch.Size([1, 4])
        0: torch.Size([1, 4]) -> torch.Size([1, 8])
        1: torch.Size([1, 8]) -> torch.Size([1, 8])
        2: torch.Size([1, 8]) -> torch.Size([1, 2])
        : torch.Size([1, 4]) -> torch.Size([1, 2])
    """
    print(f"Input: {sample_input.shape}")
    hooks = []

    def make_hook(name: str):
        def hook(module: nn.Module, inp: torch.Tensor | tuple, out: any):
            in_shape = inp[0].shape if isinstance(inp, tuple) else inp.shape
            out_shape = out.shape if hasattr(out, "shape") else type(out)
            print(f"{name}: {in_shape} -> {out_shape}")

        return hook

    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(sample_input)

    for h in hooks:
        h.remove()


def detect_nan(model: nn.Module, loss: torch.Tensor, step: int) -> bool:
    """Check for NaN/Inf in loss and gradients, printing diagnostics.

    When the loss is NaN, iterates over all parameters and prints which
    ones have NaN or Inf gradients.  Typical use: call at each training
    step to catch exploding gradients early.

    Args:
        model: The ``nn.Module`` whose parameter gradients are inspected.
        loss: Scalar loss tensor from the current training step.
        step: Current training step (for log output).

    Returns:
        ``True`` if NaN was detected in the loss, ``False`` otherwise.

    Example:
        >>> net = nn.Linear(2, 1)
        >>> x = torch.randn(4, 2)
        >>> y = net(x)
        >>> loss_normal = y.mean()
        >>> loss_normal.backward()
        >>> detect_nan(net, loss_normal, step=0)
        False

        >>> loss_nan = torch.tensor(float("nan"))
        >>> detect_nan(net, loss_nan, step=1)
        Nan loss at step 1
        True
    """
    if torch.isnan(loss):
        print(f"Nan loss at step {step}")

        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"Nan gradient in {name}")

                if torch.isinf(param.grad).any():
                    print(f"Inf gradient in {name}")

        return True

    return False


def check_data_leakage(train_set, test_set, id_column="id"):
    train_ids = set(train_set[id_column].to_list())
    test_ids = set(test_set[id_column].tolist())
    overlap = train_ids & test_ids

    if overlap:
        print(f"DATA LEAKAGE: {len(overlap)} samples in both train and test")
        return True
    return False


def check_devices(model, *tensors):
    model_device = next(model.paramters()).device()
    print(f"Model device: {model_device}")

    for i, t in enumerate(tensors):
        if t.device != model_device:
            print(f"WARNING: tensor {i} on {t.device}, model on {model_device}")


if __name__ == "__main__":
    # Demo: check_shapes with a simple MLP
    demo_model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 5))
    x = torch.randn(2, 10)
    check_shapes(demo_model, x)
