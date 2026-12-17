"""Stream FP32 AdamW over Megatron-FSDP local shards with bounded pinned host memory."""

import os
from typing import NamedTuple

import torch


def _local(tensor):
    """FSDP exposes either a local tensor or a DTensor with a local shard."""
    return getattr(tensor, "_local_tensor", tensor)


class _Part(NamedTuple):
    param: torch.Tensor
    grad: torch.Tensor
    master: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    step: torch.Tensor
    group: dict

    def update(self, gradient):
        """Apply AdamW to the master and moments on the same device."""
        beta1, beta2 = self.group["betas"]
        torch._fused_adamw_(
            [self.master],
            [gradient],
            [self.first],
            [self.second],
            [],
            [self.step],
            lr=self.group["lr"],
            beta1=beta1,
            beta2=beta2,
            weight_decay=self.group["weight_decay"],
            eps=self.group["eps"],
            amsgrad=False,
            maximize=False,
        )


class _Slot(NamedTuple):
    gradient: torch.Tensor
    parameter: torch.Tensor
    arrived: torch.cuda.Event
    uploaded: torch.cuda.Event


class StreamedAdamW(torch.optim.Optimizer):
    """Chunked CPU offload for BF16 Megatron-FSDP v1 training benchmarks.

    Keep FP32 master parameters and moments on the same device. The first step
    initializes them lazily. Subsequent steps overlap CPU compute with independent
    transfers in each direction. The chunk state is local to the current sharding
    and does not support distributed optimizer checkpoint save or restore.
    """

    _CHUNK = 1 << 25
    _MIN_TRANSFER = 1 << 18
    _SLOTS = 3

    def __init__(self, params, *, offload_fraction, lr, betas, eps, weight_decay):
        if not 0.0 <= offload_fraction <= 1.0:
            raise ValueError("optimizer_offload_fraction must be in [0, 1]")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        parameters = [p for group in self.param_groups for p in group["params"]]
        budget = int(sum(_local(p).numel() for p in parameters) * (1 - offload_fraction))
        self._on_device = set()
        for p in parameters:
            count = _local(p).numel()
            # Do not cache large embedding shards on the accelerator.
            if 0 < count <= budget and count < 1_000_000_000:
                budget -= count
                self._on_device.add(p)
        self._slots = []
        self._threads = int(os.environ.get("MCORE_STREAMED_ADAMW_THREADS", torch.get_num_threads()))
        if self._threads < 1:
            raise ValueError("MCORE_STREAMED_ADAMW_THREADS must be positive")

    def zero_grad(self, set_to_none=True):
        """Clear conventional and precision-aware gradients."""
        super().zero_grad(set_to_none=set_to_none)
        for group in self.param_groups:
            for p in group["params"]:
                if getattr(p, "decoupled_grad", None) is not None:
                    if set_to_none:
                        p.decoupled_grad = None
                    else:
                        _local(p.decoupled_grad).zero_()

    def _pipeline(self, parts):
        if not self._slots:
            self._down = torch.cuda.Stream()
            self._up = torch.cuda.Stream()
            for _ in range(self._SLOTS):
                grad = torch.empty(self._CHUNK, dtype=torch.bfloat16, pin_memory=True)
                param = torch.empty_like(grad, pin_memory=True)
                self._slots.append(_Slot(grad, param, torch.cuda.Event(), torch.cuda.Event()))
            self._buffer = torch.empty(self._CHUNK, device="cpu", dtype=torch.float32)
        self._down.wait_stream(torch.cuda.current_stream())
        self._up.wait_stream(torch.cuda.current_stream())

        def submit(index):
            source = parts[index].grad
            slot = self._slots[index % self._SLOTS]
            with torch.cuda.stream(self._down):
                slot.gradient[: source.numel()].copy_(source, non_blocking=True)
                slot.arrived.record()

        for i in range(min(self._SLOTS, len(parts))):
            submit(i)
        for i, part in enumerate(parts):
            slot = self._slots[i % self._SLOTS]
            n = part.grad.numel()
            slot.arrived.synchronize()
            grad = self._buffer[:n]
            grad.copy_(slot.gradient[:n])
            # Only the input slot is free. The previous upload may still be in flight.
            if i + self._SLOTS < len(parts):
                submit(i + self._SLOTS)
            part.update(grad)
            if i >= self._SLOTS:
                slot.uploaded.synchronize()
            slot.parameter[:n].copy_(part.master)
            with torch.cuda.stream(self._up):
                part.param.copy_(slot.parameter[:n], non_blocking=True)
                slot.uploaded.record()
        self._up.synchronize()

    def _parts(self, p, group):
        param = _local(p)
        grad = getattr(p, "decoupled_grad", None)
        if grad is None:
            grad = p.grad
        if grad is None or not param.numel():
            return
        grad = _local(grad)
        if grad.numel() != param.numel() or not param.is_contiguous():
            raise ValueError("StreamedAdamW needs a contiguous local shard and matching gradient")
        device = param.device if p in self._on_device else torch.device("cpu")
        state = self.state[p]
        new = not state
        if new:
            state["parts"] = []
            state["step"] = torch.zeros((), device=device, dtype=torch.float32)
        state["step"].add_(1)
        params = param.view(-1).split(self._CHUNK)
        gradients = grad.reshape(-1).split(self._CHUNK)
        for i, (value, gradient) in enumerate(zip(params, gradients)):
            if new:
                master = value.detach().to(device=device, dtype=torch.float32, copy=True)
                state["parts"].append((master, torch.zeros_like(master), torch.zeros_like(master)))
            part = _Part(value, gradient, *state["parts"][i], state["step"], group)
            if (
                not new
                and device.type == "cpu"
                and value.is_cuda
                and value.dtype == gradient.dtype == torch.bfloat16
                and gradient.is_contiguous()
                and gradient.numel() >= self._MIN_TRANSFER
            ):
                yield part
            else:
                part.update(gradient.to(device=device, dtype=torch.float32))
                value.copy_(part.master)

    @torch.no_grad()
    def step(self, closure=None):
        """Update each local shard once, restoring the training thread count on failure."""
        if closure is not None:
            raise ValueError("StreamedAdamW does not accept closures")
        threads = torch.get_num_threads()
        try:
            if self._threads != threads:
                torch.set_num_threads(self._threads)
            pending = []
            for group in self.param_groups:
                for p in group["params"]:
                    pending.extend(self._parts(p, group))
            if pending:
                self._pipeline(pending)
        finally:
            if self._threads != threads:
                torch.set_num_threads(threads)
