"""Numerical checks for local-shard streamed AdamW."""

import pytest
import torch

from megatron.core.optimizer.cpu_offloading.streamed_adamw import StreamedAdamW
from megatron.core.optimizer.optimizer_config import OptimizerConfig


class _SmallChunks(StreamedAdamW):
    """Exercise input and output slot reuse without reserving full-size staging buffers."""

    _CHUNK = 4096
    _MIN_TRANSFER = 1024


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_streamed_adamw_matches_fp32_reference(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(123)
    p = torch.nn.Parameter(torch.randn(5 * 4096 + 17, device=device, dtype=torch.bfloat16))
    p_ref = torch.nn.Parameter(p.detach().float().cpu())
    kwargs = dict(lr=0.002, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01)
    opt = _SmallChunks([p], offload_fraction=1.0, **kwargs)
    ref = torch.optim.AdamW([p_ref], fused=True, **kwargs)
    threads = torch.get_num_threads()
    for _ in range(4):
        p.decoupled_grad = torch.randn_like(p)
        p_ref.grad = p.decoupled_grad.float().cpu()
        opt.step()
        ref.step()
        assert torch.get_num_threads() == threads
        torch.testing.assert_close(p.cpu(), p_ref.bfloat16(), atol=0.0, rtol=0.0)
        for index, expected in enumerate(
            (p_ref, ref.state[p_ref]["exp_avg"], ref.state[p_ref]["exp_avg_sq"])
        ):
            actual = torch.cat([part[index] for part in opt.state[p]["parts"]])
            torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
        opt.zero_grad()
        assert p.decoupled_grad is None
        ref.zero_grad()


def test_streamed_adamw_is_opt_in():
    assert not OptimizerConfig().optimizer_streamed_adamw
    with pytest.raises(ValueError, match="StreamedAdamW"):
        OptimizerConfig(optimizer_streamed_adamw=True)
