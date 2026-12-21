"""Isolate weight rounding in TICO GPTQ. Run on CPU from a TICO checkout."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

import tico.quantization.algorithm.fpi_gptq.util as search
import tico.quantization.algorithm.gptq.gptq as final
from tico.circle.runtime.quantization import round_half_away_from_zero
from tico.quantization.algorithm.gptq.quantizer import GPTQQuantizer
from tico.quantization.config.gptq import GPTQConfig


def half_away(x, scale, zero, maxq):
    # Same UINT4 formula as TICO, using the Circle reference rounding function.
    rounded = torch.from_numpy(round_half_away_from_zero((x / scale).numpy()))
    codes = torch.clamp(rounded + zero, 0, maxq)
    return scale * (codes - zero)


@torch.no_grad()
def fit(x, w, search_away=False, final_away=False):
    layer = torch.nn.Linear(2, 1, bias=False)
    layer.weight.copy_(w)
    cfg = GPTQConfig(
        weight_bits=4, mse="mse_for_gptq", actorder=False, show_progress=False
    )
    gptq = GPTQQuantizer(cfg)
    gptq.prepare(layer)
    layer(x)
    # Keep zero-point rounding, Hessian, damping and grid generation unchanged.
    with ExitStack() as stack:
        if search_away:
            stack.enter_context(patch.object(search, "quantize", half_away))
        if final_away:
            stack.enter_context(patch.object(final, "quantize", half_away))
        gptq.convert(layer)

    grid = layer.quantizers[""]
    assert grid.zero.item() == 0
    mse = (layer(x) - x @ w.T).square().mean().item()
    return grid.scale.item(), layer.weight.detach(), mse


def main():
    w = torch.tensor([[0.495, 15.0]])
    assert (w[0, 0] / 0.99).item() == 0.5
    for b in (3.0, -3.0):
        x = torch.tensor([[1.0, b], [0.0, 1.0]])
        print(f"\nX = {x.tolist()}")
        print("search  final  scale  weights         output MSE")
        results = {}
        for a, f in ((False, False), (False, True), (True, False), (True, True)):
            scale, weight, mse = fit(x, w, a, f)
            results[a, f] = scale, mse
            name = ("even", "away")
            print(
                f"{name[a]:7} {name[f]:5}  {scale:.2f}   "
                f"[{weight[0, 0]:.2f}, {weight[0, 1]:.2f}]   {mse:.8f}"
            )

        se, le = results[False, False]
        sa, la = results[True, True]
        assert se != sa
        assert se == results[False, True][0] and sa == results[True, False][0]
        assert (le > 9 * la) if b > 0 else (la > 9 * le)

        # Move only the first weight by one float32 step in either direction.
        for toward in (0.0, 1.0):
            control = w.clone()
            control[0, 0] = torch.nextafter(w[0, 0], torch.tensor(toward))
            even = fit(x, control)
            away = fit(x, control, True, True)
            torch.testing.assert_close(even, away, atol=0, rtol=0)
        print("Adjacent float32 controls agree.")


if __name__ == "__main__":
    main()
