"""Compare GPTQ calibrations on one fixed set of Circle activations."""

import tico
import torch
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization.algorithm.gptq.quantizer import GPTQQuantizer
from tico.quantization.config.gptq import GPTQConfig


class Activation(torch.nn.Module):
    def forward(self, x):
        # All inputs are exact on the first grid. Only 0.25 is a tie on the second.
        x = torch.fake_quantize_per_tensor_affine(x, 0.25, 128, 0, 255)
        return torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)


@torch.no_grad()
def main():
    x = torch.tensor([[0.25, 0.5], [0.5, 0.0]])
    activation = Activation().eval()
    runtime = CircleReferenceRuntime(tico.convert(activation, (x,)).circle_binary)
    result = runtime.run((x.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE)
    circle = torch.from_numpy(result.outputs[0])

    weight = torch.tensor([[3.75, 15.0]])
    target = circle @ weight.T
    mse = {}
    for source, calibration in (("PyTorch", activation(x)), ("Circle", circle)):
        layer = torch.nn.Linear(2, 1, bias=False)
        layer.weight.copy_(weight)
        config = GPTQConfig(
            weight_bits=4, mse="mse_for_gptq", actorder=False, show_progress=False
        )
        gptq = GPTQQuantizer(config)
        gptq.prepare(layer)
        layer(calibration)
        gptq.convert(layer)

        mse[source] = (layer(circle) - target).square().mean().item()
        scale = layer.quantizers[""].scale.item()
        print(
            f"Calibration={source}, scale={scale:.2f}, MSE on Circle inputs={mse[source]:.8f}"
        )

    assert mse["PyTorch"] <= mse["Circle"], "Higher error after PyTorch calibration"


if __name__ == "__main__":
    main()
