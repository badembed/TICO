import torch
import tico
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode


class Model(torch.nn.Module):
    def forward(self, x):
        x = torch.fake_quantize_per_tensor_affine(x, 0.25, 128, 0, 255)
        return torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)


x = torch.tensor([0.25])
model = Model().eval()

eager = model(x).item()

runtime = CircleReferenceRuntime(tico.convert(model, (x,)).circle_binary)
circle = runtime.run([x], mode=ExecutionMode.FAKE_QUANTIZE).outputs[0].item()

print(f"{eager=}, {circle=}")
assert eager == circle
