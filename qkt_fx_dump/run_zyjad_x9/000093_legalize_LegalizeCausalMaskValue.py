class GraphModule(torch.nn.Module):
    def forward(self, b_weight_scales: "f32[2]", b_weight_zero_points: "i32[2]", _prop_tensor_constant0: "u8[2, 3]", _prop_tensor_constant1: "u8[2, 3]", _prop_tensor_constant2: "u8[4, 3]", ids: "i32[1, 3]"):
        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor: "f32[4, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(_prop_tensor_constant2, 0.25, 3, 0, 255, torch.uint8);  _prop_tensor_constant2 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:60 in forward, code: x = fake_quantize_u8(F.embedding(ids, table))
        embedding: "f32[1, 3, 3]" = torch.ops.aten.embedding.default(dequantize_per_tensor, ids);  dequantize_per_tensor = ids = None

        # No stacktrace found for following nodes
        quantize_per_tensor_1: "u8[1, 3, 3]" = torch.ops.quantized_decomposed.quantize_per_tensor.default(embedding, 0.25, 3, 0, 255, torch.uint8);  embedding = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_1: "f32[1, 3, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_1, 0.25, 3, 0, 255, torch.uint8);  quantize_per_tensor_1 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:53 in project, code: weight = torch.fake_quantize_per_channel_affine(
        dequantize_per_channel: "f32[2, 3]" = torch.ops.quantized_decomposed.dequantize_per_channel.default(_prop_tensor_constant1, b_weight_scales, b_weight_zero_points, 0, 0, 255, torch.uint8);  _prop_tensor_constant1 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:56 in project, code: return fake_quantize_u8(F.linear(x, weight))
        linear: "f32[1, 3, 2]" = torch.ops.aten.linear.default(dequantize_per_tensor_1, dequantize_per_channel);  dequantize_per_channel = None

        # No stacktrace found for following nodes
        quantize_per_tensor_2: "u8[1, 3, 2]" = torch.ops.quantized_decomposed.quantize_per_tensor.default(linear, 0.25, 3, 0, 255, torch.uint8);  linear = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_2: "f32[1, 3, 2]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_2, 0.25, 3, 0, 255, torch.uint8);  quantize_per_tensor_2 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:53 in project, code: weight = torch.fake_quantize_per_channel_affine(
        dequantize_per_channel_1: "f32[2, 3]" = torch.ops.quantized_decomposed.dequantize_per_channel.default(_prop_tensor_constant0, b_weight_scales, b_weight_zero_points, 0, 0, 255, torch.uint8);  _prop_tensor_constant0 = b_weight_scales = b_weight_zero_points = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:56 in project, code: return fake_quantize_u8(F.linear(x, weight))
        linear_1: "f32[1, 3, 2]" = torch.ops.aten.linear.default(dequantize_per_tensor_1, dequantize_per_channel_1);  dequantize_per_tensor_1 = dequantize_per_channel_1 = None

        # No stacktrace found for following nodes
        quantize_per_tensor_3: "u8[1, 3, 2]" = torch.ops.quantized_decomposed.quantize_per_tensor.default(linear_1, 0.25, 3, 0, 255, torch.uint8);  linear_1 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_3: "f32[1, 3, 2]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_3, 0.25, 3, 0, 255, torch.uint8);  quantize_per_tensor_3 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:63 in forward, code: kt = k.transpose(-2, -1)
        permute: "f32[1, 2, 3]" = torch.ops.aten.permute.default(dequantize_per_tensor_3, [0, 2, 1]);  dequantize_per_tensor_3 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:64 in forward, code: scores = q @ kt
        bmm: "f32[1, 3, 3]" = torch.ops.aten.bmm.default(dequantize_per_tensor_2, permute);  dequantize_per_tensor_2 = permute = None

        # No stacktrace found for following nodes
        quantize_per_tensor_4: "u8[1, 3, 3]" = torch.ops.quantized_decomposed.quantize_per_tensor.default(bmm, 0.25, 3, 0, 255, torch.uint8);  bmm = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_4: "f32[1, 3, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_4, 0.25, 3, 0, 255, torch.uint8);  quantize_per_tensor_4 = None
        return (dequantize_per_tensor_4,)
