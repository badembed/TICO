class GraphModule(torch.nn.Module):
    def forward(self, p_embedding_weight: "f32[4, 3]", p_qproj_weight: "f32[2, 3]", p_kproj_weight: "f32[2, 3]", b_weight_scales: "f32[2]", b_weight_zero_points: "i32[2]", ids: "i32[1, 3]"):
        # No stacktrace found for following nodes
        quantize_per_tensor_default = torch.ops.quantized_decomposed.quantize_per_tensor.default(p_embedding_weight, 0.25, 3, 0, 255, dtype = torch.uint8);  p_embedding_weight = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_default: "f32[4, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:60 in forward, code: x = fake_quantize_u8(F.embedding(ids, table))
        embedding: "f32[1, 3, 3]" = torch.ops.aten.embedding.default(dequantize_per_tensor_default, ids);  dequantize_per_tensor_default = ids = None

        # No stacktrace found for following nodes
        quantize_per_tensor_default_1 = torch.ops.quantized_decomposed.quantize_per_tensor.default(embedding, 0.25, 3, 0, 255, dtype = torch.uint8);  embedding = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_default_1: "f32[1, 3, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default_1, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default_1 = None

        # No stacktrace found for following nodes
        quantize_per_channel_default = torch.ops.quantized_decomposed.quantize_per_channel.default(p_qproj_weight, b_weight_scales, b_weight_zero_points, 0, 0, 255, dtype = torch.uint8);  p_qproj_weight = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:53 in project, code: weight = torch.fake_quantize_per_channel_affine(
        dequantize_per_channel_default: "f32[2, 3]" = torch.ops.quantized_decomposed.dequantize_per_channel.default(quantize_per_channel_default, b_weight_scales, b_weight_zero_points, 0, 0, 255, dtype = torch.uint8);  quantize_per_channel_default = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:56 in project, code: return fake_quantize_u8(F.linear(x, weight))
        linear: "f32[1, 3, 2]" = torch.ops.aten.linear.default(dequantize_per_tensor_default_1, dequantize_per_channel_default);  dequantize_per_channel_default = None

        # No stacktrace found for following nodes
        quantize_per_tensor_default_2 = torch.ops.quantized_decomposed.quantize_per_tensor.default(linear, 0.25, 3, 0, 255, dtype = torch.uint8);  linear = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_default_2: "f32[1, 3, 2]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default_2, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default_2 = None

        # No stacktrace found for following nodes
        quantize_per_channel_default_1 = torch.ops.quantized_decomposed.quantize_per_channel.default(p_kproj_weight, b_weight_scales, b_weight_zero_points, 0, 0, 255, dtype = torch.uint8);  p_kproj_weight = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:53 in project, code: weight = torch.fake_quantize_per_channel_affine(
        dequantize_per_channel_default_1: "f32[2, 3]" = torch.ops.quantized_decomposed.dequantize_per_channel.default(quantize_per_channel_default_1, b_weight_scales, b_weight_zero_points, 0, 0, 255, dtype = torch.uint8);  quantize_per_channel_default_1 = b_weight_scales = b_weight_zero_points = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:56 in project, code: return fake_quantize_u8(F.linear(x, weight))
        linear_1: "f32[1, 3, 2]" = torch.ops.aten.linear.default(dequantize_per_tensor_default_1, dequantize_per_channel_default_1);  dequantize_per_tensor_default_1 = dequantize_per_channel_default_1 = None

        # No stacktrace found for following nodes
        quantize_per_tensor_default_3 = torch.ops.quantized_decomposed.quantize_per_tensor.default(linear_1, 0.25, 3, 0, 255, dtype = torch.uint8);  linear_1 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_default_3: "f32[1, 3, 2]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default_3, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default_3 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:63 in forward, code: kt = k.transpose(-2, -1)
        transpose: "f32[1, 2, 3]" = torch.ops.aten.transpose.int(dequantize_per_tensor_default_3, -2, -1);  dequantize_per_tensor_default_3 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:64 in forward, code: scores = q @ kt
        matmul: "f32[1, 3, 3]" = torch.ops.aten.matmul.default(dequantize_per_tensor_default_2, transpose);  dequantize_per_tensor_default_2 = transpose = None

        # No stacktrace found for following nodes
        quantize_per_tensor_default_4 = torch.ops.quantized_decomposed.quantize_per_tensor.default(matmul, 0.25, 3, 0, 255, dtype = torch.uint8);  matmul = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        dequantize_per_tensor_default_4: "f32[1, 3, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default_4, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default_4 = None
        return (dequantize_per_tensor_default_4,)
