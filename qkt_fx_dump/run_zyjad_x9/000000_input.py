class GraphModule(torch.nn.Module):
    def forward(self, p_embedding_weight: "f32[4, 3]", p_qproj_weight: "f32[2, 3]", p_kproj_weight: "f32[2, 3]", b_weight_scales: "f32[2]", b_weight_zero_points: "i32[2]", ids: "i32[1, 3]"):
        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        fake_quantize_per_tensor_affine: "f32[4, 3]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(p_embedding_weight, 0.25, 3, 0, 255);  p_embedding_weight = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:60 in forward, code: x = fake_quantize_u8(F.embedding(ids, table))
        embedding: "f32[1, 3, 3]" = torch.ops.aten.embedding.default(fake_quantize_per_tensor_affine, ids);  fake_quantize_per_tensor_affine = ids = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        fake_quantize_per_tensor_affine_1: "f32[1, 3, 3]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(embedding, 0.25, 3, 0, 255);  embedding = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:53 in project, code: weight = torch.fake_quantize_per_channel_affine(
        fake_quantize_per_channel_affine: "f32[2, 3]" = torch.ops.aten.fake_quantize_per_channel_affine.default(p_qproj_weight, b_weight_scales, b_weight_zero_points, 0, 0, 255);  p_qproj_weight = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:56 in project, code: return fake_quantize_u8(F.linear(x, weight))
        linear: "f32[1, 3, 2]" = torch.ops.aten.linear.default(fake_quantize_per_tensor_affine_1, fake_quantize_per_channel_affine);  fake_quantize_per_channel_affine = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        fake_quantize_per_tensor_affine_2: "f32[1, 3, 2]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(linear, 0.25, 3, 0, 255);  linear = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:53 in project, code: weight = torch.fake_quantize_per_channel_affine(
        fake_quantize_per_channel_affine_1: "f32[2, 3]" = torch.ops.aten.fake_quantize_per_channel_affine.default(p_kproj_weight, b_weight_scales, b_weight_zero_points, 0, 0, 255);  p_kproj_weight = b_weight_scales = b_weight_zero_points = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:56 in project, code: return fake_quantize_u8(F.linear(x, weight))
        linear_1: "f32[1, 3, 2]" = torch.ops.aten.linear.default(fake_quantize_per_tensor_affine_1, fake_quantize_per_channel_affine_1);  fake_quantize_per_tensor_affine_1 = fake_quantize_per_channel_affine_1 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        fake_quantize_per_tensor_affine_3: "f32[1, 3, 2]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(linear_1, 0.25, 3, 0, 255);  linear_1 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:63 in forward, code: kt = k.transpose(-2, -1)
        transpose: "f32[1, 2, 3]" = torch.ops.aten.transpose.int(fake_quantize_per_tensor_affine_3, -2, -1);  fake_quantize_per_tensor_affine_3 = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:64 in forward, code: scores = q @ kt
        matmul: "f32[1, 3, 3]" = torch.ops.aten.matmul.default(fake_quantize_per_tensor_affine_2, transpose);  fake_quantize_per_tensor_affine_2 = transpose = None

        # File: /Users/alexantonov/sources/TICO/TICO/examples/quantized_qkt_fx_dump.py:30 in fake_quantize_u8, code: return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
        fake_quantize_per_tensor_affine_4: "f32[1, 3, 3]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(matmul, 0.25, 3, 0, 255);  matmul = None
        return (fake_quantize_per_tensor_affine_4,)
