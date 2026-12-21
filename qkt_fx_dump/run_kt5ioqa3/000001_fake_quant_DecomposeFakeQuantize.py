class GraphModule(torch.nn.Module):
    def forward(self, p_embedding_weight: "f32[4, 3]", p_qproj_weight: "f32[2, 3]", p_kproj_weight: "f32[2, 3]", b_weight_scales: "f32[2]", b_weight_zero_points: "i32[2]", ids: "i32[1, 3]"):
       
        quantize_per_tensor_default = torch.ops.quantized_decomposed.quantize_per_tensor.default(p_embedding_weight, 0.25, 3, 0, 255, dtype = torch.uint8);  p_embedding_weight = None

       
        dequantize_per_tensor_default: "f32[4, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default = None

       
        embedding: "f32[1, 3, 3]" = torch.ops.aten.embedding.default(dequantize_per_tensor_default, ids);  dequantize_per_tensor_default = ids = None

       
        quantize_per_tensor_default_1 = torch.ops.quantized_decomposed.quantize_per_tensor.default(embedding, 0.25, 3, 0, 255, dtype = torch.uint8);  embedding = None

       
        dequantize_per_tensor_default_1: "f32[1, 3, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default_1, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default_1 = None

       
        quantize_per_channel_default = torch.ops.quantized_decomposed.quantize_per_channel.default(p_qproj_weight, b_weight_scales, b_weight_zero_points, 0, 0, 255, dtype = torch.uint8);  p_qproj_weight = None

       
        dequantize_per_channel_default: "f32[2, 3]" = torch.ops.quantized_decomposed.dequantize_per_channel.default(quantize_per_channel_default, b_weight_scales, b_weight_zero_points, 0, 0, 255, dtype = torch.uint8);  quantize_per_channel_default = None

       
        linear: "f32[1, 3, 2]" = torch.ops.aten.linear.default(dequantize_per_tensor_default_1, dequantize_per_channel_default);  dequantize_per_channel_default = None

       
        quantize_per_tensor_default_2 = torch.ops.quantized_decomposed.quantize_per_tensor.default(linear, 0.25, 3, 0, 255, dtype = torch.uint8);  linear = None

       
        dequantize_per_tensor_default_2: "f32[1, 3, 2]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default_2, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default_2 = None

       
        quantize_per_channel_default_1 = torch.ops.quantized_decomposed.quantize_per_channel.default(p_kproj_weight, b_weight_scales, b_weight_zero_points, 0, 0, 255, dtype = torch.uint8);  p_kproj_weight = None

       
        dequantize_per_channel_default_1: "f32[2, 3]" = torch.ops.quantized_decomposed.dequantize_per_channel.default(quantize_per_channel_default_1, b_weight_scales, b_weight_zero_points, 0, 0, 255, dtype = torch.uint8);  quantize_per_channel_default_1 = b_weight_scales = b_weight_zero_points = None

       
        linear_1: "f32[1, 3, 2]" = torch.ops.aten.linear.default(dequantize_per_tensor_default_1, dequantize_per_channel_default_1);  dequantize_per_tensor_default_1 = dequantize_per_channel_default_1 = None

       
        quantize_per_tensor_default_3 = torch.ops.quantized_decomposed.quantize_per_tensor.default(linear_1, 0.25, 3, 0, 255, dtype = torch.uint8);  linear_1 = None

       
        dequantize_per_tensor_default_3: "f32[1, 3, 2]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default_3, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default_3 = None

       
        transpose: "f32[1, 2, 3]" = torch.ops.aten.transpose.int(dequantize_per_tensor_default_3, -2, -1);  dequantize_per_tensor_default_3 = None

       
        matmul: "f32[1, 3, 3]" = torch.ops.aten.matmul.default(dequantize_per_tensor_default_2, transpose);  dequantize_per_tensor_default_2 = transpose = None

       
        quantize_per_tensor_default_4 = torch.ops.quantized_decomposed.quantize_per_tensor.default(matmul, 0.25, 3, 0, 255, dtype = torch.uint8);  matmul = None

       
        dequantize_per_tensor_default_4: "f32[1, 3, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(quantize_per_tensor_default_4, 0.25, 3, 0, 255, dtype = torch.uint8);  quantize_per_tensor_default_4 = None
        return (dequantize_per_tensor_default_4,)
