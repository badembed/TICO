class GraphModule(torch.nn.Module):
    def forward(self, b_weight_scales: "f32[2]", b_weight_zero_points: "i32[2]", _prop_tensor_constant0: "u8[2, 3]", _prop_tensor_constant1: "u8[2, 3]", _prop_tensor_constant2: "u8[4, 3]", ids: "i32[1, 3]"):
       
        dequantize_per_tensor: "f32[4, 3]" = torch.ops.quantized_decomposed.dequantize_per_tensor.default(_prop_tensor_constant2, 0.25, 3, 0, 255, torch.uint8);  _prop_tensor_constant2 = None

        # _quantization_parameters_: QuantParam(scale=[0.25], zero_point=[3], quantized_dimension=None, min=None, max=None, dtype='uint8')
        embedding: "f32[1, 3, 3]" = torch.ops.aten.embedding.default(dequantize_per_tensor, ids);  dequantize_per_tensor = ids = None

       
        dequantize_per_channel: "f32[2, 3]" = torch.ops.quantized_decomposed.dequantize_per_channel.default(_prop_tensor_constant1, b_weight_scales, b_weight_zero_points, 0, 0, 255, torch.uint8);  _prop_tensor_constant1 = None

        # _quantization_parameters_: QuantParam(scale=[0.25], zero_point=[3], quantized_dimension=None, min=None, max=None, dtype='uint8')
        linear: "f32[1, 3, 2]" = torch.ops.aten.linear.default(embedding, dequantize_per_channel);  dequantize_per_channel = None

       
        dequantize_per_channel_1: "f32[2, 3]" = torch.ops.quantized_decomposed.dequantize_per_channel.default(_prop_tensor_constant0, b_weight_scales, b_weight_zero_points, 0, 0, 255, torch.uint8);  _prop_tensor_constant0 = b_weight_scales = b_weight_zero_points = None

        # _quantization_parameters_: QuantParam(scale=[0.25], zero_point=[3], quantized_dimension=None, min=None, max=None, dtype='uint8')
        linear_1: "f32[1, 3, 2]" = torch.ops.aten.linear.default(embedding, dequantize_per_channel_1);  embedding = dequantize_per_channel_1 = None

       
        permute: "f32[1, 2, 3]" = torch.ops.aten.permute.default(linear_1, [0, 2, 1]);  linear_1 = None

        # _quantization_parameters_: QuantParam(scale=[0.25], zero_point=[3], quantized_dimension=None, min=None, max=None, dtype='uint8')
        bmm: "f32[1, 3, 3]" = torch.ops.aten.bmm.default(linear, permute);  linear = permute = None
        return (bmm,)
