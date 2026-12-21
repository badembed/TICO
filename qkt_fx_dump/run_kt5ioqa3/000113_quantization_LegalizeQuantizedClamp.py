class GraphModule(torch.nn.Module):
    def forward(self, b_weight_scales: "f32[2]", b_weight_zero_points: "i32[2]", _prop_tensor_constant0: "u8[2, 3]", _prop_tensor_constant1: "u8[2, 3]", _prop_tensor_constant2: "u8[4, 3]", ids: "i32[1, 3]"):
        # _quantization_parameters_: QuantParam(scale=[0.25], zero_point=[3], quantized_dimension=None, min=None, max=None, dtype='uint8')
        embedding: "f32[1, 3, 3]" = torch.ops.aten.embedding.default(_prop_tensor_constant2, ids);  _prop_tensor_constant2 = ids = None

        # _quantization_parameters_: QuantParam(scale=[0.25], zero_point=[3], quantized_dimension=None, min=None, max=None, dtype='uint8')
        linear: "f32[1, 3, 2]" = torch.ops.aten.linear.default(embedding, _prop_tensor_constant1);  _prop_tensor_constant1 = None
        linear_1: "f32[1, 3, 2]" = torch.ops.aten.linear.default(embedding, _prop_tensor_constant0);  embedding = _prop_tensor_constant0 = None

        # _quantization_parameters_: QuantParam(scale=[0.25], zero_point=[3], quantized_dimension=None, min=None, max=None, dtype='uint8')
        permute: "f32[1, 2, 3]" = torch.ops.aten.permute.default(linear_1, [0, 2, 1]);  linear_1 = None

        # _quantization_parameters_: QuantParam(scale=[0.25], zero_point=[3], quantized_dimension=None, min=None, max=None, dtype='uint8')
        bmm: "f32[1, 3, 3]" = torch.ops.aten.bmm.default(linear, permute);  linear = permute = None
        return (bmm,)
