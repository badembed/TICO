class GraphModule(torch.nn.Module):
    def forward(self, p_embedding_weight: "f32[4, 3]", p_qproj_weight: "f32[2, 3]", p_kproj_weight: "f32[2, 3]", b_weight_scales: "f32[2]", b_weight_zero_points: "i32[2]", ids: "i32[1, 3]"):
       
        fake_quantize_per_tensor_affine: "f32[4, 3]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(p_embedding_weight, 0.25, 3, 0, 255);  p_embedding_weight = None

       
        embedding: "f32[1, 3, 3]" = torch.ops.aten.embedding.default(fake_quantize_per_tensor_affine, ids);  fake_quantize_per_tensor_affine = ids = None

       
        fake_quantize_per_tensor_affine_1: "f32[1, 3, 3]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(embedding, 0.25, 3, 0, 255);  embedding = None

       
        fake_quantize_per_channel_affine: "f32[2, 3]" = torch.ops.aten.fake_quantize_per_channel_affine.default(p_qproj_weight, b_weight_scales, b_weight_zero_points, 0, 0, 255);  p_qproj_weight = None

       
        linear: "f32[1, 3, 2]" = torch.ops.aten.linear.default(fake_quantize_per_tensor_affine_1, fake_quantize_per_channel_affine);  fake_quantize_per_channel_affine = None

       
        fake_quantize_per_tensor_affine_2: "f32[1, 3, 2]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(linear, 0.25, 3, 0, 255);  linear = None

       
        fake_quantize_per_channel_affine_1: "f32[2, 3]" = torch.ops.aten.fake_quantize_per_channel_affine.default(p_kproj_weight, b_weight_scales, b_weight_zero_points, 0, 0, 255);  p_kproj_weight = b_weight_scales = b_weight_zero_points = None

       
        linear_1: "f32[1, 3, 2]" = torch.ops.aten.linear.default(fake_quantize_per_tensor_affine_1, fake_quantize_per_channel_affine_1);  fake_quantize_per_tensor_affine_1 = fake_quantize_per_channel_affine_1 = None

       
        fake_quantize_per_tensor_affine_3: "f32[1, 3, 2]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(linear_1, 0.25, 3, 0, 255);  linear_1 = None

       
        transpose: "f32[1, 2, 3]" = torch.ops.aten.transpose.int(fake_quantize_per_tensor_affine_3, -2, -1);  fake_quantize_per_tensor_affine_3 = None

       
        matmul: "f32[1, 3, 3]" = torch.ops.aten.matmul.default(fake_quantize_per_tensor_affine_2, transpose);  fake_quantize_per_tensor_affine_2 = transpose = None

       
        fake_quantize_per_tensor_affine_4: "f32[1, 3, 3]" = torch.ops.aten.fake_quantize_per_tensor_affine.default(matmul, 0.25, 3, 0, 255);  matmul = None
        return (fake_quantize_per_tensor_affine_4,)
