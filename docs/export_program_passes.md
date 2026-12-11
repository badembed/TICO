# ExportedProgram pass reference

`tico.convert()` exports a PyTorch module and prepares its `ExportedProgram`
before Circle serialization. This reference describes each pass in
[`_prepare_exported_program()`](../tico/utils/convert.py) in registration order,
including the passes returned by helper functions. See [System Design](design.md#5-conversion-pipeline)
for phase boundaries and graph invariants.

The default [`PassManager`](../tico/utils/passes.py) strategy is `RESTART`.
When a pass reports a modification, its manager starts again from the first
pass in that group. A pass can run without finding a matching pattern.

Each **Why** subsection works through a particular value, shape, or graph.
Each **Example** subsection shows the local FX rewrite in Python-like
pseudocode. Names such as `cast` and `requantize` stand for graph operations.
The examples omit matching guards and unrelated graph edges.

## 1. Fake-quantization decomposition

### `DecomposeFakeQuantize`

Replaces supported affine per-tensor, affine per-channel, and MX fake-quantization
operators with explicit quantize/dequantize pairs (Q/DQ).

#### Why

Follow a model input that is fake-quantized to UINT8 before a reshape.

```text
PyTorch input                   [0.26, 1.10] as float32
Q with scale 0.25, zero point 3  [4, 7] as uint8 codes
DQ for PyTorch reshape          [(4-3)*0.25, (7-3)*0.25] = [0.25, 1.00]
After FoldQuantOps              Input metadata is UINT8, scale 0.25, zero point 3
Circle runtime                  Feed codes [4, 7]; RESHAPE returns [[4], [7]]
```

Fake quantization exposes rounded floating-point values to the next PyTorch operator.
The Q/DQ pair makes the integer codes and their grid explicit in FX. For the example
above, `FoldQuantOps` transfers the affine per-tensor grid to the input metadata and
`PropagateQParamForward` gives the reshape the same grid.
It also folds eligible MX activation pairs. A per-channel dequantizer on stored weights
is handled by `RemoveWeightDequantOp`. A separate Q can survive folding when it changes
the grid. [Fake-quant decomposition](../tico/passes/decompose_fake_quantize.py) ·
[Q/DQ folding](../tico/quantization/passes/fold_quant_ops.py)

#### Example

```python
# Before
y = fake_quantize_per_tensor_affine(x, 0.25, 3, 0, 255)
out = reshape(y, [2, 1])

# After DecomposeFakeQuantize
q = quantize_per_tensor(x, 0.25, 3, 0, 255, dtype=uint8)
y = dequantize_per_tensor(q, 0.25, 3, 0, 255, dtype=uint8)
out = reshape(y, [2, 1])

# Later, after FoldQuantOps handles this matching pair
x.meta[QPARAM_KEY] = QuantParam(
    dtype="uint8",
    scale=[0.25],
    zero_point=[3],
)
out = reshape(x, [2, 1])
```

### `DecomposeFakeQuantizeTensorQParams`

Lowers fake quantization with tensor-valued scale and zero point to Q/DQ when the
qparams can be resolved to constants. A disabled cachemask site passes through the
input values and produces an all-true mask.

#### Why

The same observer-backed site must behave differently when its constant enable flag
changes.

```text
input: [0.26] as float32, scale tensor = 0.25, zero-point tensor = 3
flag = 0: output [0.26], mask [True], no quantization grid from this site
flag = 1: Q produces code 4; DQ presents [0.25] to the next float operator
```

Observer-backed models can encode the enable flag and qparams as tensors, while the
affine Q/DQ form used by later passes takes scalar qparams. Resolving those inputs at
export lets `FoldQuantOps` use the same path as ordinary fake quantization. A disabled
site must preserve floating-point values and the all-true mask, because inserting Q/DQ
there would introduce rounding that PyTorch skipped.

#### Example

```python
# Before
(y, mask) = fake_quant_cachemask(
    x, tensor(0.25), tensor(3), tensor(0), 0, 255
)

# After, when the constant enable tensor is zero
y = clone(x)
mask = full_like(x, True, dtype=bool)

# After, for the same site with an enable tensor of one and no live mask
q = quantize_per_tensor(x, 0.25, 3, 0, 255, dtype=uint8)
y = dequantize_per_tensor(q, 0.25, 3, 0, 255, dtype=uint8)
```

TICO then calls PyTorch's `ExportedProgram.run_decompositions()`. It preserves
selected operations, including convolutions and `linear`, for specialized
lowering or serialization. [PyTorch decomposition](design.md#53-pytorch-decomposition)

## 2. FX graph legalization and optimization

### `FillMetaVal`

Fills missing `meta["val"]` entries so later passes can inspect shapes and dtypes.

#### Why

A serializer needs metadata even if a new node already has a valid operator and inputs.

```text
node uses add on two float32 tensors of shape [2, 4]
without meta["val"]: the legalizer cannot read its result shape or dtype
with meta["val"]: the resulting Circle tensor can be emitted as FLOAT32 [2, 4]
```

Many rewrite guards infer shape and dtype from `meta["val"]`. Circle tensor
construction reads the same metadata for tensor type, shape, and shape signature.
Filling it here lets the main legalizer make those decisions for newly introduced nodes.

#### Example

```python
# Before
# A call_function node arrives without value metadata.
"val" not in node.meta

# After
if node.op == "call_function" and "val" not in node.meta:
    set_new_meta_val(node)
```

### `ExtractDtypeKwargsPass`

Extracts an operator's `dtype` argument when a registered handler can preserve its
semantics. The built-in registry is empty.

#### Why

Moving a dtype argument across an operation can change when a value is rounded.

```text
full_like(int32_tensor, 0.5, dtype=float32)  gives [0.5, ...]
full_like(int32_tensor, 0.5).to(float32)     gives [0.0, ...]
The registry needs an operator-specific proof before applying this pattern.
```

A registered handler lets the serializer represent an operator's dtype request as a
separate cast when the result is equivalent. That equivalence depends on the operator.
For example, `full_like(x_int, 0.5, dtype=float32)` must create `0.5` in float32,
because filling an integer tensor first would produce `0`. The default pipeline has no
registered handlers, so this pass does no work by default.

#### Example

```python
# Before
registered_op(x, dtype=T)

# After
_to_copy(registered_op(x), dtype=T)
```

### `RemoveNop`

Bypasses supported no-op nodes such as `alias`, `detach`, `view_of`, and eligible
`clone` calls.

#### Why

An apparently irrelevant node can hide the relationship another pass is looking for.

```text
reshape_1 → detach → reshape_2   # The reshapes are not adjacent.
reshape_1 → reshape_2            # Pattern 4 can now check whether they fuse.
```

The matched nodes do not contribute distinct values to the functional Circle graph.
Bypassing them gives downstream pattern matchers the original producer directly. For
example, a `detach` between two otherwise adjacent operations can hide the pattern from
a later rewrite.

#### Example

```python
# Before
y = add(detach(x), z)

# After
y = add(x, z)
```

### `LowerCopy`

Replaces `aten.copy` with its source, adding a cast and broadcast as needed to match
the destination dtype and shape.

#### Why

The source alone can have the wrong shape and dtype for the consumers of the copy.

```text
destination: float32 [2, 3]; source: scalar int32 7
forwarding src gives an int32 scalar
casting and broadcasting gives [[7.0, 7.0, 7.0], [7.0, 7.0, 7.0]] as float32
```

The functional result of ATen `copy` depends on the destination tensor's dtype and
shape. Making both requirements explicit lets Circle use ordinary cast and broadcast
operations and preserves cases such as copying an integer scalar into a floating-point
tensor.

#### Example

```python
# Before
copy(dst, src)

# After
expand(_to_copy(src, dtype=dst.dtype), dst.shape)
```

### `ConvertGatherToGatherNd`

Builds full coordinates from the per-axis indices of `aten.gather` and lowers it to
`GATHER_ND`.

#### Why

Gather uses the output position to supply the axes absent from its index tensor.

```text
x = [[10, 11, 12], [20, 21, 22]]
gather along dim=1 with j = [[2], [0]]
Circle coordinates = [[[0, 2]], [[1, 0]]]
Both read [[12], [20]].
```

PyTorch `gather` supplies an index only for the selected axis. Circle `GATHER_ND`
expects coordinate tuples. For `dim=1` on a matrix, an index entry supplies the column
while its output position supplies the row. Constructing both coordinates preserves each
element selection.

#### Example

```python
# Before
y = gather(x, dim=1, index=j)

# After
# For a 2D input, each output location reads x[row, j[row, column]].
rows = arange(j.shape[0])[:, None].expand_as(j)
coordinates = stack([rows, j], dim=-1)
y = gather_nd(x, coordinates)
```

### `LowerMultiIndexToGatherNd`

Broadcasts and stacks multiple leading advanced-index tensors into coordinate tuples
for `GATHER_ND`.

#### Why

Broadcasted index tensors can describe a grid of selections rather than a single list.

```text
x = [[0, 1, 2], [10, 11, 12], [20, 21, 22]]
rows = [[0], [2]], columns = [[1, 2]]
coordinate grid = [[(0, 1), (0, 2)], [(2, 1), (2, 2)]]
selected values = [[1, 2], [21, 22]]
```

Advanced indexing can pair multiple index tensors after broadcasting them. For example,
indices with shapes `[M, 1]` and `[1, N]` specify an `M × N` grid of coordinate pairs.
Stacking the broadcast indices along the final axis gives the `GATHER_ND` serializer one
coordinate tuple per output position.

#### Example

```python
# Before
y = x[i, j]

# After
# i and j may have different, broadcastable shapes.
rows, columns = broadcast_tensors(i, j)
coordinates = stack([rows, columns], dim=-1)
y = gather_nd(x, coordinates)
```

### `ConvertSymSizeToCircleShape`

Replaces `sym_size` with a Circle `SHAPE` operation and a slice selecting the
requested dimension.

#### Why

A runtime batch size can differ from the example used to export the model.

```text
example tensor [2, 4] → SHAPE = [2, 4] → slice [0:1] = [2]
later tensor   [5, 4] → SHAPE = [5, 4] → slice [0:1] = [5]
baking the export-time value 2 into the graph would fail to describe the second input
```

A symbolic dimension can differ from the size of the example tensor used during export.
A serialized `SHAPE` operation reads the actual input shape at runtime, so consumers of
the selected dimension can handle the supported runtime sizes.

#### Example

```python
# Before
sym_size(x, 1)

# After
shape(x)[1:2]
```

### `ConvertLayoutOpToReshape`

Rewrites eligible `view`, `squeeze`, and `unsqueeze` nodes as `reshape`, using `-1`
for an inferred dimension where possible.

#### Why

Consecutive shape-only operations become visible to the same family of fusion passes.

```text
input [2, 3] → unsqueeze(0) → view(6)
after normalization: [2, 3] → reshape(1, 2, 3) → reshape(6)
the static reshape fusion can replace the pair with reshape(6)
```

Several PyTorch operators express shape-only changes. A shared `reshape` representation
gives Circle one lowering path and makes the transformations visible to later reshape
fusion and elimination passes. Using an inferable `-1` can preserve a dynamic dimension
through that path.

#### Example

```python
# Before
unsqueeze(x, 0)  # x has shape (B, 4)

# After
reshape(x, [1, -1, 4])
```

### `RestoreLinear`

Reconstructs `linear` from `mm` or `addmm` with a transposed rank-two weight. The
`addmm` form requires unit `alpha` and `beta`.

#### Why

A restored Linear exposes the weight and bias roles to downstream code.

```text
x has shape [2, 4], w has shape [3, 4], bias has shape [3]
addmm(bias, x, w.T) → linear(x, w, bias) → Circle FULLY_CONNECTED
The output is [2, 3]. QuantizeBias can now find the three output-channel weights and biases.
```

Decomposition can hide a fully connected layer behind `mm` and a weight transpose.
Restoring the operator gives the serializer a `FULLY_CONNECTED` node and gives
`QuantizeBias` the expected weight and bias operands. The coefficient guard leaves
scaled `addmm` expressions to `DecomposeAddmm`, which handles their arithmetic.

#### Example

```python
# Before
addmm(bias, x, w.T, alpha=1, beta=1)

# After
linear(x, w, bias)
```

### `ConvertToReLU6`

Replaces supported HardTanh and Clamp patterns for the interval `[0, 6]` with ReLU6 in
the original result dtype.

#### Why

Two Clamp operations can express the exact transfer function of one Circle activation.

```text
x = [-2.0, 2.0, 8.0]
clamp(min=0) → [0.0, 2.0, 8.0]; clamp(max=6) → [0.0, 2.0, 6.0]
One RELU6 emits [0.0, 2.0, 6.0] from x.
```

Circle has a dedicated `RELU6` operator. Recognizing the exact activation range lets the
serializer emit one activation in place of the equivalent Clamp sequence. The cast, when
needed, carries over PyTorch's promotion from the original Clamp expressions.

#### Example

```python
# Before
clamp(x, min=0, max=6)  # float input

# After
relu6(x)
```

### `DecomposeAddmm`

Decomposes `addmm` into matrix multiplication, scaling by `alpha` and `beta`, and
addition.

#### Why

A coefficient can change the result or suppress an operand entirely.

```text
a = [[2.0]], b = [[3.0]], bias = [5.0]
alpha=2, beta=3 → 2*6 + 3*5 = 27; plain Linear would produce 11.
alpha=1, beta=0 with NaN bias → 6; an ordinary multiply of NaN by 0 would propagate NaN.
```

Circle serialization can express the matrix product and elementwise arithmetic
separately. This covers scaled `addmm` cases that `RestoreLinear` cannot represent as a
plain fully connected layer. Handling zero coefficients explicitly means `beta=0` still
ignores the bias, even if it contains NaN.

#### Example

```python
# Before
addmm(bias, a, b, alpha=2, beta=3)

# After
2 * mm(a, b) + 3 * bias
```

### `DecomposeSliceScatter`

Replaces unit-step `slice_scatter` with concatenation of the retained prefix, the
replacement, and the retained suffix.

#### Why

The indices determine both the region replaced and the original values retained.

```text
x = [10, 20, 30, 40, 50], src = [7, 8], start = -3, end = -1
normalized interval: [2:4]
concat([10, 20], [7, 8], [50]) = [10, 20, 7, 8, 50]
```

The exporter can represent a contiguous slice update using `SLICE` and `CONCATENATION`.
That expresses the full out-of-place result with supported operators. Normalizing the
slice bounds is essential for negative or clipped indices, because those bounds
determine which input elements survive the update.

#### Example

```python
# Before
slice_scatter(x, src, dim=0, start=2, end=4)

# After
cat([x[:2], src, x[4:]], dim=0)
```

### `DecomposeGroupNorm`

Lowers the normalized output of native GroupNorm and LayerNorm into mean, variance,
normalization, and affine operations. Rejects graphs that consume the auxiliary
statistics.

#### Why

The decomposition can use plain reduction kernels for the normalized value.

```text
x has shape [1, 4, 1, 1] with channel values [1, 3, 10, 14], groups = 2
group means are [2, 12]; variances are [1, 4]
with unit weight and zero bias, the result approaches [-1, 1, -1, 1] for small epsilon
if a caller also returns the means, this lowering rejects the live statistics output
```

The normalized tensor can be computed with operators Circle already serializes,
including reductions, reciprocal square root, and elementwise arithmetic. Native ATen
forms also return statistics. This lowering only builds the normalized result and
rejects live uses of the other outputs to preserve the graph's output contract.

#### Example

```python
# Before
y = native_group_norm(x, weight, bias, groups, eps)[0]

# After
# x has shape [N, C, H, W]. Normalize across each group's elements.
grouped = x.reshape(N, groups, -1)
mean = grouped.mean(dim=-1, keepdim=True)
centered = grouped - mean
variance = (centered * centered).mean(dim=-1, keepdim=True)
normalized = (centered * rsqrt(variance + eps)).reshape(x.shape)
y = normalized * weight.reshape(1, C, 1, 1) + bias.reshape(1, C, 1, 1)
```

### `DecomposeBatchNorm`

Turns inference-mode BatchNorm into multiply and add using coefficients derived from
its fixed statistics and affine parameters.

#### Why

A fixed channel's normalization can be evaluated with precomputed coefficients.

```text
one channel: mean=3, variance+epsilon=4, weight=4, bias=5
W = 4 / 2 = 2; B = 5 - 3*2 = -1
for x=7, runtime computes 7*2 - 1 = 13 using only the two coefficients
```

In inference, the running mean and variance are fixed. The pass can compute channel-wise
scale and offset at export time and leave only a multiply and an add for the runtime.
The result preserves the effect of epsilon and the learned affine parameters.

#### Example

```python
# Before
y = batch_norm_eval(x, running_mean, running_var, weight, bias, eps)

# After
# Precompute the coefficients from the frozen statistics.
W = weight * rsqrt(running_var + eps)
B = bias - running_mean * W
y = x * W.reshape(1, C, 1, 1) + B.reshape(1, C, 1, 1)
```

### `DecomposeGroupedConv2d`

Slices the input, weight, and optional bias by group, runs the individual
convolutions, and concatenates their outputs. Targets grouped cases outside the
ordinary and depthwise paths.

#### Why

Each output-channel range depends on only one input-channel range.

```text
input [1, 4, H, W], weights [6, 2, 1, 1], groups = 2
conv2d(input channels 0..1, weight filters 0..2) → 3 output channels
conv2d(input channels 2..3, weight filters 3..5) → 3 output channels
concatenate along channels → [1, 6, H, W]
```

The layout legalizer and serializer have paths for regular and depthwise convolution.
Splitting other supported groups into ordinary convolutions reuses those paths.
Concatenating group outputs in order restores the expected output-channel order.

#### Example

```python
# Before
y = conv2d(x, w, bias, groups=2)

# After
# Split activations by input channel and weights/bias by output channel.
x0, x1 = chunk(x, 2, dim=1)
w0, w1 = chunk(w, 2, dim=0)
b0, b1 = chunk(bias, 2, dim=0)
y0 = conv2d(x0, w0, b0, groups=1)
y1 = conv2d(x1, w1, b1, groups=1)
y = cat([y0, y1], dim=1)
```

### `CastATenWhereArgType`

Aligns two buffer-backed value operands of `aten.where` to a common dtype
after checking the conversion.

#### Why

The SELECT_V2 operands need compatible storage types and the observed integer buffer
must survive the cast.

```text
mask = [True, False], float32 buffer = [0.5, 0.75], int32 buffer = [1, 2]
cast the integer buffer to float32 [1.0, 2.0] → output [0.5, 2.0]
an int32 buffer containing 16_777_217 is rejected by the float32 range check
```

The serializer emits `SELECT_V2`, whose value operands need a common element type. This
pass handles the pattern where both value branches are buffers, so it can inspect the
candidate buffer before casting and check that the output dtype is unchanged. A later
constant-folding pass can evaluate the inserted cast on that buffer.

#### Example

```python
# Before
x = buffer([0.5, 0.75], dtype=float32)
y = buffer([1, 2], dtype=int32)
out = where(mask, x, y)

# After
assert -2**24 <= y.min() and y.max() <= 2**24
y_float = _to_copy(y, dtype=float32)
out = where(mask, x, y_float)  # SELECT_V2 receives two float32 value inputs.
```

### `ConvertRepeatToExpandCopy`

Replaces `repeat` with `expand_copy` where the requested repetitions can be expressed
by broadcasting.

#### Why

Broadcasting a singleton and tiling a sequence produce different patterns.

```text
[7].repeat(3) → [7, 7, 7]; a size-one axis can expand to length 3.
[7, 8].repeat(3) → [7, 8, 7, 8, 7, 8]; broadcasting cannot tile that axis.
The pass uses expand_copy for the first pattern and leaves the second repeat.
```

Repeating an existing dimension of size one simply broadcasts its only value, so the
exporter can reuse the expansion path for those cases. Repeating a dimension with
multiple elements tiles a sequence of values and needs different handling. The guard
preserves that distinction and keeps unchanged symbolic dimensions dynamic.

#### Example

```python
# Before
repeat(x, [3, 1])  # x has shape (1, 4)

# After
expand_copy(x, [3, 4])
```

### `RemoveRedundantPermutePattern1`

Composes two consecutive eligible permutations and removes the pair when the resulting
permutation is the identity.

#### Why

Successive permutations can restore the original order regardless of the elements.

```text
shape [2, 3, 4] → permute(1, 0, 2) → shape [3, 2, 4]
permute(1, 0, 2) again → [2, 3, 4] in exactly the original element order
The combined permutation is (0, 1, 2); the consumers can use the original tensor.
```

Composing permutations replaces two tensor reorders with one. Inverse permutations
cancel entirely, which removes both potential runtime transposes. The pattern acts on
eligible chains so other consumers keep the layout they expect.

#### Example

```python
# Before
x.permute(1, 0, 2).permute(1, 0, 2)

# After
x
```

### `RemoveRedundantAssertionNodes`

Removes selected scalar, tensor metadata, and symbolic-size assertions, then
eliminates dead nodes.

#### Why

A shape-check branch can be removed independently of the computation using the tensor.

```text
sym_size(x, 0) → comparison → _assert_scalar   # only used by the assertion
x → add(x, y)                                 # computes the model output
Removing the assertion leaves its private check branch dead and the addition intact.
```

The selected nodes carry PyTorch export-time metadata or symbolic shape checks rather
than Circle tensor computation. Removing them keeps those unsupported assertion targets
out of the serializer; the assertion's unused dependencies can then be removed by
dead-code elimination.

#### Example

```python
# Before
aten._assert_tensor_metadata(x, ...)

# After
erase_node(assert_node)
eliminate_dead_code()
```

### `RemoveRedundantExpand`

Removes an `expand` whose input and output shapes match.

#### Why

Checking the actual shapes separates a no-op from real broadcast work.

```text
x has shape [2, 4]
expand(x, [2, 4]) → use x directly; the consumer receives the same shape and values
expand(x[:1], [2, 4]) → must still broadcast the one-row input
```

An expansion to the existing shape broadcasts no dimension. Bypassing the node removes
an unnecessary operation and lets the consumer read the original tensor directly.

#### Example

```python
# Before
expand(x, [2, 4])  # x has shape (2, 4)

# After
x
```

### `RemoveRedundantSlice`

Removes a `slice` whose input and output shapes match.

#### Why

Only the full-range slice has the same extent as the original tensor.

```text
x = [10, 20, 30, 40]
x[0:4] = [10, 20, 30, 40] → no need for a slice in Circle
x[1:4] = [20, 30, 40]     → the slice is still needed
```

A slice that keeps the input shape in the matched case selects the full tensor. Removing
it avoids serializing a redundant slice, including full-range slices that can appear
when other passes construct indexing graphs.

#### Example

```python
# Before
x[0:4]  # x has shape (4, 3)

# After
x
```

### `FuseRedundantReshapeToMean`

Replaces a `mean` and following `reshape` with `mean(keepdim=True)` when it produces
the required shape.

#### Why

A downstream operator needs the size-one axis, and the reduction itself can keep it.

```text
x = [[1, 3], [5, 7]]
mean along dim=1 gives [2, 6]; reshape to [2, 1] gives [[2], [6]].
mean along dim=1 with keepdim=True gives [[2], [6]] directly.
```

Circle's mean operation can keep reduced axes with size one. Setting `keepdim=True`
produces the required shape at the reduction itself and eliminates a separate reshape
from the serialized graph.

#### Example

```python
# Before
mean(x, dim=1).reshape([2, 1])  # x has shape (2, 4)

# After
mean(x, dim=1, keepdim=True)
```

### `RemoveRedundantReshapePattern1`

Removes a temporary leading singleton dimension around `permute → mul` when
broadcasting does not recreate it.

#### Why

The rank of an unchanged multiplier determines whether the temporary axis can be
eliminated.

```text
x [2, 3, 4] → unsqueeze → permute → [1, 2, 4, 3]
with a scalar multiplier, the pass can multiply a [2, 4, 3] tensor directly
with a multiplier of shape [1, 2, 4, 3], broadcasting would restore rank four; the guard rejects that rewrite
```

The leading singleton dimension only survives the permutation and multiply until the
final reshape removes it. Running the core operations at rank three eliminates both
shape changes. A rank-four multiplier could recreate the axis through broadcasting,
which is why the pass checks the other operands.

#### Example

```python
# Before
(x[None].permute(0, 1, 3, 2) * scale).reshape(A, C, B)

# After
x.permute(0, 2, 1) * scale  # x has shape (A, B, C), scale is scalar
```

### `RemoveRedundantReshapePattern2`

Removes a temporary leading singleton dimension before `permute → reshape` and adjusts
the permutation.

#### Why

Flattening a dimension of size one does not contribute to the flattened size or change
element order.

```text
[2, 3, 4] → [1, 2, 3, 4] → [3, 1, 2, 4] → [3, 8]
without the temporary axis: [2, 3, 4] → [3, 2, 4] → [3, 8]
The needed flatten is still present, while the leading singleton reshape disappears.
```

The intermediate size-one axis participates in neither the element order nor the final
flattened extent. The pass adjusts the permutation so it can drop the leading reshape
and keep the final flattening that the consumer actually needs.

#### Example

```python
# Before
x[None].permute(2, 0, 1, 3).reshape(B, A*C)

# After
x.permute(1, 0, 2).reshape(B, A*C)  # x has shape (A, B, C)
```

### `RemoveRedundantReshapePattern3`

Removes temporary leading singleton dimensions around `add → softmax` and adjusts the
softmax dimension.

#### Why

The matched graph must still reduce over the same groups of values after the axes are
removed.

```text
x, y both [2, 3, 4]; their temporary forms are [1, 2, 3, 4]
softmax at dim=3 operates on groups of four values
without the leading axes, softmax at dim=-1 still operates on the same groups of four values
```

The added dimensions serve the temporary broadcasting and softmax layout. Removing the
reshapes is safe for the matched graph when the original add operands still broadcast to
the needed shape and softmax still reduces across the same values. This keeps the
computation at the original rank.

#### Example

```python
# Before
softmax(x[None] + y[None], dim=3).reshape(A, B, C)

# After
softmax(x + y, dim=-1)  # x and y have shape (A, B, C)
```

### `RemoveRedundantReshapePattern4`

Combines eligible consecutive reshapes with static sizes into one reshape.

#### Why

Reshape can skip an internal shape when it preserves the same linear order.

```text
12 values → reshape to [2, 6] → reshape to [3, 4]
If the first result has no other consumer, reshape directly to [3, 4].
The second output row still contains elements at flat positions 4 through 7.
```

A single reshape to the final static shape preserves the element order of two successive
reshapes. Dropping the intermediate shape shortens the graph while the static-size guard
avoids assuming a concrete shape for symbolic dimensions.

#### Example

```python
# Before
x.reshape(2, 6).reshape(3, 4)

# After
x.reshape(3, 4)
```

### `RemoveRedundantReshapePattern5`

Removes a reshape that requests the input's existing shape.

#### Why

An identity reshape often remains after another pass has already fixed the rank.

```text
rank rewrite produces relu(x) with shape [1, 2, 3, 4]
exit node reshape([1, 2, 3, 4]) can now be bypassed
any exit that asks for a genuinely different shape still needs its reshape
```

When the requested shape already equals the input shape, Circle can forward the input
tensor directly. This also cleans up identity reshapes left behind by other shape
rewrites, including rank round-trip elimination.

#### Example

```python
# Before
x.reshape(2, 4)  # x has shape (2, 4)

# After
x
```

### `RemoveRedundantToCopy`

Bypasses eligible `to` and `_to_copy` nodes when the requested dtype and layout match
and the memory-format check passes.

#### Why

A nominal copy and a dtype-changing copy have different effects on the Circle values.

```text
x = [1.5, 2.5] as float32
_to_copy(x, dtype=float32) → same codes and dtype, eligible for bypass if other checks pass
_to_copy(x, dtype=int32) → [1, 2] as int32, so that cast remains
```

PyTorch can retain copies for storage or layout details that do not require an extra
operation in the matched Circle graph. The pass checks dtype, layout, and memory-format
arguments before bypassing the copy, so cases requiring a real conversion can keep it.

#### Example

```python
# Before
_to_copy(x_float32, dtype=float32)

# After
x_float32
```

### `RemoveEmptyCatInputs`

Drops rank-one inputs of shape `[0]` from `cat` when doing so preserves the promoted
dtype. Bypasses the concat if a single input remains.

#### Why

An empty cache input can have a rank that is legal in PyTorch and incompatible with
Circle concat.

```text
old cache: shape [0]; new key tensor: shape [1, 4, 2, 16]
PyTorch cat along a valid axis returns just the new keys.
If dtype promotion is unchanged, export uses the new key tensor directly and avoids a mixed-rank CONCATENATION.
```

PyTorch accepts a rank-one empty tensor next to higher-rank `cat` inputs, as can happen
on the first KV-cache update. Circle CONCATENATION requires matching ranks. Dropping the
empty input resolves the mismatch while the promotion check preserves any dtype effect
of that input.

#### Example

```python
# Before
cat([empty(0, dtype=x.dtype), x], dim=0)

# After
x
```

### `MergeConsecutiveCat`

Inlines the inputs of a nested `cat` into its parent when both concatenate along the
same axis.

#### Why

Inlining the nested inputs preserves order and can avoid an intermediate value.

```text
cat([cat([[1, 2], [3]], dim=0), [4, 5]], dim=0)
can become cat([[1, 2], [3], [4, 5]], dim=0) = [1, 2, 3, 4, 5]
the inner [1, 2, 3] is eliminated when only the outer concat needed it
```

Same-axis concatenation preserves input order when flattened. The outer concat can
consume the original inputs directly, and a nested concat with no remaining users
disappears. This avoids building an intermediate joined tensor in that case.

#### Example

```python
# Before
cat([cat([a, b], dim=1), c], dim=1)

# After
cat([a, b, c], dim=1)
```

### `CastMixedTypeArgs(preserve_ep_invariant=True)`

Makes type promotion explicit for selected binary operators while preserving the
`ExportedProgram` invariant for tensor constants.

#### Why

A mixed-type PyTorch expression can carry a promotion that must be visible in the Circle
graph.

```text
float32 [0.5, 1.5] + int32 [1, 2] → float32 [1.5, 3.5]
in FX, _to_copy of [1, 2] makes the two ADD inputs float32
an inline tensor for a narrow scalar type can be handled by the later cleanup phase
```

PyTorch applies implicit promotion at the operator, while the Circle representation
needs operands of the chosen type. Making that conversion explicit preserves the
exported result dtype. In the main phase, scalar cases that would require inserting an
inline tensor are deferred so other passes still receive a valid `ExportedProgram`.

#### Example

```python
# Before
add(x_float32, y_int32)

# After
add(x_float32, _to_copy(y_int32, dtype=float32))
```

### `ConstPropPass`

Evaluates foldable constant subgraphs and updates the lifted constants and input
specifications.

#### Why

Embedding a computed weight can remove graph work on every inference call.

```text
constant weight [[1, 2, 3], [4, 5, 6]] → transpose → [[1, 4], [2, 5], [3, 6]]
folding stores the transposed tensor as a lifted constant and updates its input spec
runtime reads the finished weight without a separate transpose
```

When a subgraph depends only on constants, evaluating it during export removes runtime
computation. The folded value must be registered in the program's state and input
specifications so the serializer can resolve it, for example when emitting a
pretransposed constant weight.

#### Example

```python
# Before
x + (constant([1, 2]) * 2)

# After
x + lifted_constant([2, 4])
```

### `SegmentIndexSelectConst`

Splits a multi-index constant `index_select` into single-index selections joined by
`cat`, making each selection eligible for slice lowering.

#### Why

Breaking up the list gives each selection the single-element form required by slice
lowering.

```text
x = [10, 20, 30], constant indices = [2, 0, 2]
select each index, then LowerIndexSelectToSlice can produce x[2:3], x[0:1], x[2:3]
concatenation gives [30, 10, 30], including the repeated index
```

The slice-lowering pass accepts one constant index at a time. Splitting a constant index
list into individual selections and concatenating them in the original order exposes
each selection to that pass. This offers a slice-based representation for targets where
a gather is undesirable.

#### Example

```python
# Before
index_select(x, 1, tensor([2, 0]))

# After
cat([index_select(x, 1, tensor([2])), index_select(x, 1, tensor([0]))], dim=1)
```

### `LegalizeCausalMaskValue`

Replaces `-inf` and sufficiently negative values in a recognized constant additive
mask with `-120`. Controlled by `legalize_causal_mask_value`.

#### Why

The opt-in finite penalty approximates a masked position on targets that need a finite
mask.

```text
scores = [2.0, 2.0], additive mask = [0.0, -inf]
masked scores before: [2.0, -inf] → softmax [1.0, 0.0]
masked scores after:  [2.0, -118.0] → real-valued softmax approximately [1.0, exp(-120)]
The latter is a finite approximation. Its numerical behavior depends on the target dtype and kernel.
```

Some quantization and target Softmax paths need a finite additive mask. The opt-in
approximation keeps allowed positions at zero and uses a large finite penalty for masked
positions. Because it changes the numerical representation of the mask, it is gated by
the compile configuration.

#### Example

```python
# Before
scores + constant([0.0, -inf])

# After
scores + constant([0.0, -120.0])
```

### `ConvertExpandToSliceCat`

Rewrites a specific KV-cache expansion pattern as slices and concatenation. Controlled
by `convert_expand_to_slice_cat`.

#### Why

Grouped-query attention needs the copies of each KV head to stay together.

```text
head axis before: [A, B]
expand each head twice and reshape: [A, A, B, B]
slice each head and concatenate its copies in order: [A, A, B, B]
```

Repeating a KV head for grouped-query attention can export as a reshape/expand/reshape
chain. The optional rewrite expresses the same head order through channel slices and
concatenations, for deployments that prefer those operators to the expansion pattern.

#### Example

```python
# Before
# KV cache with two heads. Repeat each head twice.
expanded = x.reshape(B, 2, 1, S, D).expand(B, 2, 2, S, D)
y = expanded.reshape(B, 4, S, D)

# After
head0 = x[:, 0:1]
head1 = x[:, 1:2]
copies0 = cat([head0, head0], dim=1)
copies1 = cat([head1, head1], dim=1)
y = cat([copies0, copies1], dim=1)
```

### `ConvertMatmulToLinear`

Rewrites selected constant-operand `mm` and single-batch `bmm` cases as `linear`. The
default configuration enables the constant-right-hand-side `mm` case.

#### Why

A constant RHS lets export prepare the layout for an operator with explicit output
channels.

```text
mm([N, 4], constant[4, 3]) → linear([N, 4], constant_transpose[3, 4])
FULLY_CONNECTED can represent three independent weight scales, one for each output channel.
The constant transpose can be folded into the exported weights.
```

On target quantization paths, a fully connected layer can use per-channel weight scales,
while batch matmul can use per-tensor scales for both operands. Rewriting an eligible
constant-operand case exposes the fully connected path and can let constant propagation
absorb the required weight transpose.

#### Example

```python
# Before
mm(x, constant_w)

# After
linear(x, constant_w.T)  # transpose can be folded
```

### `LowerToResizeNearestNeighbor`

Lowers matching indexing patterns and eligible `upsample_nearest2d` calls to Circle
`RESIZE_NEAREST_NEIGHBOR`.

#### Why

The same nearest-neighbor mapping can be serialized as a resize rather than as a general
indexing graph.

```text
2× scale on a one-row image [9, 4] gives rows [9, 9, 4, 4] and [9, 9, 4, 4]
example with shape [1, 1, 1, 2] in NCHW → [1, 1, 2, 1] in NHWC
Circle resizes that to [1, 2, 4, 1] and the result becomes [1, 1, 2, 4] in NCHW
```

Depending on the PyTorch version, nearest-neighbor interpolation can reach the converter
as indexing or as an upsample operator. Recognizing the matching sampling pattern gives
both forms the same Circle resize operator with the layout it expects.

#### Example

```python
# Before
# [N, C, H, W] = [1, 1, 1, 2]
y = upsample_nearest2d(x_nchw, output_size=None, scale_factors=[2.0, 2.0])

# After
x_nhwc = x_nchw.permute(0, 2, 3, 1)                 # [1, 1, 2, 1]
y_nhwc = resize_nearest_neighbor(x_nhwc, size=[2, 4])  # [1, 2, 4, 1]
y = y_nhwc.permute(0, 3, 1, 2)                       # [1, 1, 2, 4]
```

### `LegalizePreDefinedLayoutOperators`

Inserts NCHW/NHWC permutations and replaces selected layout-sensitive operators,
including convolutions and pooling, with Circle-specific forms.

#### Why

The same dimensions occupy different axis positions on either side of a Circle kernel.

```text
activations [1, 3, 8, 8] NCHW → [1, 8, 8, 3] NHWC
weights [4, 3, 3, 2] OIHW → [4, 3, 2, 3] OHWI
output [1, 6, 7, 4] NHWC → [1, 4, 6, 7] NCHW for existing consumers
```

Selected Circle kernels expect NHWC activations even when the surrounding PyTorch graph
uses NCHW. The pass converts the operands at the kernel boundary, including the required
weight layout, and restores the expected result layout for other consumers.

#### Example

```python
# Before
y = conv2d(x_nchw, w_oihw)

# After
x_nhwc = x_nchw.permute(0, 2, 3, 1)
w_ohwi = w_oihw.permute(0, 2, 3, 1)
y_nhwc = circle_conv2d(x_nhwc, w_ohwi)
y = y_nhwc.permute(0, 3, 1, 2)
```

### `LowerPow2ToMul`

Replaces a scalar power of two with self-multiplication, casting the base first when
required by the exported result dtype.

#### Why

Casting after multiplication is too late when the original power promotes the base.

```text
int32 x = 50_000; pow(x, 2.0) has a float32 result of 2_500_000_000
cast first: float32(50_000) * float32(50_000) has that value
multiply first: 2_500_000_000 exceeds int32's maximum 2_147_483_647
```

A square can use Circle's ordinary multiply operator. When PyTorch promotes the base
before computing the power, the multiply has to run in that promoted dtype. Squaring in
integer dtype and casting afterward could already have overflowed.

#### Example

```python
# Before
pow(x_int32, 2.0)  # exported result is float32

# After
x_f32 = cast(x_int32, float32)
y = x_f32 * x_f32
```

### `ConvertConv1dToConv2d`

Adds a singleton spatial dimension to the input and weight, runs `conv2d`, and removes
the added dimension from the result.

#### Why

An added axis of length one gives the 2D kernel a trivial second spatial direction.

```text
input [1, 3, 8] → [1, 3, 8, 1]; weights [4, 3, 3] → [4, 3, 3, 1]
with stride 1 and no padding, conv2d gives [1, 4, 6, 1]
squeezing the last axis gives the same [1, 4, 6] shape as conv1d
```

Circle uses the 2D convolution path for this operation. A singleton spatial dimension
adds no extra extent, so stride, padding, dilation, and the real spatial axis still
describe the original 1D operation. The normal layout pass can then prepare the
resulting `conv2d`.

#### Example

```python
# Before
conv1d(x, w)  # default convolution settings

# After
conv2d(x.unsqueeze(3), w.unsqueeze(3)).squeeze(3)
```

### `ConvertConv3dToConv2d`

Lowers supported 3D convolutions to 2D convolutions on depth slices, sums kernel
contributions, and assembles the output along the depth axis.

#### Why

Each depth plane contains a sum over the kernel's depth offsets.

```text
one spatial location, input depth values [2, 3, 5], depth weights [10, 1]
plane 0 sums 2*10 + 3*1 = 23; plane 1 sums 3*10 + 5*1 = 35
concatenating the planes along depth gives [23, 35]
```

This converter lowers supported 3D convolution settings through its existing 2D kernel
path. Each output depth plane is a sum of 2D kernel contributions from the appropriate
input planes. Stacking the resulting planes recovers the original output rank and depth
order.

#### Example

```python
# Before
# Depth-2 kernel, no bias or padding, unit stride.
y = conv3d(x, w)

# After
planes = []
for d in range(x.shape[2] - 1):
    first = conv2d(x[:, :, d], w[:, :, 0])
    second = conv2d(x[:, :, d + 1], w[:, :, 1])
    planes.append((first + second).unsqueeze(2))
y = cat(planes, dim=2)
```

### `LowerSelectCopyToSlice`

Lowers `select` and `select_copy` with integer indices to a one-element slice and
reshape. Preserves the relative meaning of negative indices.

#### Why

The slice must follow the end of a dynamic axis, and select removes that axis.

```text
x has shape [2, W]; select(x, dim=1, index=-1)
slice x[:, -1:] has shape [2, 1] for both W=4 and W=7
reshape it to [2] to match select; the selected column is 3 or 6 respectively
```

The slice expresses the same one-element selection using the supported slicing path, and
the reshape accounts for `select` dropping an axis. Keeping a relative negative bound
lets `select(x, dim, -1)` keep selecting the last element when that dimension changes at
runtime.

#### Example

```python
# Before
select(x, dim=1, index=-1)

# After
reshape(x[:, -1:], output_shape)
```

### `LowerIndexSelectToSlice`

Lowers `index_select` with one constant index to a one-element slice and reshape.

#### Why

This selection retains an axis of length one when lowered to a slice.

```text
x = [[10, 11, 12], [20, 21, 22]], index = [2], dim = 1
x[:, 2:3] gives [[12], [22]], shape [2, 1]
x[:, 2] would have shape [2] and would implement select rather than index_select
```

After a constant index has been reduced to a single value, a contiguous one-element
slice can replace the gather-style selection. The reshape restores the recorded output
shape, including the axis that `index_select` keeps.

#### Example

```python
# Before
index_select(x, dim=1, index=tensor([2]))

# After
reshape(x[:, 2:3], output_shape)
```

### `FuseLeadingUnsqueezeReshape`

Moves leading singleton dimensions from the final reshape to the first in a `reshape →
permute → reshape` chain and adjusts the permutation.

#### Why

A leading size-one axis can travel across a permutation with the axis numbers adjusted.

```text
reshape [2, 3] → permute [3, 2] → reshape [1, 3, 2]
reshape [1, 2, 3] → permute(0, 2, 1) → [1, 3, 2]
the added axis stays at output position 0, so the final reshape is redundant
```

An axis of size one can be added before the transpose and kept fixed by the permutation.
This removes the trailing reshape and gives downstream passes a single layout
transformation after the first reshape.

#### Example

```python
# Before
x.reshape(A, B).permute(1, 0).reshape(1, B, A)

# After
x.reshape(1, A, B).permute(0, 2, 1)
```

### `CastClampMixedTypeArgs`

Aligns the Clamp input and supplied bounds with the exported result dtype.

#### Why

A fractional boundary can force a floating-point result even when the input is integer.

```text
clamp(int32 [-1, 2], min=0.5) → float32 [0.5, 2.0]
cast the activation to float32 before serializing MAXIMUM(x, 0.5)
comparing in integer dtype would lose the fractional bound
```

PyTorch can promote the result dtype based on Clamp's input and bounds. Circle emits
elementwise `MINIMUM` and `MAXIMUM` for those bounds. Materializing the promotion first
lets those comparisons use the exported result dtype.

#### Example

```python
# Before
clamp(x_int32, min=0.5)  # result is float32

# After
clamp(cast(x_int32, float32), min=0.5)
```

### `EliminateRankRoundTripRegion`

Rewrites a supported region to run directly on its original 4D tensor instead of
temporarily dropping a singleton axis and operating in 3D. Enabled explicitly in this
pipeline.

#### Why

One temporary rank change can affect several branches rather than just one operator.

```text
x [1, 2, 3, 4] → reshape [2, 3, 4] → relu and sigmoid in two branches
if both exits restore [1, 2, 3, 4], relu and sigmoid can each read the original x
identity reshapes at the exits can then be removed
```

A layout rewrite can temporarily drop a singleton axis, run several operations, and
restore the rank at more than one exit. This pass remaps the supported operations and
their axes to the original rank, so the region no longer needs to pass through the
lower-rank representation. Follow-up passes can remove identity exit reshapes.

#### Example

```python
# Before
relu(x.reshape(A, B, C)).reshape(1, A, B, C)  # x is 4D

# After
relu(x)  # any resulting identity reshape can be removed later
```

## 3. Metadata and dtype cleanup

### `FillMetaVal`

Fills missing value metadata, including for nodes introduced during the preceding
phase.

#### Why

The second metadata pass handles new nodes introduced during graph rewriting.

```text
a lowering introduces a helper tensor-producing FX node without meta["val"]
the second FillMetaVal infers its result before CastMixedTypeArgs compares operand dtypes
Circle serialization later reads the same inferred shape and dtype
```

Some nodes introduced during main legalization still need value metadata. Running the
check again prepares those nodes for the final dtype cleanup, quantization passes, and
Circle tensor construction.

#### Example

```python
# Before
# A call_function node arrives without value metadata.
"val" not in new_cast.meta

# After
if new_cast.op == "call_function" and "val" not in new_cast.meta:
    set_new_meta_val(new_cast)
```

### `CastMixedTypeArgs(preserve_ep_invariant=False)`

Completes type promotion with the option to place a tensor constant directly in a
node's arguments without lifting it to a placeholder.

#### Why

A Python float does not carry a float16 dtype, even when the PyTorch result does.

```text
float16 activation [1.0, 2.0] + Python scalar 0.5 → float16 [1.5, 2.5]
late cleanup can put a scalar tensor float16(0.5) directly on the ADD input
Circle can serialize that operand in the dtype required by the operation
```

Some PyTorch scalar promotions need narrow dtypes that a plain Python literal cannot
express, such as float16. Once the pipeline allows inline tensor constants, the pass can
encode the operand in that dtype and allow the serializer to materialize it directly.

#### Example

```python
# Before
add(x_float16, 0.5)  # cast a Python scalar to the promoted float16 dtype

# After
add(x_float16, tensor(0.5, dtype=float16))
```

## 4. Quantization before Q/DQ folding

The two quantization phases run when the graph contains affine or MX
quantization operators. Each pass in this phase also requires its corresponding
flag in [`CompileConfigV1`](../tico/config/v1.py).

### `PreserveEmbeddingQuantization`

With `preserve_embedding_quantization`, protects explicit Q/DQ boundaries in supported
CPU embedding paths with a row-wise quantized UINT8 table.

#### Why

The row grid of an embedding weight means something different from the decoder's
activation grid.

```text
selected token row has codes [12, 16], row scale 0.5, row zero point 10
CPU lookup reads the selected row as [(12-10)*0.5, (16-10)*0.5] = [1.0, 3.0]
with an activation INT16 grid of scale 0.25 and zero point 0, Q emits [4, 12]
keeping both boundaries lets the table keep its row parameters and the decoder receive its activation parameters
```

Folding an embedding's explicit boundaries too early would erase the distinction between
its row-wise table qparams and its activation grid. Preserving the supported CPU path
lets the reference runtime recognize the quantized table lookup, dequantize selected
rows, and keep the configured activation boundary. This also protects float consumers
from being assigned an integer grid by propagation.

#### Example

```python
# Before
table_float = dequantize_per_row(table_u8)
y = embedding(table_float, ids)

# After
# Keep the explicit dequantizer on the protected CPU path.
table_float = dequantize_per_row(table_u8)
y = embedding(table_float, ids)
```

### `MoveAffineQuantizeBeforeLayout`

With `move_affine_quantize_before_layout`, moves an existing INT16 Q/DQ pair before a
supported reshape/permute chain following an MXINT8 source.

#### Why

An axis reorder between domains can become a layout on MX blocks after folding.

```text
source: MXINT8 [1, 2, 32, 4] with blocks along axis 2
permute to [1, 2, 4, 32], then apply a per-tensor INT16 grid
with Q/DQ moved before the permute, the layout sees INT16 values and needs no MX block remapping
per-tensor rounding and clipping apply to the same element values before or after the reorder
```

A reshape between MXINT8 and INT16 can appear to regroup MX blocks after Q/DQ folding.
Moving the existing per-tensor INT16 boundary ahead of the layout makes the layout
operate in the INT16 grid. The original affine scale, zero point, and clipping range
stay in use.

#### Example

```python
# Before
x = dq_mx(v)
x = reshape(x, new_shape)
y = dq_i16(q_i16(x))

# After
x = dq_mx(v)
x = dq_i16(q_i16(x))
y = reshape(x, new_shape)
```

### `LegalizeMxAffineDomains`

With `legalize_mx_affine_domains`, adds explicit conversions for supported MX/affine
arithmetic and adjusts eligible concat boundaries while preserving MX block
partitions.

#### Why

Adding the input conversion can introduce rounding that must remain visible in the
exported graph.

```text
supported ADD with operand A already in MXINT8 and operand B in affine INT16
original affine B → dequantized float values → MX Q/DQ adapter → native MX ADD
native ADD result → native MX Q/DQ → original requested output Q/DQ, if the grids differ
For concat along the MX block axis, a split at an input length of 32 stays on a block boundary. A length of 16 would split a 32-element block.
```

A target operator may need operand and output grids different from the model's original
Q/DQ boundaries. Adding explicit conversions before folding records each required
rounding step. For concat, moving an output boundary to its inputs is valid only when an
MX split preserves the original block grouping.

#### Example

```python
# Before
lhs = dq_mx(a)
rhs = dq_affine(b)
y = add(lhs, rhs)

# After
# Only the operand adapter is shown here.
lhs = dq_mx(a)
rhs = dq_mx(q_mx(dq_affine(b)))
y = add(lhs, rhs)
```

## 5. Q/DQ folding and quantized graph legalization

### `FoldQuantOps`

Folds eligible Q/DQ pairs into tensor metadata and keeps explicit quantizers where
requantization changes the grid.

#### Why

The choice to keep a Q node affects what the runtime computes.

```text
op → Q(scale=0.5, zp=0) → DQ(scale=0.5, zp=0) → use
folded graph: op with that grid in its output metadata → use
if use needs a second grid with scale=0.25, code 3 (real 1.5) must become code 6
that second Q remains a genuine conversion; copying code 3 would mean 0.75 on the new grid
```

Circle stores a tensor's quantization grid in its tensor metadata. Folding replaces
redundant Q/DQ pairs with that metadata so the serialized graph can pass integer or MX
values between operators. A genuine grid change remains an operator, because it can
affect both rounding and saturation.

#### Example

```python
# Before
grid_a = affine_grid(dtype="uint8", scale=0.5, zero_point=0)
grid_b = affine_grid(dtype="uint8", scale=0.25, zero_point=0)
activation = op(x)
a = dequantize(quantize(activation, grid_a), grid_a)
b = dequantize(quantize(a, grid_b), grid_b)

# After
activation.meta[QPARAM_KEY] = grid_a
a = activation
b = quantize(a, grid_b)  # Kept as requantization because the scale changes.
b.meta[QPARAM_KEY] = grid_b
```

### `RemoveWeightDequantOp`

Removes eligible dequantizers on already-quantized weights and attaches their qparams
to the weight tensor. Keeps explicit dequantization where a protected float path
requires it.

#### Why

Weight bytes and their grid are enough to serialize the kernel input without building a
float weight copy.

```text
weight channel has UINT8 codes [4, 6], scale 0.5, zero point 2
its two real weights are [1.0, 2.0]
the serializer can store [4, 6] with the channel qparams for FULLY_CONNECTED
an incompatible second dequantizer cannot assign a different grid to that same shared placeholder
```

A quantized weight already has stored integer codes. Attaching the dequantizer's scale,
zero point, and axis to the weight lets Circle serialize those codes for the consuming
kernel. For a tied weight, checking qparams prevents different uses from assigning
incompatible meanings to the same buffer.

#### Example

```python
# Before
linear(x, dequantize(w_int, weight_grid))

# After
w_int.meta[QPARAM_KEY] = weight_grid
y = linear(x, w_int)
```

### `PropagateQParamForward`

Passes qparams from producers through supported value-preserving operations, remapping
the block axis for MX where needed.

#### Why

A downstream tensor can have a new shape while its codes still mean exactly the same
values.

```text
x codes [[5, 7]], scale 0.25, zero point 3 → real [[0.5, 1.0]]
reshape to codes [[5], [7]] with the same scale and zero point
propagated metadata lets Circle interpret the reshaped values as [[0.5], [1.0]]
```

Layout operations often rearrange existing integer codes without recalculating them.
Their result tensors still need qparams so later consumers and the serializer interpret
the codes correctly. For MX, a permutation can move the block axis even though it
preserves the codes.

#### Example

```python
# Before
y = reshape(x, shape)  # x has an affine per-tensor grid

# After
y.meta[QPARAM_KEY] = copy(x.meta[QPARAM_KEY])
```

### `PropagateQParamBackward`

Fills missing producer qparams from supported consumers. It preserves established
grids and only retargets eligible private Quantize boundaries.

#### Why

Filling a missing upstream tensor grid is useful, while overwriting a shared grid would
change other uses.

```text
x with no grid → reshape on UINT8 grid (scale 0.25, zero point 3)
propagate the reshape's grid back to x along the supported value-preserving edge
if x already uses scale 0.5 and is shared, a downstream consumer's request cannot redefine x's codes
```

A known consumer grid can also describe an upstream layout tensor whose qparams were
never assigned. Filling it allows compatible paths to stay in one grid. Preserving an
already-established producer grid prevents a downstream consumer from silently changing
the meaning of other uses.

#### Example

```python
# Before
y = reshape(x, shape)  # y has a grid, x has no grid

# After
x.meta[QPARAM_KEY] = copy(y.meta[QPARAM_KEY])
```

### `LegalizeQuantizedClamp`

Aligns the input and bounds of Clamp to one per-tensor affine grid and drops bounds
that cover the full quantized range.

#### Why

The same integer bound represents different real numbers on different grids.

```text
target grid scale=0.5, zero point=10; input codes [12, 18] represent [1.0, 4.0]
max=2.0 maps to upper code 14
MINIMUM([12, 18], 14) gives [12, 14], representing [1.0, 2.0]
if the input uses a different grid, it first needs requantization to the grid of the bound
```

Circle compares the codes in its `MINIMUM` and `MAXIMUM` operations. That comparison
only matches the intended real-valued comparison when the input and bounds use the same
grid. For example, on a grid with scale `0.5` and zero point `10`, the real upper bound
`2.0` must be encoded as `14`.

#### Example

```python
# Before
# x represents affine UINT8 values with scale 0.5 and zero point 10.
y = clamp(x, max=2.0)

# After
# Bound expressed on the same grid as x.
upper_code = round(2.0 / 0.5) + 10  # 14
y = clamp(x, max=uint8(upper_code))
# The Circle serializer emits MINIMUM for the upper bound.
```

### `QParamSafeConstPropPass`

Folds constant transformations whose qparams can be preserved.

#### Why

A constant layout transform can change which axis owns the qparams.

```text
weight [3, 2] has channel axis 0 and scales [0.25, 0.5, 1.0]
permute(1, 0) → folded weight [2, 3], channel axis 1
the same three scales now label columns; leaving the axis at 0 would misinterpret the values
```

Ordinary constant folding can calculate the new bytes but lose the information needed to
interpret them. This pass derives qparams together with the folded tensor. For example,
permuting a per-channel weight can move its channel axis, and slicing along that axis
can require slicing the scale and zero-point arrays.

#### Example

```python
# Before
reshape(constant_u8, [2, 2])  # per-tensor qparams

# After
lifted_constant(constant_u8.reshape([2, 2]), qparams=original_grid)
```

### `QuantizeBias`

Quantizes eligible float32 biases using the input scale times the per-output-channel
weight scale. Uses INT32 for UINT8 inputs and INT64 for INT16 inputs.

#### Why

The accumulator and its bias must count increments of the same size.

```text
input scale 0.25 × weight scale 0.5 → accumulator unit 0.125
real bias 0.25 → integer bias 2
accumulator code 8 (real 1.0) + bias code 2 → code 10 (real 1.25)
```

Integer accumulation multiplies an input code by a weight code. The corresponding real
unit is `input_scale * weight_scale`, which can vary by output channel. Encoding bias
in that same unit lets the integer kernel add it to the accumulated value with zero
point zero.

#### Example

```python
# Before
bias = 0.25
input_scale = 0.25  # UINT8 input
weight_scale = 0.5  # one output channel

# After
bias_scale = input_scale * weight_scale  # 0.125
bias_int32 = int32(round(bias / bias_scale))  # 2
```

### `RemoveUnusedPlaceholder`

Deletes unused parameter, buffer, and lifted-constant placeholders and updates the
graph signature. Keeps runtime input placeholders.

#### Why

A folded operator may stop using an old state binding while the user's input signature
must remain valid.

```text
before: input_specs include runtime x and lifted weights w_original, w_folded
after constant propagation: linear reads x and w_folded only
cleanup removes the stale w_original placeholder/spec; x is still the runtime input
```

FX dead-code elimination leaves placeholders in place. After weights or constants are
folded or replaced, unused placeholders can remain in the export signature and still be
visited by serialization. This pass removes the stale state bindings while preserving
the runtime input interface.

#### Example

```python
# Before
weight.op == "placeholder" and not weight.users  # parameter input

# After
erase_node(weight)
remove_input_spec(weight)
```

### `InsertQuantizeOnDtypeMismatch`

Inserts explicit requantization where a Circle operator requires a different grid. For
concat with distinct input grids, it converts the relevant connections to the output
grid. For a common input grid and a different output grid, it converts the joined
result.

#### Why

Copying a code from an INT16 input directly into a UINT4 concat result can give it a
different meaning.

```text
INT16 source: scale 0.5, zero point 0, codes [1, 2, 8] → [0.5, 1.0, 4.0]
UINT4 target: scale 0.25, zero point 3 → requantized codes [5, 7, 15]
code 15 is saturation: the target's maximum real value is (15-3)*0.25 = 3.0
copying source code 2 directly would mean (2-3)*0.25 = -0.25 instead of 1.0
```

Some Circle operators require matching tensor types, and CONCATENATION copies codes
without rescaling them. Two tensors can even share a dtype while assigning different
real values to the same code. Explicit requantization makes the required grid change
visible to Circle and preserves the original grid on other uses of the input.
[Concat legalization](../tico/quantization/passes/insert_quantize_on_dtype_mismatch.py)

#### Example

```python
# Before
# a uses UINT4 codes [[5, 7, 9]], scale 0.25, zero point 3.
# b uses INT16 codes [[1, 2, 8]], scale 0.5, zero point 0.
# The declared concat output uses a's grid.
joined = cat([a_u4, b_i16], dim=1)
also_returned = b_i16

# After
b_on_a_grid = requantize(b_i16, a_grid)  # [[5, 7, 15]] as UINT4
joined = cat([a_u4, b_on_a_grid], dim=1)  # [[5, 7, 9, 5, 7, 15]]
also_returned = b_i16                     # [[1, 2, 8]] as INT16
```

#### Mixed UINT4 concat change

Commit `a0003e4` on `codex/tico-pr01-t2-tests-concat-fix` adds per-tensor affine
UINT4 alongside UINT8 and INT16 in the concat handler of
`InsertQuantizeOnDtypeMismatch`. A graph with UINT4 and INT16 inputs and a
UINT4 result gets an explicit `QUANTIZE` on the INT16 connection to concat when
the UINT4 input already uses the result grid. The other uses of the INT16
producer keep their original grid. The same change adds the UINT4 code range
`[0, 15]` and handles the UINT4 tensor type and range during Circle
serialization. The pass order is identical on both revisions.

The concat handler chooses the insertion point by comparing each grid's
dtype, scale, and zero point. Its two rewrite paths are:

```python
# Mixed input grids: change only the connections that feed concat.
# a_grid is UINT4, b_grid is INT16, and the output requests a_grid.
joined = cat([a, requantize(b, a_grid)], dim=1)
other_output = b  # Still uses b_grid.

# Common input grid: concatenate first, then change the result grid.
# Both c and d use b_grid. The output requests a_grid.
joined = requantize(cat([c, d], dim=1), a_grid)
```

## Final checks and serialization

After the pass managers run, TICO reports missing qparams in the quantized graph
and checks for unsupported operators and training-mode operations. Circle
serialization and optional Circle O1 optimization run after
`_prepare_exported_program()` returns. [Final checks and serialization](design.md#57-final-checks-and-serialization)
