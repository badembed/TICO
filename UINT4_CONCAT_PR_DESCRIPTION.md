### What

This PR adds per-tensor `UINT4` support to `InsertQuantizeOnDtypeMismatch` for Circle `CONCATENATION`. It supports mixed `UINT4` and `INT16` inputs in either order, with either type as the output. The pass inserts a `QUANTIZE` before concat on the input that needs to move to the output quantization grid. The Circle serializer uses the code range `[0, 15]` for `UINT4` quantization.

### Why

The Llama GPTQ/PTQ example lets users store both keys and values in the KV cache as `UINT4`. [Samsung/TICO#782](https://github.com/Samsung/TICO/pull/782)

```sh
--kv_cache_key_qdtype uint4 --kv_cache_value_qdtype uint4
```

At each decode step, attention appends the key and value of the current token to the past K and V. For K, the previous keys are on the `UINT4` cache grid, while the new key comes from RoPE on an `INT16` grid. The appended K must use the `UINT4` cache grid.

In the PyTorch graph, `torch.cat` operates on floating-point tensors and fake quantization is applied to its result. In the Circle graph, both inputs to the quantized `CONCATENATION` must use the same grid. `InsertQuantizeOnDtypeMismatch` detects the mixed inputs and inserts `QUANTIZE` on the new key before concat, using the output's `UINT4` scale and zero point.

```text
past K (UINT4) ─────────────────────┐
                                    ├─ CONCATENATION → present K (UINT4)
new K (INT16) ── QUANTIZE → UINT4 ──┘
```

### Tests

The existing `test/quantization/passes/test_mixed_dtype_concat_export.py` now covers both input orders and both output types, with Circle optimization enabled and disabled.

| Inputs before the pass | Output | Requantized input |
| --- | --- | --- |
| `UINT4, INT16` | `UINT4` | Second input to `UINT4` |
| `UINT4, INT16` | `INT16` | First input to `INT16` |
| `INT16, UINT4` | `INT16` | Second input to `INT16` |
| `INT16, UINT4` | `UINT4` | First input to `UINT4` |

For `INT16 → UINT4`, the test values `[4.5, -1.0, 2.0]` produce the codes `[15, 0, 11]` on a grid with scale `0.25` and zero point `3`. This checks saturation at both ends and one value inside the range. The same values stay in range for the `INT16 → UINT8` case. All eight `UINT4` subcases fail before the fix and pass with it.

I also inspected a SmolLM2 decode-layer Circle export from the #782 setup. The graph contains six KV-cache concatenations, one for K and one for V in each of the three KV groups. Each has an `INT16 → UINT4` conversion on the new-token input, and both inputs and the output share the same scale and zero point.
