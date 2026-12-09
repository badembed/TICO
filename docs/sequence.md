## Brief overview of class responsibilities, from lower-level to higher-level classes

+ `MinMaxObserver` inherits from `AffineObserverBase`. It collects `min_val` and `max_val` statistics, which `AffineObserverBase` then uses to calculate `scale` and `zp`. These statistics are collected when the model runs, after `prepare` has added the wrappers. The wrapper runs `MinMaxObserver` before and after the `nn.module.operation` to collect input and output statistics.

```python
# example how linear operation wrapper (QuantLinear) runs it
def forward(self, x):
    # collect input tensor statistics
    x_q = self._fq(x, self.obs_act_in)

    w = self.module.weight.to(x_q.dtype)
    if self._mode is Mode.QUANT:
        w = self.obs_weight.fake_quant(w)
    b = self.module.bias

    out = F.linear(x_q, w, b)

    # collect output tensor statistics
    return self._fq(out, self.obs_act_out)
```

+ `AffineObserverBase` uses the statistics collected by `MinMaxObserver` to calculate `scale` and `zp` and uses them for quantization in `fake_quant`.
    + `scale` and `zp` are calculated during `convert` through `freeze_qparams` → `compute_qparams`.
    + `fake_quant` is used when the model runs after `convert` has finished.
        + When the model runs, we either quantize or collect statistics, depending on whether the mode is `Mode.CALIB` or `Mode.QUANT`.

```python
def _fq(self, x, obs: ObserverBase, **kwargs):
    if self._mode is Mode.CALIB:
        obs.collect(x.detach(), **kwargs)
        return x
    if self._mode is Mode.QUANT:
        return obs.fake_quant(x)
    return x  # NO_QUANT
```

+ `PTQWrapper` wraps the model for the PTQ algorithm. **It also wraps each operation in the model. Need to find out how it decides what to wrap.** When we run the model, `PTQWrapper::forward` delegates operations to the registered wrappers, such as `@register(nn.Linear) class QuantLinear(QuantModuleBase)`.
+ `QuantLinear` is the wrapper for the `nn.Linear` operation. When we run the model, this wrapper executes the operation and collects statistics in `QuantLinear::forward`. Each operation has its own wrappers that know how to run the operation and what statistics to collect.
+ `PTQQuantizer` implements `prepare` and `convert` for the PTQ algorithm. It basically forwards the calls to `PTQWrapper`.

## Flow for PTQ

### During `prepare`

+ `quantizer_registry.get_quantizer(cfg)` uses the config to get the right quantizer, `PTQQuantizer`.
+ `PTQQuantizer.prepare` uses `PTQWrapHelper` to create a `PTQWrapper` for the required operations. **Need to find out how.** For now, assume that for `Linear` it creates a `PTQWrapper` with a `QuantLinear` wrapper, and continue the flow through that wrapper.
+ The `QuantLinear` wrapper creates observers to collect statistics later. `make_obs()` creates three observers: `obs_act_in`, `obs_weight`, and `obs_act_out`. **Need to find out how to register the right observer. Is it done through the config?**
+ `PTQQuantizer` enables calibration in the wrappers through `enable_calibration`.
+ `PTQQuantizer` returns the prepared `PTQWrapper` as the result of `prepare`. Since `PTQWrapper` ultimately inherits from `nn.Module` through `PTQWrapper`, we can use it directly as an `nn.Module`. We just overrode some methods. **It is still unclear what happens if only some operations are wrapped. Need to look into this.**

### First `model(x)` call — collecting activation statistics

+ When we call `model(x)`, `model` is a `PTQWrapper`, so PyTorch uses `nn.Module.__call__` to run `PTQWrapper.forward(x)`.
+ `PTQWrapper` calls the wrapper for each operation when we reach it. For example, it calls `QuantLinear` for `Linear`.
+ `QuantLinear` collects statistics through the observers while we are in `Mode.CALIB`, and it runs the operation itself.

```python
# example how linear operation wrapper (QuantLinear) runs it
def forward(self, x):
    # collect input tensor statistics
    x_q = self._fq(x, self.obs_act_in)

    w = self.module.weight.to(x_q.dtype)
    if self._mode is Mode.QUANT:
        w = self.obs_weight.fake_quant(w)
    b = self.module.bias

    out = F.linear(x_q, w, b)

    # collect output tensor statistics
    return self._fq(out, self.obs_act_out)

# QuantModuleBase::_fq that is called as self._fq above
def _fq(self, x, obs: ObserverBase, **kwargs):
    if self._mode is Mode.CALIB:
        obs.collect(x.detach(), **kwargs)
        return x
    if self._mode is Mode.QUANT:
        return obs.fake_quant(x)
    return x  # NO_QUANT
```

### During `convert`

+ `prepare` retrieves `PTQQuantizer` from the wrapped model.
+ `PTQQuantizer.freeze_qparams` is called to switch the wrappers to `Mode.QUANT` and calculate the quantization parameters inside each observer from the collected statistics.

```python
# QuantModuleBase class that is base for all wrappers
def freeze_qparams(self) -> None:
    self._mode = Mode.QUANT
    for obs in self._all_observers():
        obs.enabled = False
        obs.compute_qparams()
```

### Second `model(x)` call — running a forward pass with fake quantization

+ The call follows the same chain again: `PTQWrapper.forward(x)` → `QuantLinear.forward(x)`.
+ The wrapper now runs in `QUANT` mode, so it calls `fake_quant` for each observer.

```python
# example how linear operation wrapper (QuantLinear) runs it
def forward(self, x):
    # collect input tensor statistics
    x_q = self._fq(x, self.obs_act_in)

    w = self.module.weight.to(x_q.dtype)
    if self._mode is Mode.QUANT:
        w = self.obs_weight.fake_quant(w)
    b = self.module.bias

    out = F.linear(x_q, w, b)

    # collect output tensor statistics
    return self._fq(out, self.obs_act_out)

# QuantModuleBase::_fq that is called as self._fq above
def _fq(self, x, obs: ObserverBase, **kwargs):
    if self._mode is Mode.CALIB:
        obs.collect(x.detach(), **kwargs)
        return x
    if self._mode is Mode.QUANT:
        return obs.fake_quant(x)
    return x  # NO_QUANT
```

+ The operation itself now runs on quantized data.
+ ...

---

```
prepared: PTQWrapper → QuantLlamaForCausalLM
├── model: PTQWrapper → QuantLlamaModel
│   ├── embed_tokens: PTQWrapper → QuantEmbedding
│   ├── layers: ModuleList
│   │   ├── [0]: PTQWrapper → QuantLlamaDecoderLayer
│   │   │   ├── input_layernorm: PTQWrapper → QuantRMSNorm
│   │   │   ├── self_attn: PTQWrapper → QuantLlamaAttention
│   │   │   │   ├── q_proj: PTQWrapper → QuantLinear
│   │   │   │   ├── k_proj: PTQWrapper → QuantLinear
│   │   │   │   ├── v_proj: PTQWrapper → QuantLinear
│   │   │   │   └── o_proj: PTQWrapper → QuantLinear
│   │   │   ├── post_attention_layernorm: PTQWrapper → QuantRMSNorm
│   │   │   └── mlp: PTQWrapper → QuantLlamaMLP
│   │   │       ├── gate_proj: PTQWrapper → QuantLinear
│   │   │       ├── up_proj: PTQWrapper → QuantLinear
│   │   │       ├── act_fn: PTQWrapper → QuantSiLU
│   │   │       └── down_proj: PTQWrapper → QuantLinear
│   │   └── ... other layers ...
│   └── norm: PTQWrapper → QuantRMSNorm
└── lm_head: PTQWrapper → QuantLinear
```


