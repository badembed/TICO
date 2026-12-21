# Copyright (c) 2026 Samsung Electronics Co., Ltd. All Rights Reserved
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Project Circle graphs into ONNX for inspection in Netron."""

from __future__ import annotations

import json
from importlib import import_module
from math import prod
from typing import Any

from tico.circle._buffer import inline_payload_view
from tico.circle._schema import decode_text, enum_name
from tico.circle.analysis.effects import effective_builtin_code
from tico.circle.document import CircleDocument
from tico.circle.errors import CircleValueError
from tico.circle.graph import as_indices, as_list, OPTIONAL_TENSOR_INDEX
from tico.circle.value.dtype import default_tensor_type_registry

_DOMAIN = "com.samsung.circle"
_TYPE_ALIASES = {"FLOAT32": "FLOAT", "FLOAT64": "DOUBLE"}
_NON_DENSE_TYPES = {"STRING", "RESOURCE", "VARIANT"}


def _json_default(value: Any) -> Any:
    if isinstance(value, bytes):
        return decode_text(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return vars(value)


def _json(value: Any) -> str:
    return json.dumps(value, default=_json_default, ensure_ascii=False)


def _metadata(proto: Any, fields: dict[str, Any]) -> None:
    for key, value in fields.items():
        if value is not None:
            entry = proto.metadata_props.add()
            entry.key = f"circle.{key}"
            entry.value = value if isinstance(value, str) else _json(value)


def _load_onnx() -> Any:
    try:
        return import_module("onnx")
    except ModuleNotFoundError as error:
        if error.name != "onnx":
            raise
        raise CircleValueError(
            "Netron export requires ONNX. Install it with pip install 'onnx>=1.17'."
        ) from error


def _constant(onnx: Any, tensor: Any, buffer: Any, name: str, dtype: int) -> Any:
    spec = default_tensor_type_registry().get(int(tensor.type))
    if spec is None or tensor.sparsity is not None or tensor.compressionType != 0:
        raise CircleValueError(
            f"Netron export cannot represent the constant {name!r} as a dense ONNX tensor."
        )
    shape = as_indices(tensor.shape)
    if any(dim < 0 for dim in shape):
        raise CircleValueError(f"Constant {name!r} has a negative dimension.")
    payload = inline_payload_view(buffer)
    size = payload.nbytes if payload is not None else 0
    if size != spec.storage_size(prod(shape)):
        raise CircleValueError(
            f"Constant {name!r} has an invalid buffer size ({size})."
        )
    return onnx.TensorProto(
        name=name, data_type=dtype, dims=shape, raw_data=bytes(payload or b"")
    )


def make_netron_model(document: CircleDocument, *, subgraph_index: int = 0) -> Any:
    """Build an ONNX ModelProto with Circle-domain nodes and Circle metadata."""
    onnx = _load_onnx()
    document.verify()
    model = document.model
    subgraph = document.subgraph(subgraph_index)
    buffers = as_list(model.buffers)
    tensors = as_list(subgraph.tensors)
    graph = document.graph(subgraph_index)
    names = [f"{i}: {decode_text(tensor.name)}" for i, tensor in enumerate(tensors)]
    tensor_names = dict(enumerate(names))
    tensor_names[OPTIONAL_TENSOR_INDEX] = ""
    values = []
    initializers = []
    for index, tensor in enumerate(tensors):
        type_name = enum_name("TensorType", int(tensor.type))
        onnx_name = _TYPE_ALIASES.get(type_name, type_name)
        dtype = getattr(onnx.TensorProto, onnx_name, None)
        if dtype is None or type_name in _NON_DENSE_TYPES:
            raise CircleValueError(
                f"Netron export does not support Circle tensor type {type_name!r} "
                f"({names[index]})."
            )
        shape = as_indices(tensor.shape)
        signature = as_indices(tensor.shapeSignature)
        dims = [dim if dim >= 0 else None for dim in (signature or shape)]
        info = onnx.helper.make_tensor_value_info(names[index], dtype, dims)
        fields = {**vars(tensor), "index": index, "typeName": type_name}
        # Netron reads intermediate value descriptions from ONNX value_info.
        info.doc_string = _json(fields)
        _metadata(info, fields)
        values.append(info)
        if graph.is_constant(index):
            initializers.append(
                _constant(onnx, tensor, buffers[tensor.buffer], names[index], dtype)
            )

    opcodes = as_list(model.operatorCodes)
    nodes = []
    for index, operator in enumerate(as_list(subgraph.operators)):
        opcode = opcodes[operator.opcodeIndex]
        builtin = enum_name("BuiltinOperator", effective_builtin_code(model, operator))
        name = decode_text(opcode.customCode) or builtin
        node = onnx.helper.make_node(
            name,
            [tensor_names[i] for i in as_indices(operator.inputs)],
            [tensor_names[i] for i in as_indices(operator.outputs)],
            name=f"{index}: {name}",
            domain=_DOMAIN,
        )
        for option_type, options in (
            ("builtinOptions", operator.builtinOptions),
            ("builtinOptions2", operator.builtinOptions2),
        ):
            if options is None:
                continue
            for key, value in vars(options).items():
                if value is not None:
                    attr_value = (
                        value
                        if isinstance(value, (str, bytes, int, float))
                        else _json(value)
                    )
                    if key == "fusedActivationFunction":
                        attr_value = enum_name("ActivationFunctionType", int(value))
                    node.attribute.append(
                        onnx.helper.make_attribute(f"{option_type}.{key}", attr_value)
                    )
        _metadata(node, {**vars(operator), "index": index, "opcode": opcode})
        nodes.append(node)

    boundary = set(graph.inputs) | set(graph.outputs)
    onnx_graph = onnx.helper.make_graph(
        nodes,
        decode_text(subgraph.name) or f"subgraph_{subgraph_index}",
        [values[i] for i in dict.fromkeys(graph.inputs)],
        [values[i] for i in dict.fromkeys(graph.outputs)],
        initializer=initializers,
        value_info=[info for i, info in enumerate(values) if i not in boundary],
    )
    _metadata(
        onnx_graph,
        {
            "subgraphIndex": subgraph_index,
            "inputs": graph.inputs,
            "outputs": graph.outputs,
            "debugMetadataIndex": subgraph.debugMetadataIndex,
        },
    )
    result = onnx.helper.make_model(
        onnx_graph,
        ir_version=10,
        opset_imports=[onnx.helper.make_opsetid(_DOMAIN, 1)],
        producer_name="TICO",
        doc_string="Circle graph exported for inspection in Netron.",
    )
    _metadata(
        result,
        {
            "description": decode_text(model.description),
            "version": model.version,
            "subgraphCount": document.subgraph_count,
            "operatorCodes": opcodes,
            "metadataBuffer": model.metadataBuffer,
            "metadata": model.metadata,
            "signatureDefs": model.signatureDefs,
            "buffers": [
                {
                    "index": i,
                    "offset": buffer.offset,
                    "size": buffer.size,
                    "inlineBytes": len(buffer.data) if buffer.data is not None else 0,
                }
                for i, buffer in enumerate(buffers)
            ],
        },
    )
    return result
