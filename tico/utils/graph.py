# Portions of this file are adapted from code originally authored by
# Meta Platforms, Inc. and affiliates, licensed under the BSD-style
# license found in the LICENSE file in the root directory of their source tree.

# Copyright (c) 2025 Samsung Electronics Co., Ltd. All Rights Reserved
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

import importlib.util
import inspect
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import torch.fx
import torch
from torch.export import ExportedProgram
from torch.export.exported_program import InputKind, InputSpec, TensorArgument
from torch.fx.passes.graph_drawer import FxGraphDrawer

from tico.serialize.quant_param import QPARAM_KEY
from tico.utils.utils import get_fake_mode


def is_torch_param(node: torch.fx.Node, ep: ExportedProgram):
    assert node.op == "placeholder"

    return node.name in ep.graph_signature.inputs_to_parameters


def is_torch_buffer(node: torch.fx.Node, ep: ExportedProgram):
    assert node.op == "placeholder"

    return node.name in ep.graph_signature.inputs_to_buffers


def get_torch_param_value(node: torch.fx.Node, ep: ExportedProgram):
    assert isinstance(node, torch.fx.Node)
    assert node.op == "placeholder"
    assert (
        node.name in ep.graph_signature.inputs_to_parameters
    ), "Node {node.name} is not in the parameters"  # FIX CALLER UNLESS

    param_name = ep.graph_signature.inputs_to_parameters[node.name]
    named_params = dict(ep.named_parameters())
    assert param_name in named_params

    return named_params[param_name].data


def get_torch_buffer_value(node: torch.fx.Node, ep: ExportedProgram):
    assert isinstance(node, torch.fx.Node)
    assert node.op == "placeholder"
    assert (
        node.name in ep.graph_signature.inputs_to_buffers
    ), "Node {node.name} is not in the buffers"  # FIX CALLER UNLESS

    buf_name = ep.graph_signature.inputs_to_buffers[node.name]
    named_buf = dict(ep.named_buffers())
    assert buf_name in named_buf

    return named_buf[buf_name]


def get_first_user_input(exported_program: ExportedProgram) -> Optional[torch.fx.Node]:
    """Returns the first user input node in the graph."""
    first_user_input: Optional[torch.fx.Node] = None
    graph_module = exported_program.graph_module
    graph: torch.fx.Graph = graph_module.graph
    for node in graph.nodes:
        if (
            node.op == "placeholder"
            and node.name in exported_program.graph_signature.user_inputs
        ):
            first_user_input = node
            break

    return first_user_input


def generate_fqn(prefix: str, exported_program: ExportedProgram):
    """
    Generate fully-qualized name for constants.

    This function prevents `exported_program.constants` from having duplicate keys.
    """
    cnt = len(exported_program.constants)
    while True:
        if f"{prefix}{cnt}" in exported_program.constants:
            cnt += 1
            continue
        break
    return f"{prefix}{cnt}"


def create_input_spec(node, input_kind: InputKind):
    """
    @ref https://pytorch.org/docs/stable/export.ir_spec.html#placeholder
    """
    if input_kind == InputKind.CONSTANT_TENSOR:
        return InputSpec(
            kind=InputKind.CONSTANT_TENSOR,
            arg=TensorArgument(name=node.name),
            target=node.target,  # type: ignore[arg-type]
            persistent=True,
        )
    else:
        raise NotImplementedError("NYI")


def validate_input_specs(exported_program):
    name_to_spec_dict = {
        s.arg.name: s for s in exported_program.graph_signature.input_specs
    }

    for node in exported_program.graph.nodes:
        if node.op != "placeholder":
            continue

        if node.name not in name_to_spec_dict:
            raise RuntimeError(
                "Placeholder node {node.name} does not have corresponding input spec!"
            )


def add_placeholder(
    exported_program: ExportedProgram,
    tensor: torch.Tensor,
    prefix: str,
) -> torch.fx.Node:
    """
    Add a placeholder to the graph and update the exported program.
    """
    fqn_name = generate_fqn(prefix, exported_program)

    # Get fake mode before adding placeholder
    fake_mode = get_fake_mode(exported_program)

    first_user_input = get_first_user_input(exported_program)
    if not first_user_input:
        # Placeholder nodes must be the first N nodes in the nodes list of a graph.
        # Therefore, insert the newly created placeholders at the start of the node list.
        assert exported_program.graph.nodes
        first_node = list(exported_program.graph.nodes)[0]
        first_user_input = first_node

    # Add a placeholder to the graph.
    with exported_program.graph.inserting_before(first_user_input):
        const_node = exported_program.graph.placeholder(fqn_name)

    const_node.meta["val"] = fake_mode.from_tensor(tensor, static_shapes=True)
    const_node.meta["val"].constant = tensor

    # Add a new constant to the exported program.
    exported_program.constants[const_node.name] = tensor

    # Use update (instead of append) if this assert is violated
    assert const_node.name not in [
        s.arg.name for s in exported_program.graph_signature.input_specs
    ]

    # Append the new input spec.
    exported_program.graph_signature.input_specs.append(
        create_input_spec(const_node, InputKind.CONSTANT_TENSOR)
    )

    # Get old input specs
    name_to_spec_dict = {
        s.arg.name: s for s in exported_program.graph_signature.input_specs
    }

    # Add the new constants to input specs dict.
    name_to_spec_dict.update(
        {const_node.name: create_input_spec(const_node, InputKind.CONSTANT_TENSOR)}
    )

    # Generate new input spec *in the same order of nodes*
    # IMPORTANT Input specs and their placeholder nodes must have the same order.
    new_input_specs = []
    for node in exported_program.graph.nodes:
        if node.op != "placeholder":
            continue
        new_input_specs.append(name_to_spec_dict[node.name])
    exported_program.graph_signature.input_specs = new_input_specs

    return const_node


def is_single_value_tensor(t: torch.Tensor):
    if len(t.size()) == 0:
        return True
    if len(t.size()) == 1 and t.size()[0] == 1:
        return True

    return False


def get_module_name_chain(node: Optional[torch.fx.Node]) -> str:
    """
    Returns a slash-separated string of module names representing the
    hierarchical path of the FX node within the original model.

    If the node has no `nn_module_stack` metadata, "unknown" is returned.

    Example:
        "encoder/layer1/linear"

    Parameters
    ----------
    node: torch.fx.Node
        A node from an ExportedProgram graph.

    Returns
    -------
    str
        A human-readable string that describes the full module path.
    """
    if node is None:
        return "unknown"
    # Let's prefix "tico" for graph inputs
    if node.op == "placeholder" and "nn_module_stack" not in node.meta:
        return "tico"

    assert isinstance(node, torch.fx.Node)
    stack = node.meta.get("nn_module_stack")
    if stack:
        assert isinstance(stack, dict)
        # Retrieving the last element is enough.
        return next(reversed(stack.values()))[1]
    else:
        return "unknown"


def create_node(
    graph: torch.fx.Graph,
    target: torch._ops.OpOverload | torch._ops.OpOverloadPacket,
    args: Optional[Tuple[Any, ...]] = None,
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    origin: Optional[torch.fx.Node] = None,
) -> torch.fx.Node:
    """
    Insert a new node into graph and propagate metadata from *origin*.

    Parameters
    ----------
    graph : torch.fx.Graph
        The graph that will own the newly-created node.

    target : torch._ops.OpOverload | torch._ops.OpOverloadPacket
        The op to call (e.g. `torch.add` or "call_function" target).

    args : Tuple[Any, ...], optional
        Positional arguments for the new node.

    kwargs : Dict[str, Any], optional
        Keyword arguments for the new node.

    origin : torch.fx.Node, optional
        If given, every key in `origin.meta` **except** "val" is copied
        onto the new node.  "val" is recomputed from *args* /*kwargs* using
        the internal meta-inference helper.

    Returns
    -------
    torch.fx.Node
        The freshly inserted node with fully-populated `.meta`.
    """
    new_node = graph.call_function(target, args=args, kwargs=kwargs)
    if origin:
        assert isinstance(origin, torch.fx.Node), type(origin)
        # Propagate "nn_module_stack" to retain the originating module context
        #  for meaningful node names.
        if "nn_module_stack" in origin.meta:
            new_node.meta["nn_module_stack"] = origin.meta["nn_module_stack"]

    return new_node


_SESSION_DIR = None
_FX_SOURCE_COMMENT = re.compile(
    r"(?: #)? (?:File: .+?:\d+ in .+|No stacktrace found for following nodes)$"
)


def get_tico_temp_dir():
    global _SESSION_DIR
    if _SESSION_DIR is None:
        base_dir = Path.cwd() / ".tico_tmp"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        _SESSION_DIR = base_dir / f"session_{timestamp}"
        _SESSION_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Visualizations will be saved to: {_SESSION_DIR}")

    return _SESSION_DIR


def _format_fx_dump_value(value: Any) -> str:
    """Format graph arguments and value metadata without reading tensor data."""
    if isinstance(value, torch.fx.Node):
        return f"%{value.name}"
    if isinstance(value, torch.Tensor):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype})"
    if isinstance(value, tuple):
        items = ", ".join(_format_fx_dump_value(item) for item in value)
        suffix = "," if len(value) == 1 else ""
        return f"({items}{suffix})"
    if isinstance(value, list):
        items = ", ".join(_format_fx_dump_value(item) for item in value)
        return f"[{items}]"
    if isinstance(value, dict):
        items = ", ".join(
            f"{key!r}: {_format_fx_dump_value(item)}" for key, item in value.items()
        )
        return f"{{{items}}}"
    if isinstance(value, slice):
        start = _format_fx_dump_value(value.start)
        stop = _format_fx_dump_value(value.stop)
        step = _format_fx_dump_value(value.step)
        return f"slice({start}, {stop}, {step})"
    return repr(value)


def _remove_fx_source_comments(source: str) -> str:
    lines = []
    for line in source.split("\n"):
        if line.lstrip().startswith("#"):
            # PyTorch can append the source location to a qparam comment.
            line = _FX_SOURCE_COMMENT.sub("", line)
            if line.strip() == "#":
                continue
        lines.append(line)
    return "\n".join(lines)


class FXGraphDumper:
    """Write numbered text snapshots and Python listings for one conversion."""

    def __init__(self, directory: str, *, include_source: bool = True):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="run_", dir=root))
        self._next_index = 0
        self._include_source = include_source
        self._supports_additional_meta = (
            "additional_meta"
            in inspect.signature(torch.fx.GraphModule.print_readable).parameters
        )

    def snapshot(
        self,
        name: str,
        exported_program: ExportedProgram,
        *,
        round_number: Optional[int] = None,
        reported_modified: Optional[bool] = None,
    ) -> None:
        path = self.directory / f"{self._next_index:06d}_{name}.txt"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(f"{name}\n")
            if round_number is not None:
                stream.write(f"Pass manager round: {round_number}\n")
                stream.write(f"Reported modified: {reported_modified}\n")

            stream.write("\nFX graph\n")
            for node in exported_program.graph.nodes:
                args = _format_fx_dump_value(node.args)
                kwargs = _format_fx_dump_value(node.kwargs)
                stream.write(
                    f"%{node.name} = {node.op}[{node.target}]"
                    f"(args={args}, kwargs={kwargs})\n"
                )
                if "val" in node.meta:
                    value = _format_fx_dump_value(node.meta["val"])
                    stream.write(f"  val: {value}\n")
                if QPARAM_KEY in node.meta:
                    stream.write(f"  qparam: {node.meta[QPARAM_KEY]}\n")

            stream.write(f"\nGraph signature\n{exported_program.graph_signature}\n")
            stream.write(f"\nRange constraints\n{exported_program.range_constraints}\n")

        graph_module = exported_program.graph_module
        if self._supports_additional_meta:
            source = graph_module.print_readable(
                print_output=False, additional_meta=[QPARAM_KEY]
            )
        else:
            source = graph_module.print_readable(print_output=False)
        if not self._include_source:
            source = _remove_fx_source_comments(source)
        with path.with_suffix(".py").open("x", encoding="utf-8") as stream:
            stream.write(source)

        self._next_index += 1

    def after_pass(
        self,
        phase: str,
        exported_program: ExportedProgram,
        pass_name: str,
        round_number: int,
        reported_modified: bool,
    ) -> None:
        self.snapshot(
            f"{phase}_{pass_name}",
            exported_program,
            round_number=round_number,
            reported_modified=reported_modified,
        )


def save_fx_graph_as_png(exported_program, file_name="fx_graph"):
    """
    Visualize FX Graph and save in temporary folder as png.

    Args:
        exported_program: graph module to draw
        postfix (str): user-defined image file postfix
    """

    if importlib.util.find_spec("pydot") is None:
        raise ImportError("'pydot' package is required. Try: 'pip install pydot'")

    try:
        graph_module = getattr(exported_program, "graph_module", exported_program)
        drawer = FxGraphDrawer(graph_module, "torch_ir_graph")

        save_path = os.path.join(get_tico_temp_dir(), f"{file_name}.png")
        dot_graph = drawer.get_dot_graph()
        dot_graph.write_png(save_path)

        print(f"Graph image is saved: {save_path}")

    except Exception as e:
        raise RuntimeError(f"Error occured while saving graph image: {e}")
