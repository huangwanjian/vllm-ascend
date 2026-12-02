# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Static expert placement for the Model Runner V2 weight loader.

``additional_config.eplb_config.expert_map_path`` names a JSON table that places every
routed expert on a chosen rank and slot. The table is a permutation of
``0 .. num_experts - 1``: no expert is added or removed, so per-rank expert counts, the
symmetric buffers and the HCCL buffers stay exactly the same, and no memory beyond the
model itself is needed. Weights are loaded straight into the permuted slots, and routing
maps each logical expert id to its slot through the logical-to-physical table the router
already consults. Nothing moves at runtime -- unlike upstream EPLB this mode never
rearranges weights, so it does not reserve movement buffers.

The JSON layout is the one the removed Model Runner V1 static EPLB used::

    {"moe_layer_count": <int>,
     "layer_list": [{"device_list": [{"device_expert": [logical expert ids in slot order]}]}]}

``layer_list[i].device_list[r].device_expert[s]`` is the logical expert that occupies
slot ``s`` of expert-parallel rank ``r`` in MoE layer ``i``. The flattened
``(rank, slot)`` order is the global physical expert id.

Why a permutation matters: the A2 MegaMoe kernel dispatches by slot index -- all ranks
move the experts that share a slot together, and each such column costs one round of
cross-rank synchronization. Grouping the busiest experts of a layer into the same slots
keeps that per-column cost low. Because a placement only reorders slots, it cannot
change model outputs; only the execution time changes.
"""

import contextlib
import contextvars
import json
import re
from collections.abc import Callable, Sequence

import torch
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.logger import init_logger

logger = init_logger(__name__)

MOE_LAYER_COUNT_KEY = "moe_layer_count"
LAYER_LIST_KEY = "layer_list"
DEVICE_LIST_KEY = "device_list"
DEVICE_EXPERT_KEY = "device_expert"
LAYER_INDEX_PATTERN = re.compile(r"\.layers\.(\d+)\.")

# Per-context override consumed by the hook below. The hook is installed once, on the
# first static placement; afterwards it only forwards, so its lifetime equals the process
# lifetime. The context variable keeps the override local to one layer's mapping build and
# safe for the concurrent load paths vLLM may use.
_PHYSICAL_TO_LOGICAL_OVERRIDE: contextvars.ContextVar[Sequence[int] | None] = contextvars.ContextVar(
    "vllm_ascend_static_expert_placement", default=None
)
_HOOK_MARKER = "_vllm_ascend_static_expert_placement_hook"


def load_static_placement(
    path: str,
    num_experts: int,
    ep_size: int,
    num_moe_layers: int,
) -> list[list[int]]:
    """Load and validate a static placement table.

    Returns one ``physical slot -> logical expert id`` list per MoE layer. Layers the
    table does not cover keep the default placement (``0 .. num_experts - 1``).

    Raises:
        ValueError: the table is not a permutation of all experts, its per-rank expert
            count does not match ``num_experts // ep_size``, or it covers more layers
            than the model has.
    """
    if num_experts % ep_size:
        raise ValueError(
            f"Static expert placement needs num_experts ({num_experts}) to be divisible by ep_size ({ep_size})."
        )
    experts_per_rank = num_experts // ep_size
    with open(path) as f:
        table = json.load(f)
    layer_list = table[LAYER_LIST_KEY]
    if len(layer_list) > num_moe_layers:
        raise ValueError(
            f"Static expert placement table {path} covers {len(layer_list)} layers, "
            f"but the model has {num_moe_layers} MoE layers."
        )
    expected_count = table.get(MOE_LAYER_COUNT_KEY, len(layer_list))
    if expected_count != len(layer_list):
        raise ValueError(
            f"Static expert placement table {path} declares {expected_count} MoE layers "
            f"but lists {len(layer_list)}."
        )
    identity = list(range(num_experts))
    placements: list[list[int]] = []
    for layer_idx, layer in enumerate(layer_list):
        device_list = layer[DEVICE_LIST_KEY]
        if len(device_list) != ep_size:
            raise ValueError(
                f"Static expert placement table {path}, layer {layer_idx}: expected {ep_size} ranks, "
                f"found {len(device_list)}."
            )
        placement: list[int] = []
        for rank, device in enumerate(device_list):
            device_experts = device[DEVICE_EXPERT_KEY]
            if len(device_experts) != experts_per_rank:
                raise ValueError(
                    f"Static expert placement table {path}, layer {layer_idx}, rank {rank}: expected "
                    f"{experts_per_rank} experts, found {len(device_experts)}."
                )
            placement.extend(int(expert) for expert in device_experts)
        if sorted(placement) != identity:
            raise ValueError(
                f"Static expert placement table {path}, layer {layer_idx}: the placement must be a "
                "permutation of all routed experts (no expert added, dropped or duplicated)."
            )
        placements.append(placement)
    placements.extend(identity[:] for _ in range(num_moe_layers - len(placements)))
    return placements


class StaticPlacementMapping:
    """Expert-parameter mappings, keyed by layer when a static placement is active.

    ``for_weight_name`` returns the mapping list that belongs to the layer named in a
    checkpoint weight name, or the default mapping for every layer when the placement is
    inactive (the default path never matches the layer pattern).
    """

    def __init__(
        self,
        default_mapping: list[tuple[str, str, int, str]],
        per_layer_mapping: dict[int, list[tuple[str, str, int, str]]],
    ):
        self._default_mapping = default_mapping
        self._per_layer_mapping = per_layer_mapping

    @property
    def uses_static_placement(self) -> bool:
        return bool(self._per_layer_mapping)

    def for_weight_name(self, weight_name: str) -> list[tuple[str, str, int, str]]:
        if not self._per_layer_mapping:
            return self._default_mapping
        found = LAYER_INDEX_PATTERN.search(weight_name)
        if found is None:
            return self._default_mapping
        return self._per_layer_mapping.get(int(found.group(1)), self._default_mapping)


def _install_physical_to_logical_hook() -> None:
    """Let one layer's mapping build see a custom physical-to-logical table.

    ``RoutedExperts.build_expert_params_mapping`` derives ``physical -> checkpoint
    expert`` from ``EplbState.build_initial_global_physical_to_logical_map``, which only
    takes counts. Replacing that static method is the only seam that lets a caller supply
    a per-layer placement without duplicating the upstream mapping code. The replacement
    forwards to the original unless a context variable is set, so every other user of the
    method is unaffected.
    """
    original = EplbState.build_initial_global_physical_to_logical_map
    if getattr(original, _HOOK_MARKER, False):
        return

    def build_physical_to_logical(*args, **kwargs):
        override = _PHYSICAL_TO_LOGICAL_OVERRIDE.get()
        if override is not None:
            return list(override)
        return original(*args, **kwargs)

    setattr(build_physical_to_logical, _HOOK_MARKER, True)
    EplbState.build_initial_global_physical_to_logical_map = staticmethod(build_physical_to_logical)


@contextlib.contextmanager
def _physical_to_logical(placement: Sequence[int]):
    token = _PHYSICAL_TO_LOGICAL_OVERRIDE.set(list(placement))
    try:
        yield
    finally:
        _PHYSICAL_TO_LOGICAL_OVERRIDE.reset(token)


def build_static_placement_mapping(
    default_mapping: list[tuple[str, str, int, str]],
    placements: list[list[int]],
    build_expert_mapping: Callable[[], list[tuple[str, str, int, str]]],
) -> StaticPlacementMapping:
    """Build per-layer expert-parameter mappings from a static placement.

    ``build_expert_mapping`` must rebuild the model's default expert mapping (the same
    call that produced ``default_mapping``). Layers whose placement equals the default
    one reuse ``default_mapping`` as-is.
    """
    _install_physical_to_logical_hook()
    identity = list(range(len(placements[0]))) if placements else []
    per_layer: dict[int, list[tuple[str, str, int, str]]] = {}
    for layer_idx, placement in enumerate(placements):
        if list(placement) == identity:
            continue
        with _physical_to_logical(placement):
            per_layer[layer_idx] = build_expert_mapping()
    logger.info(
        "Static expert placement: %d of %d MoE layers remapped, %d experts per layer.",
        len(per_layer),
        len(placements),
        len(identity),
    )
    return StaticPlacementMapping(default_mapping, per_layer)


def install_logical_to_physical(routed_expert_modules: Sequence[torch.nn.Module], placements: list[list[int]]) -> int:
    """Give each routed-expert module its logical-to-physical table.

    The router multiplies every selected logical expert id through ``log2phy``, so this is
    the only routing change static placement needs. Modules whose layer keeps the default
    placement are left untouched (``log2phy`` stays ``None``).

    Returns the number of modules that received a table.
    """
    identity = list(range(len(placements[0]))) if placements else []
    remapped = 0
    for layer_idx, module in enumerate(routed_expert_modules):
        placement = placements[layer_idx] if layer_idx < len(placements) else identity
        if list(placement) == identity:
            continue
        logical_to_physical = [0] * len(placement)
        for physical, logical in enumerate(placement):
            logical_to_physical[logical] = physical
        device = next((parameter.device for parameter in module.parameters()), None)
        module.log2phy = torch.tensor(logical_to_physical, dtype=torch.int32, device=device)
        remapped += 1
    return remapped
