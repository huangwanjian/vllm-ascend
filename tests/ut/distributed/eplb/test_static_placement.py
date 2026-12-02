# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json

import pytest
import torch
from torch import nn
from vllm.distributed.eplb.eplb_state import EplbState

from vllm_ascend.distributed.eplb.static_placement import (
    StaticPlacementMapping,
    build_static_placement_mapping,
    install_logical_to_physical,
    load_static_placement,
)

NUM_EXPERTS = 8
EP_SIZE = 2
EXPERTS_PER_RANK = NUM_EXPERTS // EP_SIZE


def _write_table(tmp_path, layers, num_layers=None, name="placement.json"):
    table = {
        "moe_layer_count": len(layers) if num_layers is None else num_layers,
        "layer_list": [
            {
                "device_list": [
                    {"device_expert": [int(e) for e in layer[r * EXPERTS_PER_RANK : (r + 1) * EXPERTS_PER_RANK]]}
                    for r in range(EP_SIZE)
                ]
            }
            for layer in layers
        ],
    }
    path = tmp_path / name
    path.write_text(json.dumps(table))
    return str(path)


def _default_expert_mapping(num_experts=NUM_EXPERTS):
    """Stand-in for fused_moe_make_expert_params_mapping: reads the same upstream seam."""
    physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(num_experts, 0)
    return [
        (f"experts.routed_experts.w13_{shard}", f"experts.{physical_to_logical[p]}.{proj}.", p, shard)
        for p in range(num_experts)
        for shard, proj in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj"))
    ]


def test_load_static_placement_returns_per_layer_permutations(tmp_path):
    swapped = [1, 0] + list(range(2, NUM_EXPERTS))
    path = _write_table(tmp_path, [swapped, list(range(NUM_EXPERTS))])
    placements = load_static_placement(path, NUM_EXPERTS, EP_SIZE, num_moe_layers=3)
    assert len(placements) == 3, "layers the table does not cover must be filled with the default order"
    assert placements[0] == swapped
    assert placements[1] == list(range(NUM_EXPERTS))
    assert placements[2] == list(range(NUM_EXPERTS))


@pytest.mark.parametrize(
    "layers, num_layers, num_experts, ep_size, match",
    [
        ([[0, 0] + list(range(2, NUM_EXPERTS))], None, NUM_EXPERTS, EP_SIZE, "permutation"),
        ([list(range(NUM_EXPERTS))] * 2, None, NUM_EXPERTS, 3, "divisible by ep_size"),
    ],
)
def test_load_static_placement_rejects_bad_tables(tmp_path, layers, num_layers, num_experts, ep_size, match):
    path = _write_table(tmp_path, layers, num_layers=num_layers)
    with pytest.raises(ValueError, match=match):
        load_static_placement(path, num_experts, ep_size, num_moe_layers=1)


def test_load_static_placement_rejects_layer_count_mismatch(tmp_path):
    path = _write_table(tmp_path, [list(range(NUM_EXPERTS))], num_layers=2)  # declares 2 layers, lists 1
    with pytest.raises(ValueError, match="declares 2 MoE layers"):
        load_static_placement(path, NUM_EXPERTS, EP_SIZE, num_moe_layers=2)


def test_load_static_placement_rejects_wrong_per_rank_count(tmp_path):
    table = {
        "moe_layer_count": 1,
        "layer_list": [{"device_list": [{"device_expert": [0, 1, 2, 3, 4]}, {"device_expert": [5, 6, 7]}]}],
    }
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="expected 4 experts, found 5"):
        load_static_placement(str(path), NUM_EXPERTS, EP_SIZE, num_moe_layers=1)


def test_load_static_placement_rejects_more_layers_than_model(tmp_path):
    path = _write_table(tmp_path, [list(range(NUM_EXPERTS))] * 2)
    with pytest.raises(ValueError, match="covers 2 layers"):
        load_static_placement(path, NUM_EXPERTS, EP_SIZE, num_moe_layers=1)


def test_static_placement_mapping_swaps_only_the_placed_layer():
    default = _default_expert_mapping()
    swapped = [1, 0] + list(range(2, NUM_EXPERTS))
    mapping = build_static_placement_mapping(default, [swapped, list(range(NUM_EXPERTS))], _default_expert_mapping)
    assert isinstance(mapping, StaticPlacementMapping) and mapping.uses_static_placement
    layer0_weight_name = "model.layers.0.mlp.experts.0.gate_proj.weight"
    layer0 = {entry[2]: entry[1] for entry in mapping.for_weight_name(layer0_weight_name) if entry[3] == "w1"}
    # Physical slot 0 now receives checkpoint expert 1, and slot 1 receives expert 0.
    assert layer0[0] == "experts.1.gate_proj."
    assert layer0[1] == "experts.0.gate_proj."
    assert layer0[2] == "experts.2.gate_proj."
    assert mapping.for_weight_name("model.layers.1.mlp.experts.0.gate_proj.weight") is default
    assert mapping.for_weight_name("model.layers.2.mlp.experts.0.gate_proj.weight") is default
    assert mapping.for_weight_name("mtp.0.experts.0.gate_proj.weight") is default


def test_static_placement_mapping_inactive_is_a_passthrough():
    default = _default_expert_mapping()
    mapping = build_static_placement_mapping(default, [list(range(NUM_EXPERTS))], _default_expert_mapping)
    assert not mapping.uses_static_placement
    assert mapping.for_weight_name("model.layers.0.mlp.experts.3.gate_proj.weight") is default
    assert mapping.for_weight_name("anything") is default


def test_hook_forwards_when_no_override_is_active():
    default = _default_expert_mapping()
    build_static_placement_mapping(default, [[1, 0] + list(range(2, NUM_EXPERTS))], _default_expert_mapping)
    forwarded = EplbState.build_initial_global_physical_to_logical_map(NUM_EXPERTS, 0)
    assert list(forwarded) == list(range(NUM_EXPERTS))


class _FakeRoutedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(EXPERTS_PER_RANK, dtype=torch.float32))
        self.log2phy = None


def test_install_logical_to_physical_sets_the_inverse_table():
    modules = [_FakeRoutedExperts(), _FakeRoutedExperts(), _FakeRoutedExperts()]
    swapped = [1, 0] + list(range(2, NUM_EXPERTS))
    remapped = install_logical_to_physical(modules, [swapped, list(range(NUM_EXPERTS))])
    assert remapped == 1
    logical_to_physical = modules[0].log2phy
    assert logical_to_physical is not None and logical_to_physical.dtype == torch.int32
    # Expert 0 now lives in physical slot 1 and expert 1 in slot 0.
    assert logical_to_physical.tolist() == [1, 0] + list(range(2, NUM_EXPERTS))
    assert modules[1].log2phy is None and modules[2].log2phy is None


def test_install_logical_to_physical_handles_layer_short_placements():
    modules = [_FakeRoutedExperts(), _FakeRoutedExperts()]
    swapped = [1, 0] + list(range(2, NUM_EXPERTS))
    # The placement covers one layer; the module beyond it keeps the default order.
    assert install_logical_to_physical(modules[:1], [swapped]) == 1
    assert modules[1].log2phy is None
