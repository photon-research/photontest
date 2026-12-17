import dataclasses

import numpy as np


def test_flatexpr_construction():
    from photontest.engine.types import FlatExpr

    fx = FlatExpr(
        node_ops=np.array([1], dtype=np.int8),
        node_values=np.array([0.0], dtype=np.float64),
        node_children=np.array([[-1, -1]], dtype=np.int32),
        node_matrix_ids=np.array([-1], dtype=np.int32),
        n_nodes=1,
    )
    assert fx.n_nodes == 1


def test_validate_exit_slots_xor():
    from photontest.engine.types import validate_exit_slots

    assert validate_exit_slots(matrix=object(), ast=None) is True
    assert validate_exit_slots(matrix=None, ast=object()) is True
    assert validate_exit_slots(matrix=None, ast=None) is False
    assert validate_exit_slots(matrix=object(), ast=object()) is False


def test_simulation_state_has_required_attributes():
    from photontest.engine.types import SimulationState

    names = {f.name for f in dataclasses.fields(SimulationState)}
    required = {"exited_this_bar", "exited_any_this_bar", "was_active_prev_close"}
    assert required.issubset(names)

