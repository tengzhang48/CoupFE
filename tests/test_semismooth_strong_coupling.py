import numpy as np
import pytest
from scipy.sparse import csc_matrix

from coupfe.operators.contact_semismooth import SemismoothFrictionSolver, solve_friction_semismooth


K = csc_matrix([[1.0, -3.3], [-3.3, 20.0]])
MU = 0.3
OPTIONS = dict(contact_tan_dofs=[0], normal_dofs=[1], mu=MU)
PATH = ([0.0, 0.0, 1.0], [0.5, -0.24, 0.8], [0.5, 0.1, 1.0], [0.1, 0.3, 1.0])
STATE_TOL = 2e-9
RESIDUAL_TOL = 1e-10


def _force(u, p, normal):
    return K @ [u, 0.0] - [p, normal]


def _state(result):
    return np.array([result.U[0], result.p[0], result.N[0]])


def _residual(result, force, ref=0.0):
    reaction = K @ result.U - force
    cap = MU * max(reaction[1], 0.0)
    p = result.p[0]
    return np.hypot(reaction[0] - p, p - np.clip(p - (result.U[0] - ref), -cap, cap))


def test_strongly_coupled_loading_path_matches_exact_coulomb_states():
    semi = SemismoothFrictionSolver(K, fixed_dofs=[1], **OPTIONS)
    previous_u = previous_p = 0.0
    for expected in PATH:
        force = _force(*expected)
        seed = dict(vt_ref=[previous_u], p0=[previous_p])
        result = semi.solve(force, [0.0], **seed)
        actual = _residual(result, force, previous_u)
        assert result.converged
        np.testing.assert_allclose(_state(result), expected, atol=STATE_TOL, rtol=0)
        assert actual <= RESIDUAL_TOL
        assert result.residual == pytest.approx(actual, abs=1e-14)
        previous_u, previous_p = expected[:2]


def test_iteration_limit_reports_the_residual_of_the_returned_state():
    semi = SemismoothFrictionSolver(K, fixed_dofs=[1], **OPTIONS)
    force = _force(*PATH[-1])
    result = semi.solve(force, [0.0], vt_ref=[0.5], p0=[-0.8], maxit=1)
    actual = _residual(result, force, ref=0.5)
    assert actual > RESIDUAL_TOL
    assert not result.converged
    assert result.residual == pytest.approx(actual, abs=1e-14)


@pytest.mark.parametrize("schur", [False, True])
def test_one_shot_solver_includes_the_normal_reaction_in_the_coulomb_jacobian(schur):
    force = _force(*PATH[1])
    result = solve_friction_semismooth(K, force, fixed_dofs=[1], fixed_vals=[0.0], schur=schur, **OPTIONS)
    actual = _residual(result, force)
    assert result.converged
    np.testing.assert_allclose(_state(result), PATH[1], atol=STATE_TOL, rtol=0)
    assert actual <= RESIDUAL_TOL


def test_one_shot_schur_can_stabilize_a_free_bulk_mode_by_sticking():
    K_free_slide = csc_matrix([[0.0, 0.0], [0.0, 1.0]])
    result = solve_friction_semismooth(K_free_slide, [0.1, -1.0], fixed_dofs=[1], fixed_vals=[0.0],
                                       schur=True, r=1.0, **OPTIONS)
    assert result.converged and result.stick[0]
    np.testing.assert_allclose(_state(result), [0.0, -0.1, 1.0], atol=RESIDUAL_TOL, rtol=0)
