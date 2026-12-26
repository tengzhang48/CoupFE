"""The absolute tolerance against a residual with a known rounding floor."""
import numpy as np
import pytest

from coupfe.assembly.assemble import newton_solve
from coupfe.operators.base import Residual, Tangent


class ForceFloor:
    """A unit spring with an ideal root at u=1 and a bounded evaluation floor.

    This deliberately represents finite-precision evaluation, not a new
    mechanical operator. The solution error remains independently bounded.
    """
    floor = 5e-12

    def residual(self,u,state,t,dt):
        value = u[0]-1.
        return Residual(np.array([0]),np.array([value if abs(value)>self.floor else self.floor]))

    def tangent(self,u,state,t,dt):
        return Tangent(np.array([0]),np.array([0]),np.array([1.]))

    def commit(self,u,state,t,dt):
        return state


def test_absolute_tolerance_accepts_bounded_force_floor_without_weakening_default():
    op=ForceFloor()
    args=([op],np.array([1.+1e-6]),None,1,{})
    loose=newton_solve(*args,atol=1e-10,maxit=4,return_info=True)
    strict=newton_solve(*args,maxit=4,return_info=True,on_failure='return')
    assert loose[3].converged
    assert loose[3].final_residual == pytest.approx(op.floor)
    assert abs(loose[0][0]-1.) < 1e-10
    # Control: the default tolerance cannot accept this plateau.
    assert not strict[3].converged


def test_large_residual_is_not_accepted_by_absolute_tolerance():
    op=ForceFloor()
    # maxit=0 checks U0 itself (with maxit=1 the single update lands on the root).
    _,_,_,info=newton_solve([op],np.array([1.1]),None,1,{},atol=1e-10,maxit=0,return_info=True,on_failure='return')
    assert not info.converged and info.final_residual > 1e-10


@pytest.mark.parametrize('atol',[-1.,float('nan'),float('inf')])
def test_invalid_absolute_tolerance_rejected(atol):
    with pytest.raises(ValueError,match='atol'):
        newton_solve([ForceFloor()],np.zeros(1),None,1,{},atol=atol)
