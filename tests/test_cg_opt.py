"""GULP-style CG/BFGS/LBFGS optimiser ported to gpevo.uspexkit.cg_opt."""
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from gpevo.uspexkit.cg_opt import cg_opt, _Problem, _CG, _BFGS, _LBFGS, _OPTIMIZERS


@pytest.fixture
def atoms():
    a = Atoms('Cu4', positions=[[0, 0, 0], [2.6, 0, 0],
                                [0, 2.6, 0], [0, 0, 2.6]],
              cell=[8, 8, 8], pbc=True)
    a.rattle(0.15, seed=0)
    return a


def test_variable_space_gradient(atoms):
    """Energy/gradient in (frac, strain) space is self-consistent."""
    p = _Problem(atoms, EMT())
    x = np.concatenate([atoms.get_scaled_positions().ravel(), np.zeros(6)])
    f, g = p.energy_gradient(x)
    assert np.isfinite(f)
    assert g.shape == (p.nvar,)
    eps = 1e-6
    # check a few components of each block by finite differences
    for k in [0, 1, 4, 3 * len(atoms) + 0, 3 * len(atoms) + 5]:
        xp = x.copy(); xp[k] += eps
        xm = x.copy(); xm[k] -= eps
        fp, _ = p.energy_gradient(xp)
        fm, _ = p.energy_gradient(xm)
        num = (fp - fm) / (2 * eps)
        assert abs(g[k] - num) < 1e-4, (k, g[k], num)


@pytest.mark.parametrize('name', ['cg', 'bfgs', 'lbfgs'])
def test_optimizers_reduce_energy(atoms, name):
    """All three optimizers lower the energy and stop at finite steps."""
    e0 = atoms.copy()
    e0.calc = EMT()
    e0.get_potential_energy()
    result = cg_opt(atoms, calculator=EMT(), optimizer=name,
                    eps=1e-4, max_step=30, stepmax=0.2)
    check = result.copy(); check.calc = EMT()
    e1 = check.get_potential_energy()
    assert e1 < e0.get_potential_energy() - 1e-3
    assert result.calc is None


def test_unknown_optimizer(atoms):
    with pytest.raises(ValueError, match='unknown optimizer'):
        cg_opt(atoms, calculator=EMT(), optimizer='fire')


def test_optimizer_classes():
    assert set(_OPTIMIZERS) == {'cg', 'bfgs', 'lbfgs'}
    assert _OPTIMIZERS['cg'] is _CG
    assert _OPTIMIZERS['bfgs'] is _BFGS
    assert _OPTIMIZERS['lbfgs'] is _LBFGS


def test_gulp_cg_is_default():
    """GULP-style CG is the default backend/optimizer for irff relaxation."""
    import inspect
    from gpevo.cli import _build_parser
    from gpevo.uspexkit.core import calcdata, irff_opt

    sig = inspect.signature(irff_opt)
    assert sig.parameters['backend'].default == 'gulp'
    assert sig.parameters['optimizer'].default == 'cg'

    sig = inspect.signature(calcdata)
    assert sig.parameters['irffBackend'].default == 'gulp'
    assert sig.parameters['irffOptimizer'].default == 'cg'

    args = _build_parser().parse_args(['calcdata', '--c=irff'])
    assert args.irff_backend == 'gulp'
    assert args.irff_optimizer == 'cg'
