"""GULP-style geometry optimisation with CG / BFGS / LBFGS.

Port of the direction-update and convergence logic of GULP's ``minimise.F90``
(CG: Polak-Ribiere with direction trimming; BFGS: full lower-triangular
Hessian with unit initial guess; LBFGS: two-loop recursion) and
``lmbfgs.F90``.  The line search is a bracket + quadratic-interpolation
implementation equivalent in role to GULP's ``olinmin``/``mcsrch3``.

Variables follow GULP's ``opti conp stre`` convention: fractional coordinates
(3N) plus the six independent strain components.  Gradients are assembled
from the ASE calculator's analytic forces and stress::

    dE/dfrac_i      = -F_i @ cell.T
    dE/dstrain_ij   = V * stress_ij

so only first derivatives are needed (no Hessian from the calculator).
"""
from __future__ import annotations

import numpy as np

# Voigt order used by ASE (xx, yy, zz, yz, xz, xy) and by GULP's strderv.
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _strain_to_sym(v):
    """6 Voigt strain components -> symmetric 3x3 matrix."""
    e = np.zeros((3, 3), dtype=np.float64)
    for k, (i, j) in enumerate(_VOIGT):
        e[i, j] = e[j, i] = v[k]
    return e


class _Problem:
    """Energy/gradient in the (frac, strain) variable space."""

    def __init__(self, atoms, calculator, pressure=0.0):
        self.atoms = atoms
        if calculator is not None:
            atoms.calc = calculator
        if atoms.calc is None:
            raise ValueError('attach a calculator (e.g. IRFF) before optimisation')
        self.calc = atoms.calc
        self.pressure = float(pressure)
        self.nvar = 3 * len(atoms) + 6
        self.ncall = 0
        self._cell0 = np.asarray(atoms.get_cell(), dtype=np.float64).copy()

    def energy_gradient(self, x):
        """Return (energy, gradient) for variable vector ``x``."""
        atoms = self.atoms
        frac = x[:3 * len(atoms)].reshape(-1, 3)
        strain = x[3 * len(atoms):]
        cell = self._cell0 @ (np.eye(3) + _strain_to_sym(strain))
        atoms.set_cell(cell, scale_atoms=False)
        atoms.set_scaled_positions(frac)
        atoms.calc = self.calc
        e = float(atoms.get_potential_energy())
        f = np.asarray(atoms.get_forces(), dtype=np.float64)
        s = np.asarray(atoms.get_stress(voigt=True), dtype=np.float64)
        V = float(abs(np.linalg.det(cell)))
        g_frac = -(f @ cell.T).ravel()
        g_strain = V * (s - self.pressure)
        # Voigt shear components appear twice in the symmetric strain matrix
        # (e_ij = e_ji = v_k), so dE/dv_k = V*(s_ij + s_ji) = 2*V*s_ij.
        g_strain[3:] *= 2.0
        self.ncall += 1
        return e, np.concatenate([g_frac, g_strain])

    def result(self):
        return self.atoms.copy()


def _line_search(problem, x, f0, g0, direction, alp, stepmax, verbose=False):
    """Bracket + quadratic interpolation, GULP ``olinmin`` equivalent.

    Returns ``(ok, x_new, f_new, g_new, step)``.  ``step`` is the accepted
    step length, carried to the next iteration as GULP's ``alp`` is.
    """
    pnorm = float(np.linalg.norm(direction))
    if pnorm < 1e-14:
        return False, x, f0, g0, alp
    # Normalise the search direction so the step multiplier has units of
    # displacement in the variable space.  Without this, a raw gradient of
    # norm ~2000 forces the line search down to steps of 1e-10 and stalls.
    d = direction / pnorm
    step = min(alp, stepmax)
    if step <= 0.0:
        step = stepmax

    slope = float(np.dot(g0, d))
    if slope >= 0.0:
        return False, x, f0, g0, alp      # not a descent direction

    # trial point; energy and gradient come from the calculator
    def trial(s):
        return problem.energy_gradient(x + s * d)

    # Armijo sufficient-decrease condition (GULP's olinmin accepts a step
    # only if it lowers the energy appreciably along the search direction)
    c1 = 1.0e-4
    for _ in range(30):
        f1, g1 = trial(step)
        if f1 <= f0 + c1 * slope * step:
            return True, x + step * d, f1, g1, step
        step *= 0.5
        if step < 1e-12:
            break
    if verbose:
        print('  line search failed; resetting direction')
    return False, x, f0, g0, alp


class _Optimizer:
    def __init__(self, problem, eps, max_step, stepmax, logfile=None):
        self.p = problem
        self.eps = float(eps)
        self.max_step = int(max_step)
        self.stepmax = float(stepmax)
        self.logfile = logfile
        self.nsteps = 0

    def _log(self, msg):
        if self.logfile is None:
            return
        line = str(msg) + '\n'
        if hasattr(self.logfile, 'write'):
            self.logfile.write(line)
            self.logfile.flush()
        else:
            with open(self.logfile, 'a') as f:
                f.write(line)

    def run(self):
        p = self.p
        x = np.concatenate([p.atoms.get_scaled_positions().ravel(),
                            np.zeros(6)])
        f, g = p.energy_gradient(x)
        alp = 1.0
        self._setup(g)
        for it in range(self.max_step):
            gnorm = np.linalg.norm(g) / p.nvar     # GULP's gnorm convention
            self._log('  step %4d  E = %.9f  |g| = %.6f' % (it, f, gnorm))
            if gnorm < self.eps:
                break
            direction = self._direction(g)
            ok, x_new, f_new, g_new, alp = _line_search(
                p, x, f, g, direction, alp, self.stepmax)
            if not ok:
                # Retry once from steepest descent with a fresh step; if that
                # also fails, stop instead of spinning until max_step.
                self._reset()
                ok, x_new, f_new, g_new, alp = _line_search(
                    p, x, f, g, -g, 1.0, self.stepmax)
                if not ok:
                    self._log('  line search failed twice; stopping')
                    break
            self._update(x, g, x_new, g_new)
            # The next direction differs from this one; GULP rescales the
            # step multiplier by pnlast/pnorm.  Resetting to stepmax (the
            # largest allowed step) lets the next line search choose afresh
            # instead of inheriting a backtracked value that decays to zero.
            alp = self.stepmax
            x, f, g = x_new, f_new, g_new
            self.nsteps = it + 1
        return p.result()


class _CG(_Optimizer):
    """Polak-Ribiere conjugate gradients (GULP minimise.F90:620-648)."""

    def _setup(self, g):
        self.gprev = None
        self.dprev = None
        self.pnlast = np.inf

    def _direction(self, g):
        if self.gprev is None:
            d = -g
        else:
            denom = float(np.dot(self.gprev, self.gprev))
            beta = (float(np.dot(g, g - self.gprev)) / denom
                    if denom > 1e-30 else 0.0)
            beta = max(beta, 0.0)          # PR+ restart
            d = -g + beta * self.dprev
            # PR+ does not by itself guarantee a descent direction; restart
            # from steepest descent when the conjugacy destroys it.
            if float(np.dot(g, d)) >= 0.0:
                d = -g
        # GULP trims the search direction back to 1.5 * previous norm
        pn = float(np.linalg.norm(d))
        if pn > 1.5 * self.pnlast:
            d *= 1.5 * self.pnlast / pn
            pn = 1.5 * self.pnlast
        self.pnlast = pn
        self.gprev = g.copy()
        self.dprev = d.copy()
        return d

    def _update(self, x, g, x_new, g_new):
        pass

    def _reset(self):
        self.gprev = None
        self.dprev = None
        self.pnlast = np.inf


class _BFGS(_Optimizer):
    """Full-Hessian BFGS with unit initial guess (GULP bfgs update)."""

    def _setup(self, g):
        self.H = np.eye(self.p.nvar)

    def _direction(self, g):
        return -self.H @ g

    def _update(self, x, g, x_new, g_new):
        s = x_new - x
        y = g_new - g
        sy = float(np.dot(s, y))
        if sy < 1e-12:
            return
        Hy = self.H @ y
        self.H += (np.outer(s + Hy, s) / sy -
                   np.outer(self.H @ s, y) / sy)
        # symmetrise to avoid drift
        self.H = 0.5 * (self.H + self.H.T)

    def _reset(self):
        self.H = np.eye(self.p.nvar)


class _LBFGS(_Optimizer):
    """Limited-memory BFGS two-loop recursion (GULP lmbfgssub)."""

    def __init__(self, problem, eps, max_step, stepmax, logfile=None, m=5):
        super().__init__(problem, eps, max_step, stepmax, logfile)
        self.m = int(m)

    def _setup(self, g):
        self.slist = []
        self.ylist = []
        self.rholist = []

    def _direction(self, g):
        q = g.copy()
        alphas = []
        for s, y, rho in zip(reversed(self.slist), reversed(self.ylist),
                             reversed(self.rholist)):
            a = rho * float(np.dot(s, q))
            alphas.append(a)
            q -= a * y
        if self.slist:
            s, y = self.slist[-1], self.ylist[-1]
            gamma = float(np.dot(s, y)) / float(np.dot(y, y))
        else:
            gamma = 1.0
        r = gamma * q
        for (s, y, rho), a in zip(zip(self.slist, self.ylist, self.rholist),
                                  reversed(alphas)):
            beta = rho * float(np.dot(y, r))
            r += (a - beta) * s
        return -r

    def _update(self, x, g, x_new, g_new):
        s = x_new - x
        y = g_new - g
        sy = float(np.dot(s, y))
        if sy < 1e-12:
            return
        self.slist.append(s)
        self.ylist.append(y)
        self.rholist.append(1.0 / sy)
        if len(self.slist) > self.m:
            self.slist.pop(0)
            self.ylist.pop(0)
            self.rholist.pop(0)

    def _reset(self):
        self.slist, self.ylist, self.rholist = [], [], []


_OPTIMIZERS = {'cg': _CG, 'bfgs': _BFGS, 'lbfgs': _LBFGS}


def cg_opt(atoms, calculator=None, optimizer='bfgs', eps=0.05,
           max_step=500, stepmax=0.2, pressure=0.0,
           logfile=None):
    """Relax a structure with a GULP-style CG / BFGS / LBFGS optimiser.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure to relax; a copy is returned with the calculator detached.
    calculator : ASE Calculator, optional
        Usually ``irff.irff.IRFF``; any calculator with forces + stress works.
    optimizer : {'cg', 'bfgs', 'lbfgs'}
        Direction update, mirroring GULP's ``conj`` / ``bfgs`` / ``lbfgs``.
    eps : float
        Gradient tolerance ``sqrt(sum(g^2))/nvar`` (GULP ``gtol``).
    max_step : int
        Maximum number of optimisation steps (GULP ``maxcyc``).
    stepmax : float
        Maximum step length (GULP ``stepmax``).
    pressure : float
        External hydrostatic pressure in eV/Ang^3.
    """
    name = str(optimizer).lower()
    if name not in _OPTIMIZERS:
        raise ValueError('unknown optimizer %r; choose from %s'
                         % (optimizer, sorted(_OPTIMIZERS)))
    atoms = atoms.copy()
    atoms.calc = calculator
    problem = _Problem(atoms, calculator, pressure=pressure)
    opt = _OPTIMIZERS[name](problem, eps, max_step, stepmax, logfile=logfile)
    result = opt.run()
    result.calc = None
    return result
