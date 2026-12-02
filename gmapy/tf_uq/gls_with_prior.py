"""Generalised least squares with an informative Gaussian prior on the mesh parameters.

`evaluate_gma_database` (gmap_tf) treats the prior cross sections as non-informative, as the
neutron-standards evaluation does.  An evaluation whose physics model supplies a prior mean and
covariance on the energy mesh (for instance a theory-based evaluation where the theory and its
uncertainty are mapped onto the mesh) needs the prior in the fit.  This module provides that:
Gauss-Newton iterations of

    chi2(x) = (y - m(x))^T V(x)^-1 (y - m(x)) + (x - mu)^T P^-1 (x - mu),

where m is gmapy's (tensorflow) compound map, x the adjustable prior parameters, mu and P their
prior mean and covariance, and V(x) the experimental covariance: relative (gmapy convention,
fraction^2) and rescaled by the model prediction, so that it is free of Peelle's Pertinent
Puzzle.  Points listed in `no_ppp_idcs` are rescaled by the data instead (GMA's convention for
SACS); the default rescales every point by the prediction.  V(x) is evaluated at the current
iterate and held fixed within a step, so the iteration converges to the point where the
gradient of chi2 at fixed V vanishes (the usual GLS solution with a prediction-scaled
covariance), not to the minimum of chi2 with V varying.

Returned with the posterior mean and covariance (inverse of J^T V^-1 J + P^-1 at the solution)
is the logarithm of the marginal likelihood of the linearised Gaussian model,

    -2 ln p(y) = chi2_min + ln det V + ln det P + ln det A + const,

which can be used to size unrecognised sources of uncertainty (Capote et al., NDS 163 (2020)
191) by its maximum.  Linear algebra is dense numpy: meant for meshes of a few hundred points.
"""
import numpy as np
import tensorflow as tf
from ..mappings.tf.compound_map_tf import CompoundMap as CompoundMapTF
from ..mappings.tf.restricted_map import RestrictedMap


class GaussianPriorGLS:
    """Prepare the map once; `solve` may then be called for several covariance matrices
    (for instance while sizing an unrecognised uncertainty)."""

    def __init__(self, priortable, exptable, adjustable):
        priortable = priortable.reset_index(drop=True)
        exptable = exptable.reset_index(drop=True)
        self.priortable, self.exptable = priortable, exptable
        adjustable = np.asarray(adjustable, dtype=bool)
        if len(adjustable) != len(priortable):
            raise IndexError('`adjustable` must have one entry per prior row')
        self.adj_idcs = np.where(adjustable)[0]
        fixed_idcs = np.where(~adjustable)[0]
        priorvals = priortable['PRIOR'].to_numpy(dtype=np.float64)
        self._full0 = priorvals
        compmap = CompoundMapTF((priortable, exptable), reduce=True)
        restrimap = RestrictedMap(
            len(priorvals), compmap.propagate, compmap.jacobian,
            fixed_params=priorvals[fixed_idcs], fixed_params_idcs=fixed_idcs
        )
        self._propfun = tf.function(restrimap.propagate)
        self._jacfun = tf.function(restrimap.jacobian)
        self.y = exptable['DATA'].to_numpy(dtype=np.float64)

    def propagate(self, x):
        return self._propfun(tf.constant(x, dtype=tf.float64)).numpy()

    def jacobian(self, x):
        J = self._jacfun(tf.constant(x, dtype=tf.float64))
        if isinstance(J, tf.sparse.SparseTensor):
            J = tf.sparse.to_dense(J)
        return J.numpy()

    def full_vector(self, x):
        """Adjustable values x inserted into the full prior vector."""
        out = self._full0.copy()
        out[self.adj_idcs] = x
        return out

    def _cov(self, m, relcov, no_ppp_idcs, relcov_data=None):
        scale = m.copy()
        if no_ppp_idcs is not None:
            scale[no_ppp_idcs] = self.y[no_ppp_idcs]
        V = relcov * np.outer(scale, scale)
        if relcov_data is not None:
            V = V + relcov_data * np.outer(self.y, self.y)
        return V

    def solve(self, prior_mean, prior_cov, relcov, x0=None, no_ppp_idcs=None,
              max_iters=50, rel_tol=1e-10, must_converge=True, relcov_data=None):
        """Posterior mode, covariance and diagnostics.

        prior_mean, prior_cov : prior of the adjustable parameters (same order as
            `adjustable`), in the units of the prior table.
        relcov : relative experimental covariance (fraction^2), rows as in `exptable`,
            rescaled by the prediction (rows in `no_ppp_idcs`: by the data).
        relcov_data : optional further relative covariance that is always rescaled by the
            data (for instance counting statistics, or to compare with an evaluation that
            scaled some components by the data).
        """
        mu = np.asarray(prior_mean, dtype=np.float64)
        P = np.asarray(prior_cov, dtype=np.float64)
        R = np.asarray(relcov, dtype=np.float64)
        # invert the prior covariance after scaling it to unit diagonal (the parameters of a
        # cross-section mesh can span orders of magnitude)
        d = np.sqrt(np.diag(P))
        if np.any(d <= 0):
            raise ValueError('prior variances of adjustable parameters must be positive')
        Ls = np.linalg.cholesky(P / np.outer(d, d))
        Linv = np.linalg.solve(Ls, np.eye(len(d)))
        Pinv = (Linv.T @ Linv) / np.outer(d, d)
        Pinv = 0.5 * (Pinv + Pinv.T)
        logdetP = 2.0 * np.sum(np.log(np.diag(Ls))) + 2.0 * np.sum(np.log(d))
        x = mu.copy() if x0 is None else np.asarray(x0, dtype=np.float64).copy()
        converged = False
        for it in range(max_iters):
            m = self.propagate(x)
            S = self.jacobian(x)
            V = self._cov(m, R, no_ppp_idcs, relcov_data)
            Vi_S = np.linalg.solve(V, S)
            A = S.T @ Vi_S + Pinv
            g = Vi_S.T @ (self.y - m) - Pinv @ (x - mu)
            dx = d * np.linalg.solve(A * np.outer(d, d), g * d)
            x = x + dx
            if np.linalg.norm(dx) <= rel_tol * np.linalg.norm(x):
                converged = True
                break
        if must_converge and not converged:
            raise ValueError('Gauss-Newton iteration did not converge; increase `max_iters`')
        m = self.propagate(x)
        S = self.jacobian(x)
        V = self._cov(m, R, no_ppp_idcs, relcov_data)
        Vi_S = np.linalg.solve(V, S)
        A = S.T @ Vi_S + Pinv
        As = A * np.outer(d, d)
        cov = np.linalg.inv(As) * np.outer(d, d)
        cov = 0.5 * (cov + cov.T)
        r = self.y - m
        chi2_data = float(r @ np.linalg.solve(V, r))
        chi2_prior = float((x - mu) @ Pinv @ (x - mu))
        m2lnp = (chi2_data + chi2_prior + np.linalg.slogdet(V)[1]
                 + logdetP + np.linalg.slogdet(As)[1] - 2.0 * np.sum(np.log(d)))
        return {
            'x': x, 'cov': cov, 'prediction': m, 'jacobian': S, 'data_cov': V,
            'chi2_data': chi2_data, 'chi2_prior': chi2_prior,
            'minus2_log_evidence': float(m2lnp), 'iterations': it + 1,
            'converged': converged,
        }
