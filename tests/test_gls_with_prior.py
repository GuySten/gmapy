"""GaussianPriorGLS (gmapy.tf_uq.gls_with_prior): generalised least squares with an informative
Gaussian prior on the mesh parameters.

With the experimental covariance rescaled by the data (`no_ppp_idcs` = all points) and data
given at mesh energies, the problem is linear and Gaussian, so the posterior mean, covariance and
marginal likelihood have closed forms.  With rescaling by the prediction (default) the solution
must be a stationary point of the corresponding chi-square.
"""
import unittest
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from gmapy.tf_uq.gls_with_prior import GaussianPriorGLS

ENS = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def tables(data_ens, data):
    pt = pd.DataFrame({'NODE': 'xsid_1', 'REAC': 'MT:1-R1:1', 'ENERGY': ENS,
                       'PRIOR': np.array([1.0, 1.2, 1.1, 0.9, 0.8, 0.7]), 'UNC': np.nan,
                       'INTERP': 'lin-lin', 'DESCR': 'xs'})
    et = pd.DataFrame({'NODE': 'exp_1', 'REAC': 'MT:1-R1:1', 'ENERGY': data_ens, 'DATA': data,
                       'DB_IDX': 0, 'DS_IDX': 0, 'AUTHOR': 'x', 'PUBREF': 'y'})
    return pt, et


class TestGaussianPriorGLS(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(1)
        self.mu = np.array([1.0, 1.2, 1.1, 0.9, 0.8, 0.7])
        E = ENS[:, None]
        self.P = 0.04 * np.exp(-0.5 * ((E - E.T) / 1.5) ** 2) + 1e-4 * np.eye(len(ENS))
        self.data_ens = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 2.0, 4.0])
        self.data = np.array([1.05, 1.15, 1.08, 0.95, 0.83, 0.66, 1.12, 0.79])
        A = rng.normal(size=(8, 8))
        self.R = 0.03 ** 2 * np.eye(8) + 0.0002 * (A @ A.T) / 8 + 0.02 ** 2
        pt, et = tables(self.data_ens, self.data)
        self.model = GaussianPriorGLS(pt, et, np.ones(len(ENS), dtype=bool))
        self.S = np.zeros((8, len(ENS)))
        for i, e in enumerate(self.data_ens):
            self.S[i, np.where(ENS == e)[0][0]] = 1.0

    def test_linear_gaussian_closed_form(self):
        res = self.model.solve(self.mu, self.P, self.R, no_ppp_idcs=np.arange(8))
        V = self.R * np.outer(self.data, self.data)
        K = self.P @ self.S.T @ np.linalg.inv(self.S @ self.P @ self.S.T + V)
        mean = self.mu + K @ (self.data - self.S @ self.mu)
        cov = self.P - K @ self.S @ self.P
        np.testing.assert_allclose(res['x'], mean, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(res['cov'], cov, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(res['jacobian'], self.S, atol=1e-14)
        # marginal likelihood: y ~ N(S mu, S P S^T + V), up to the constant n ln(2 pi)
        lp = multivariate_normal(self.S @ self.mu, self.S @ self.P @ self.S.T + V).logpdf(self.data)
        self.assertAlmostEqual(res['minus2_log_evidence'], -2 * lp - 8 * np.log(2 * np.pi), delta=1e-8)

    def test_prediction_scaled_stationary(self):
        res = self.model.solve(self.mu, self.P, self.R)
        x = res['x']
        m = self.S @ x
        V = self.R * np.outer(m, m)
        # Gauss-Newton fixed point: S^T V^-1 (y - m) = P^-1 (x - mu), V at the solution
        lhs = self.S.T @ np.linalg.solve(V, self.data - m)
        rhs = np.linalg.solve(self.P, x - self.mu)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-6, atol=1e-8)
        self.assertTrue(res['converged'])

    def test_fixed_parameters_and_scaling(self):
        # a fixed mesh point keeps its prior value; widely different parameter scales are fine
        pt, et = tables(self.data_ens, self.data * 1e-3)
        pt['PRIOR'] = pt['PRIOR'] * 1e-3
        adj = np.ones(len(ENS), dtype=bool); adj[0] = False
        model = GaussianPriorGLS(pt, et, adj)
        res = model.solve(self.mu[1:] * 1e-3, self.P[1:, 1:] * 1e-6, self.R, no_ppp_idcs=np.arange(8))
        S = self.S[:, 1:]
        V = self.R * np.outer(self.data, self.data) * 1e-6
        y = self.data * 1e-3 - self.S[:, 0] * 1e-3      # fixed point contributes its prior value
        P = self.P[1:, 1:] * 1e-6
        K = P @ S.T @ np.linalg.inv(S @ P @ S.T + V)
        np.testing.assert_allclose(res['x'], self.mu[1:] * 1e-3 + K @ (y - S @ self.mu[1:] * 1e-3),
                                   rtol=1e-9)

    def test_data_scaled_part(self):
        # all of the covariance in the data-scaled part == all rows in no_ppp_idcs
        a = self.model.solve(self.mu, self.P, self.R, no_ppp_idcs=np.arange(8))
        b = self.model.solve(self.mu, self.P, np.zeros_like(self.R), relcov_data=self.R)
        np.testing.assert_allclose(a['x'], b['x'], rtol=1e-12)
        np.testing.assert_allclose(a['cov'], b['cov'], rtol=1e-10, atol=1e-14)
        # a split between the two parts gives V = D_m R1 D_m + D_y R2 D_y at the solution
        c = self.model.solve(self.mu, self.P, 0.5 * self.R, relcov_data=0.5 * self.R)
        m = self.S @ c['x']
        V = 0.5 * self.R * (np.outer(m, m) + np.outer(self.data, self.data))
        np.testing.assert_allclose(c['data_cov'], V, rtol=1e-12)

    def test_wrong_adjustable_length(self):
        pt, et = tables(self.data_ens, self.data)
        with self.assertRaises(IndexError):
            GaussianPriorGLS(pt, et, np.ones(3, dtype=bool))


if __name__ == '__main__':
    unittest.main()
