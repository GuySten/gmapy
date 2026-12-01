"""Per-dataset SACS spectra in the tensorflow SACS mapping (be9eval generalization, 2026-12-01).

A SACS dataset `exp_<NS>` may bring its own fixed point-wise spectrum as prior rows `spec_<NS>`; it is averaged with it exactly
as the global point-wise fission spectrum is (IntegralInterp / IntegralOfProductInterp). Tests: a delta-like spectrum gives the
point cross section; an own spectrum equal to the global point-wise fission spectrum reproduces the unchanged global path to
machine precision (values and Jacobian); a multi-line spectrum gives sum(a_i sigma(E_i)) / sum(a_i); a spectrum outside the mesh
and a non-point-wise spectrum are refused; datasets without own spectrum keep the old path."""
import unittest
import numpy as np
import pandas as pd
import tensorflow as tf
from gmapy.mappings.tf.compound_map_tf import CompoundMap as CompoundMapTF

ENS = np.array([1.6, 1.7, 1.8, 2.0, 2.3, 2.6, 3.0])
XS = np.array([0.0, 1.2, 0.9, 0.3, 0.25, 0.4, 1.5])


def prior_rows(node, reac, ens, vals, interp=None):
    return pd.DataFrame({'NODE': node, 'REAC': reac, 'ENERGY': ens, 'PRIOR': vals, 'UNC': 0.,
                         'INTERP': interp if interp is not None else np.nan, 'DESCR': node})


def exp_rows(node, reac, ens, data, dsidx):
    return pd.DataFrame({'NODE': node, 'REAC': reac, 'ENERGY': ens, 'DATA': data, 'DB_IDX': 0, 'DS_IDX': dsidx,
                         'AUTHOR': 'x', 'PUBREF': 'y'}, index=[0])


def triangle(e0, eps=1e-3):   # 1 keV: the closed-form product integral loses ~ (E/eps)^2 x 1e-16 relative
    return np.array([e0 - eps, e0, e0 + eps]), np.array([0.0, 1.0, 0.0])


def lines_spectrum(es, ws, eps=1e-3):
    E, V = [], []
    for e, w in zip(es, ws):
        E += [e - eps, e, e + eps]; V += [0.0, w, 0.0]
    return np.array(E), np.array(V)


def propagate(priortable, exptable):
    priortable = priortable.reset_index(drop=True); exptable = exptable.reset_index(drop=True)
    cm = CompoundMapTF((priortable, exptable), reduce=True)
    x = tf.constant(priortable['PRIOR'].to_numpy(), dtype=tf.float64)
    return cm.propagate(x).numpy(), tf.sparse.to_dense(cm.jacobian(x)).numpy()


class TestSacsOwnSpectrum(unittest.TestCase):

    def setUp(self):
        self.xs = prior_rows('xsid_1', 'MT:1-R1:1', ENS, XS)

    def test_delta_spectrum_equals_point_xs(self):
        for e0 in (1.65, 1.73, 1.95, 2.42, 2.9):
            Es, Vs = triangle(e0)
            pt = pd.concat([self.xs, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')])
            et = pd.concat([exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0), exp_rows('exp_2', 'MT:1-R1:1', e0, 1.0, 1)])
            v, J = propagate(pt, et)
            self.assertAlmostEqual(v[0], v[1], delta=1e-8 * max(1.0, abs(v[1])))   # closed-form integral floor ~3e-9 at 1 keV
            self.assertAlmostEqual(v[1], np.interp(e0, ENS, XS), delta=1e-14)
            np.testing.assert_allclose(J[0, :len(ENS)], J[1, :len(ENS)], atol=1e-8)

    def test_own_spectrum_equals_global_pointwise_fis(self):
        Ef = np.linspace(1.6, 3.0, 29); Vf = np.exp(-(Ef - 2.2) ** 2 / 0.3) + 0.1
        pt = pd.concat([self.xs, prior_rows('fis', 'NA', Ef, Vf, 'lin-lin'), prior_rows('spec_2', 'NA', Ef, Vf, 'lin-lin')])
        et = pd.concat([exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0), exp_rows('exp_2', 'MT:6-R1:1', np.nan, 1.0, 1)])
        v, J = propagate(pt, et)
        self.assertEqual(v[0], v[1])
        np.testing.assert_array_equal(J[0, :len(ENS)], J[1, :len(ENS)])
        # and the global path alone (no own spectra at all) gives the same number
        pt0 = pd.concat([self.xs, prior_rows('fis', 'NA', Ef, Vf, 'lin-lin')])
        v0, _ = propagate(pt0, exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0))
        self.assertEqual(v0[0], v[0])

    def test_multi_line_yield(self):
        es, ws = [1.691, 2.091, 2.4], [0.4757, 0.0549, 0.01]
        Es, Vs = lines_spectrum(es, ws)
        pt = pd.concat([self.xs, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')])
        v, _ = propagate(pt, exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0))
        ref = sum(w * np.interp(e, ENS, XS) for e, w in zip(es, ws)) / sum(ws)
        self.assertAlmostEqual(v[0], ref, delta=1e-8)

    def test_spectrum_outside_mesh_refused(self):
        Es, Vs = triangle(3.2)
        pt = pd.concat([self.xs, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')])
        with self.assertRaises(ValueError):
            propagate(pt, exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0))

    def test_binned_own_spectrum_refused(self):
        Es, Vs = triangle(2.0)
        pt = pd.concat([self.xs, prior_rows('spec_1', 'NA', Es, Vs, None)])
        with self.assertRaises(ValueError):
            propagate(pt, exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0))

    def test_without_own_spectra_old_path(self):
        Ef = np.linspace(1.6, 3.0, 15); Vf = np.ones(15)
        pt = pd.concat([self.xs, prior_rows('fis', 'NA', Ef, Vf, 'lin-lin')])
        v, _ = propagate(pt, exp_rows('exp_7', 'MT:6-R1:1', np.nan, 1.0, 0))
        # flat spectrum on [1.6, 3.0]: average of the piecewise-linear xs
        ref = np.trapezoid(XS, ENS) / (ENS[-1] - ENS[0]) if hasattr(np, 'trapezoid') else np.trapz(XS, ENS) / (ENS[-1] - ENS[0])
        self.assertAlmostEqual(v[0], ref, delta=1e-12)


if __name__ == '__main__':
    unittest.main()
