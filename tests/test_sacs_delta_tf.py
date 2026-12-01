"""Delta basis element in the per-dataset-spectrum SACS mapping (be9eval generalization, 2026-12-01, ruling 2a).

A prior row `xsdelta_<k>` (REAC of the cross section, ENERGY = E_R, PRIOR = integrated cross section A) represents a resonance
much narrower than every kernel: a SACS dataset with its own spectrum s(E) gets A * g(E_R), g = s(E_R) / integral(s).
Tests: folded delta = A g(E_R) on top of the unchanged continuum average (value and Jacobian); a narrow area-A triangle
added to the continuum converges to the same value; point cross sections and kernels away from E_R get nothing; the legacy-fis
path and the numpy mapping refuse delta rows."""
import unittest
import numpy as np
import pandas as pd
import tensorflow as tf
from gmapy.mappings.tf.compound_map_tf import CompoundMap as CompoundMapTF
from gmapy.mappings.compound_map import CompoundMap as CompoundMapNP

ENS = np.array([1.6, 1.7, 1.8, 2.0, 2.3, 2.6, 3.0])
XS = np.array([0.0, 1.2, 0.9, 0.3, 0.25, 0.4, 1.5])
ER, AREA = 2.429, 0.0123
TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def prior_rows(node, reac, ens, vals, interp=None):
    return pd.DataFrame({'NODE': node, 'REAC': reac, 'ENERGY': ens, 'PRIOR': vals, 'UNC': 0.,
                         'INTERP': interp if interp is not None else np.nan, 'DESCR': node})


def exp_rows(node, reac, ens, data, dsidx):
    return pd.DataFrame({'NODE': node, 'REAC': reac, 'ENERGY': ens, 'DATA': data, 'DB_IDX': 0, 'DS_IDX': dsidx,
                         'AUTHOR': 'x', 'PUBREF': 'y'}, index=[0])


def gauss(e0, rel=0.01, n=81):
    s = rel * e0 / 2.3548
    E = e0 + s * np.linspace(-4, 4, n)
    return E, np.exp(-0.5 * ((E - e0) / s) ** 2)


def propagate(priortable, exptable, x=None):
    priortable = priortable.reset_index(drop=True); exptable = exptable.reset_index(drop=True)
    cm = CompoundMapTF((priortable, exptable), reduce=True)
    x = tf.constant(priortable['PRIOR'].to_numpy() if x is None else x, dtype=tf.float64)
    return cm.propagate(x).numpy(), tf.sparse.to_dense(cm.jacobian(x)).numpy()


def g_ref(E, V, e):
    return np.interp(e, E, V) / TRAPZ(V, E)


class TestSacsDelta(unittest.TestCase):

    def setUp(self):
        self.xs = prior_rows('xsid_1', 'MT:1-R1:1', ENS, XS)
        self.delta = prior_rows('xsdelta_1', 'MT:1-R1:1', [ER], [AREA])

    def test_folded_delta_equals_A_g(self):
        for e0 in (2.40, 2.42, 2.429, 2.44, 2.46):
            Es, Vs = gauss(e0)
            pt0 = pd.concat([self.xs, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')])
            pt = pd.concat([self.xs, self.delta, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')])
            et = exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0)
            v0, J0 = propagate(pt0, et)
            v, J = propagate(pt, et)
            self.assertAlmostEqual(v[0] - v0[0], AREA * g_ref(Es, Vs, ER), delta=1e-12)
            np.testing.assert_allclose(J[0, :len(ENS)], J0[0, :len(ENS)], atol=1e-15)     # continuum part unchanged
            self.assertAlmostEqual(J[0, len(ENS)], g_ref(Es, Vs, ER), delta=1e-12)        # d value / d A = g(E_R)

    def test_narrow_triangle_limit(self):
        Es, Vs = gauss(2.43)
        pt = pd.concat([self.xs, self.delta, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')])
        v, _ = propagate(pt, exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0))
        # same physics with the resonance as an explicit area-A triangle of half-width h on a dense grid
        E = np.linspace(Es[0], Es[-1], 400001); s = np.interp(E, Es, Vs); x = np.interp(E, ENS, XS)
        for h in (1e-3, 2e-4):
            x2 = x + AREA / h * np.clip(1 - np.abs(E - ER) / h, 0, None)
            ref = TRAPZ(x2 * s, E) / TRAPZ(s, E)
            self.assertAlmostEqual(v[0], ref, delta=2e-3 * AREA * g_ref(Es, Vs, ER) + 1e-7)

    def test_point_xs_and_far_kernel_unaffected(self):
        Es, Vs = gauss(2.0)
        pt = pd.concat([self.xs, self.delta, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')])
        et = pd.concat([exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0), exp_rows('exp_2', 'MT:1-R1:1', ER, 1.0, 1)])
        v, J = propagate(pt, et)
        pt0 = pd.concat([self.xs, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')])
        v0, _ = propagate(pt0, et)
        np.testing.assert_array_equal(v, v0)
        self.assertEqual(J[1, len(ENS)], 0.0)

    def test_inside_tf_function_restricted_map(self):
        # the GLS drivers wrap propagate and jacobian in tf.function (separate graphs) with RestrictedMap over fixed rows
        from gmapy.mappings.tf.restricted_map import RestrictedMap
        Es, Vs = gauss(2.43)
        pt = pd.concat([self.xs, self.delta, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')]).reset_index(drop=True)
        pt.loc[:len(ENS), 'UNC'] = np.inf
        et = exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0).reset_index(drop=True)
        cm = CompoundMapTF((pt, et), reduce=True)
        pv = pt['PRIOR'].to_numpy(); adj = pt['UNC'].to_numpy() != 0.; fixed = np.where(~adj)[0]
        rm = RestrictedMap(len(pv), cm.propagate, cm.jacobian, fixed_params=pv[fixed], fixed_params_idcs=fixed)
        prop = tf.function(rm.propagate); jac = tf.function(rm.jacobian)
        v = prop(pv[adj]).numpy(); J = tf.sparse.to_dense(jac(pv[adj])).numpy()
        v_eager, J_eager = propagate(pt, et)
        self.assertAlmostEqual(v[0], v_eager[0], delta=1e-14)
        self.assertAlmostEqual(J[0, len(ENS)], g_ref(Es, Vs, ER), delta=1e-12)

    def test_legacy_fis_path_refuses_delta(self):
        Ef = np.linspace(1.6, 3.0, 15)
        pt = pd.concat([self.xs, self.delta, prior_rows('fis', 'NA', Ef, np.ones(15), 'lin-lin')])
        with self.assertRaises(NotImplementedError):
            propagate(pt, exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0))

    def test_numpy_map_refuses_delta(self):
        Es, Vs = gauss(2.43)
        pt = pd.concat([self.xs, self.delta, prior_rows('spec_1', 'NA', Es, Vs, 'lin-lin')]).reset_index(drop=True)
        et = exp_rows('exp_1', 'MT:6-R1:1', np.nan, 1.0, 0)
        with self.assertRaises(NotImplementedError):
            CompoundMapNP((pt, et), reduce=True).propagate(pt['PRIOR'].to_numpy())


if __name__ == '__main__':
    unittest.main()
