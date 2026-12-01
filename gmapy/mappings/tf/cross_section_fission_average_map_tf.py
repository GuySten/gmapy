import numpy as np
import tensorflow as tf
from ..helperfuns import (
    get_legacy_to_pointwise_fis_factors,
    get_fission_spectrum_interp
)
from .cross_section_base_map_tf import CrossSectionBaseMap
from .mapping_elements_tf import (
    IntegralLinLin,
    IntegralOfProductLinLin,
    IntegralInterp,
    IntegralOfProductInterp
)


class CrossSectionFissionAverageMap(CrossSectionBaseMap):

    @classmethod
    def is_applicable(cls, datatable):
        datatable = cls._concat_datatable(datatable)
        return (
            datatable['REAC'].str.match('MT:6-R1:', na=False) &
            datatable['NODE'].str.match('exp_', na=False)
        ).any()

    def _prepare_propagate(self, priortable, exptable):
        # Generalization (be9eval, 2026-12-01): a SACS dataset `exp_<NS>` may
        # bring its own fixed point-wise spectrum as prior rows with NODE
        # `spec_<NS>` (INTERP column required, e.g. 'lin-lin').  Those rows
        # are averaged with their own spectrum; all other SACS rows take the
        # unchanged path below with the global fission spectrum `fis`.
        expmask0 = np.array(
            exptable['REAC'].str.match('MT:6-R1:', na=False) &
            exptable['NODE'].str.match('exp_', na=False)
        )
        is_own_row = priortable['NODE'].str.fullmatch(r'spec_\d+', na=False)
        if is_own_row.any():
            own_nodes = set(priortable.loc[is_own_row, 'NODE'])
            spec_name = exptable['NODE'].str.replace('exp_', 'spec_', n=1, regex=False)
            has_own = np.array(spec_name.isin(own_nodes)) & expmask0
            if has_own.any():
                self._prepare_propagate_own_spectrum(
                    priortable, exptable[has_own], is_own_row
                )
            if not (expmask0 & ~has_own).any():
                return
            exptable = exptable[~has_own]
        self._prepare_propagate_global(priortable, exptable)

    def _prepare_propagate_own_spectrum(self, priortable, exptable, is_own_row):
        xsmask = (priortable['REAC'].str.match('MT:1-R1:', na=False) &
                  priortable['NODE'].str.match('xsid_', na=False))
        for node in exptable['NODE'].unique():
            spectable = priortable[
                priortable['NODE'].str.fullmatch('spec_' + node[4:], na=False)
            ]
            spec_interp = get_fission_spectrum_interp(spectable)
            if spec_interp is None:
                raise ValueError(
                    f'own spectrum of {node} must be point-wise '
                    '(INTERP column with lin-lin or log-log laws)'
                )
            ens_s = np.array(spectable['ENERGY'].to_numpy())
            spec_idcs = np.array(spectable.index, copy=True)
            rows = exptable[exptable['NODE'] == node]
            for curreac in rows['REAC'].unique():
                preac = curreac.replace('MT:6-', 'MT:1-')
                priortable_red = priortable[
                    xsmask & priortable['REAC'].str.fullmatch(preac, na=False)
                ]
                ens1 = np.array(priortable_red['ENERGY'].to_numpy())
                outside = (ens_s < ens1.min()) | (ens_s > ens1.max())
                if np.any(spectable['PRIOR'].to_numpy()[outside] != 0.):
                    raise ValueError(
                        f'own spectrum of {node} is non-zero outside the '
                        f'energy mesh of {preac}'
                    )
                idcs1red = np.array(priortable_red.index)
                rows_red = rows[rows['REAC'] == curreac]
                propfun = self._generate_atomic_propagate(
                    ens_s, None, spec_interp, ens1, len(rows_red)
                )
                self._add_lists(
                    (idcs1red, spec_idcs), np.array(rows_red.index), propfun
                )
                # be9eval generalization (2026-12-01, ruling 2a): delta basis
                # elements `xsdelta_<k>` of the same reaction (ENERGY = E_R,
                # PRIOR = integrated cross section A) add A * g(E_R), with g
                # the normalized own spectrum (density at E_R / integral).
                deltas = priortable[
                    priortable['NODE'].str.fullmatch(r'xsdelta_\d+', na=False)
                    & priortable['REAC'].str.fullmatch(preac, na=False)
                ]
                for didx, e_r in zip(deltas.index, deltas['ENERGY']):
                    if any(el != 'lin-lin' for el in spec_interp):
                        raise ValueError(
                            f'delta element with own spectrum of {node}: '
                            'lin-lin spectrum required'
                        )
                    propfun_d = self._generate_delta_propagate(
                        ens_s, spec_interp, float(e_r), len(rows_red)
                    )
                    self._add_lists(
                        (np.array([didx]), spec_idcs),
                        np.array(rows_red.index), propfun_d
                    )

    def _generate_delta_propagate(self, ens_s, spec_interp, e_r, num_points):
        # fixed linear-interpolation weights of the spectrum points at e_r
        w = np.zeros(len(ens_s))
        if ens_s[0] <= e_r <= ens_s[-1]:
            k = int(np.clip(np.searchsorted(ens_s, e_r, side='right') - 1,
                            0, len(ens_s) - 2))
            t = (e_r - ens_s[k]) / (ens_s[k + 1] - ens_s[k])
            w[k], w[k + 1] = 1. - t, t

        def _delta_propagate(deltaobj, raw_specobj):
            # constant created inside the (traced) function, as the other
            # atomic propagators do: valid in every tf.function graph
            wtf = tf.constant(w, dtype=tf.float64)
            specint = IntegralInterp(ens_s, spec_interp)(raw_specobj)
            g = tf.reduce_sum(wtf * raw_specobj) / specint
            return tf.ones((num_points,), dtype=tf.float64) * deltaobj[0] * g
        return _delta_propagate

    def _prepare_propagate_global(self, priortable, exptable):
        expmask = np.array(
            exptable['REAC'].str.match('MT:6-R1:', na=False) &
            exptable['NODE'].str.match('exp_', na=False)
        )
        priormask = (priortable['REAC'].str.match('MT:1-R1:', na=False) &
                     priortable['NODE'].str.match('xsid_', na=False))
        if priortable['NODE'].str.fullmatch(r'xsdelta_\d+', na=False).any():
            raise NotImplementedError(
                'delta elements (xsdelta_<k>) are supported only for SACS '
                'datasets with their own spectrum (spec_<NS>)'
            )

        is_fis_row = priortable['NODE'].str.fullmatch('fis', na=False)
        if not is_fis_row.any():
            raise IndexError('fission spectrum missing')
        priormask = np.logical_or(priormask, is_fis_row)
        priortable = priortable[priormask]
        exptable = exptable[expmask]

        # retrieve fission spectrum
        fistable = priortable[priortable['NODE'].str.fullmatch('fis', na=False)]
        fis_idcs = np.array(fistable.index, copy=True)
        ensfis = np.array(fistable['ENERGY'].to_numpy())

        fis_interp = get_fission_spectrum_interp(fistable)
        if fis_interp is None:
            # NOTE: Propagation of uncertainties in the energies of the
            #       fission spectrum would required porting get_legacy_to_pointwise_fis_factors
            #       to a function using tensorflow operations
            norm_fact_fis = get_legacy_to_pointwise_fis_factors(ensfis)
        else:
            norm_fact_fis = None

        reacs = exptable['REAC'].unique()
        for curreac in reacs:
            preac = curreac.replace('MT:6-', 'MT:1-')
            priortable_red = priortable[priortable['REAC'].str.fullmatch(preac, na=False)]
            # abbreviate some variables
            ens1 = np.array(priortable_red['ENERGY'].to_numpy())
            idcs1red = np.array(priortable_red.index)

            exptable_red = exptable[exptable['REAC'].str.fullmatch(curreac, na=False)]
            idcs2red = np.array(exptable_red.index)

            num_reac_points = len(exptable_red)
            propfun = self._generate_atomic_propagate(
                ensfis, norm_fact_fis, fis_interp, ens1, num_reac_points
            )
            self._add_lists((idcs1red, fis_idcs), idcs2red, propfun)

    def _generate_atomic_propagate(
        self, ensfis, norm_fact_fis, fis_interp, ens1, num_reac_points
    ):
        def _atomic_propagate(xsobj, raw_fisobj):
            if fis_interp is None:
                scl = tf.constant(norm_fact_fis, dtype=tf.float64)
                unnorm_fisobj = raw_fisobj * scl
                fisint = IntegralLinLin(ensfis)(unnorm_fisobj)
                fisobj = unnorm_fisobj / fisint
                curfisavg = IntegralOfProductLinLin(ens1, ensfis)(xsobj, fisobj)
            else:
                fisint = IntegralInterp(ensfis, fis_interp)(raw_fisobj)
                fisobj = raw_fisobj / fisint
                curfisavg = IntegralOfProductInterp(
                    ens1, ensfis, fis_interp)(xsobj, fisobj)
            rep_curfisavg = tf.ones((num_reac_points,), dtype=tf.float64) * curfisavg
            return rep_curfisavg
        return _atomic_propagate
