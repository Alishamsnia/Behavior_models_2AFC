"""Page 2 (methods) for one sensory-gated tier."""
from post_analysis.cluster_report_pages import methods_math as mm
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import COUNTS
from .selection import GATE

_N = sum(COUNTS.values())
_RULE = {
    'E1': r'$g^{\mathrm{val}}_{i,\mathrm{DC}} > 0\;\;\wedge\;\;g^{\mathrm{test}}_{i,\mathrm{DC}} > 0$',
    'E2': r'$\mathrm{CI}^{95\%}_{\mathrm{low}}\left(g^{\mathrm{test}}_{i,\mathrm{DC}}\right) > 0$',
    'E3': r'$g^{\mathrm{val}}_{i,\mathrm{DC}} > 0\;\wedge\;g^{\mathrm{test}}_{i,\mathrm{DC}} > 0\;\wedge\;\mathrm{CI}^{95\%}_{\mathrm{low}} > 0$',
    'E4': r'$\mathrm{E3}\;\wedge\;L_i(\mathrm{M2\ static})-L_i(\mathrm{M2\ dynamic}) > 0$',
}


def page(vid, description, counts):
    def make(k):
        return mm.page(f'{vid}: sensory-gated dynamic-context selection (no clustering)', [
            ('1  Gains (held-out test session; validation split for E1, E3, E4)', [
                ('eq', r'$g_{i,\mathrm{DC}} = L_i(B)-L_i(A)\qquad\qquad g_{i,\mathrm{S}} = L_i(F)-L_i(A)$'),
                ('defs', f'i = held-out test session (N = {_N}: ' + ', '.join(f'{m} {n}' for m, n in COUNTS.items()) + ').\n'
                         r'$L_i(M)$ = mean NLL of model $M$ (nats/trial);  $A$ = full joint M5;  $B$ = M5 without dynamic context;  '
                         r'$F$ = M5 without sensory.'),
            ]),
            ('2  Sensory gate, then the tier rule', [
                ('eq', r'$\mathrm{gate}:\;\; g^{\mathrm{test}}_{i,\mathrm{S}} \geq ' + f'{GATE:g}' + r'\qquad\qquad '
                       r'\mathrm{selected}:\;\; \mathrm{gate}\;\wedge\;w^{\mathrm{dyn}}_i > 0.001\;\wedge\;$' + _RULE[vid], 17),
                ('defs', f'{vid}: {description}.\nCI = 95% whole-block bootstrap interval of the paired test-trial differences '
                         '(50,000 draws).\nM2 static / dynamic: static HMM vs block-age model on the same test session. '
                         '\nRatios are not used: near-zero sensory gain inflated them.'),
            ]),
            ('3  Groups in every figure', [
                ('text', f'Selected (n = {counts[1]}): gated, active dynamic component, rule satisfied.\n'
                         f'Active, unselected (n = {counts[2]}).    Inactive, dynamic weight <= 0.001 (n = {counts[3]}).\n'
                         f'Not sensory-guided (n = {counts[0]}): held-out sensory gain < {GATE:g} nats/trial;\n'
                         'excluded from every group comparison (shown only on the strategy pages).'),
            ]),
            ('4  Why the gate, and what changed in behaviour pages', [
                ('text', 'Rare-trial accuracy shows block misattribution only when the mouse otherwise follows the stimulus.\n'
                         'Without the gate, block-following sessions with almost no sensory gain (mostly MC16) dominated.\n'
                         'Opto-stimulated trials are masked from every behaviour page (correctness and eligibility set missing;\n'
                         'the timeline is kept). Model fits and gains still include them. Page 12 weights every mouse equally.\n'
                         'Groups are defined on the same test sessions they describe; comparisons are descriptive.'),
            ]),
        ])
    return make
