"""Page 2 (methods): the version3 unit-L2 methods page, written for five single-model gains over chance."""
from post_analysis.cluster_report_pages import methods_math as mm

from .data import COUNTS

_N = sum(COUNTS.values())
_COHORT = ', '.join(f'{m} {n}' for m, n in COUNTS.items())
_KSET = r'$k$ = single model $\in\{\mathrm{S},\mathrm{AH},\mathrm{WH},\mathrm{DC},\mathrm{IB}\}$'

GAIN = [
    ('eq', r'$g_{ik} \;=\; \frac{1}{T_i}\sum_{t=1}^{T_i}\left[\,\ln 2\;-\;\ell_{k}(i,t)\,\right]'
           r'\;=\;\ln 2-L_i(k),\qquad \ell_k(i,t) = -\ln P_k(\mathrm{observed\ choice}_{it})$'),
    ('defs', rf'$i$ = held-out test session, $i = 1,\dots,N$ ($N = {_N}$: {_COHORT}).' '\n'
             + _KSET + ' = sensory, action history, WSLS history, dynamic context, internal bias.\n'
             r'$t$ = held-out trial;  $T_i$ = number of test trials of session $i$ scored by every model;  '
             r'$L_i(k)$ = mean held-out NLL of single model $k$ (nats/trial).' '\n'
             r'$\ln 2$ = held-out NLL of a random choice ($P = 0.5$ on every trial).  $g_{ik} > 0$: model $k$ alone '
             'predicts held-out choices better than chance.'),
]
MODELS = [
    ('text', 'S  = sensory_noInternalBias_lapse (M0 sensory, kappa fixed to 1).    '
             'AH = actionHistory_lapse (Extended action: delta-rule history of own choices).\n'
             'WH = wslsHistory_lapse (Extended WSLS: delta-rule win-stay/lose-shift history).    '
             'DC = learnRatio_learnDynamicBlockSwitch_lapse (Pure dynamic block-context belief).\n'
             'IB = internalBias_lapse (Pure bias: internal bias only).    Only S uses the stimulus; only IB has an '
             'internal-bias term; every model has the same directional lapse.\n'
             'Each model was fitted alone on the same sliding windows, so a gain is standalone fit over chance, '
             'not a unique contribution.'),
]
Z_VECTOR = r'$z_i = (z_{i,\mathrm{S}}, z_{i,\mathrm{AH}}, z_{i,\mathrm{WH}}, z_{i,\mathrm{DC}}, z_{i,\mathrm{IB}})$'
CAVEAT = ('text', 'The single models can explain overlapping variance (for example, choice repetition is captured by '
                  'action, WSLS and dynamic history),\nso coordinates are not additive. Negative held-out gains are kept in '
                  'the raw exports; clipping defines retained positive gain, not true absence of a strategy.')
KMEANS_DEFS = ('defs', Z_VECTOR + r' (unit vectors, Euclidean distance);  $c$ = cluster;  $\mu_c$ = centroid of cluster $c$;  '
               r'$K$ = number of clusters;  $c_i$ = cluster of session $i$.  K-means, 50 initialisations, fixed seed (as version3).'
               '\n' + r'$K = 2,3,4,5$ reported, each fitted independently on the same unit vectors.  Numbering: '
               + mm.M5_NUMBERING + '.')


def page(k):
    return mm.page(f'K={k}: five single-model gains over chance, direct unit-L2 and K-means', [
        ('1  Standalone NLL gain over chance per single model', GAIN),
        ('2  What the five fitted single models represent', MODELS),
        ('3  Normalization used for distances (no column SD scaling)', [
            ('eq', r'$g^{+}_{ik} = \max(g_{ik},\,0)\qquad\qquad z_{ik} \;=\; '
                   r'\frac{g^{+}_{ik}}{\sqrt{\sum_{j=1}^{5}\left(g^{+}_{ij}\right)^{2}+\varepsilon^{2}}}\qquad\qquad '
                   + mm.THETA[1:]),
            ('defs', mm._POS + r'$j$ = summation index running over the same five models as $k$;  $\varepsilon = 10^{-12}$ '
                     r'(numerical guard);  $z_{ik}$ = unit-L2 direction, $\sum_k z_{ik}^2 = 1$.' '\n' + mm._UNRESOLVED
                     + mm._THETA_TEXT
                     + '\nAll five coordinates share one unit (nats/trial), so columns are not divided by a standard deviation.')]),
        ('4  Clustering and interpretation', mm.KMEANS + [KMEANS_DEFS, CAVEAT]),
    ])
