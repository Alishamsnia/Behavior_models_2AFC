"""Page 2 (methods): the version3 unit-L2 methods page, written for seven gains and six mice."""
from post_analysis.cluster_report_pages import methods_math as mm

from .data import EXCLUDED, SESSIONS

_N = sum(SESSIONS.values())
_COHORT = ', '.join(f'{m} {n}' for m, n in SESSIONS.items())
_EXCLUDED = ', '.join(f'{m} window {w}' for m, w in EXCLUDED)
_KSET = r'$k$ = mechanism $\in\{\mathrm{S},\mathrm{AH},\mathrm{WH},\mathrm{DC},\mathrm{IB},\mathrm{SL},\mathrm{LL}\}$'

GAIN = [
    ('eq', r'$g_{ik} \;=\; \frac{1}{T_i}\sum_{t=1}^{T_i}\left[\,\ell_{\mathcal{M}_{-k}}(i,t)\;-\;\ell_{A}(i,t)\,\right]'
           r'\;=\;L_i(\mathcal{M}_{-k})-L_i(A)$'),
    ('eq', r'$g_{i,\mathrm{S}} = L_i(F)-L_i(A)\quad g_{i,\mathrm{AH}} = L_i(D)-L_i(A)\quad '
           r'g_{i,\mathrm{WH}} = L_i(C)-L_i(A)\quad g_{i,\mathrm{DC}} = L_i(B)-L_i(A)\quad g_{i,\mathrm{IB}} = L_i(E)-L_i(A)\quad g_{i,\mathrm{SL}} = L_i(G)-L_i(A)\quad g_{i,\mathrm{LL}} = L_i(H)-L_i(A)$', 13),
    ('defs', rf'$i$ = held-out test session, $i = 1,\dots,N$ ($N = {_N}$: {_COHORT}).' '\n'
             + _KSET + ' = sensory, action history, WSLS history, dynamic context, internal bias, short lapse, long lapse.\n'
             r'$t$ = held-out trial;  $T_i$ = number of test trials of session $i$ scored by every model;  '
             r'$\ell_M(i,t) = -\ln P_M(\mathrm{observed\ choice}_{it})$, the per-trial negative log-likelihood (nats).'
             '\n'
             r'$L_i(M)$ = mean held-out NLL of model $M$ in session $i$ (nats/trial);  $\mathcal{M}_{-k}$ = the joint model '
             r'without mechanism $k$.  $g_{ik} > 0$: removing $k$ worsens held-out prediction.'),
]
MODELS = [
    ('eq', r'$A = \mathrm{S} + \mathrm{AH} + \mathrm{WH} + \mathrm{DC} + \mathrm{IB} + \mathrm{SL} + \mathrm{LL}\quad F = A \setminus \mathrm{S}\quad '
           r'D = A \setminus \mathrm{AH}\quad C = A \setminus \mathrm{WH}\quad B = A \setminus \mathrm{DC}\quad '
           r'E = A \setminus \mathrm{IB}\;(\kappa = 1)\quad G = A \setminus \mathrm{SL}\quad H = A \setminus \mathrm{LL}$', 14),
    ('defs', r'$A$ = full joint M5 model;  $F, D, C, B$ = the joint model with one mechanism removed '
             r'($\setminus$ = "without");  $E$ = the full joint model with the internal bias fixed to none ($\kappa = 1$),'
             ' sensory_(actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch)_noInternalBias_lapse;'
             '\n' r'$G, H$ = the full joint model with the short ($\ell_{\mathrm{short}} = 0$) or long ($\ell_{\mathrm{long}} = 0$) lapse removed.'
             '\nEvery reduced model was fitted independently on the same sliding windows, so a contrast measures the '
             'conditional predictive gain of that mechanism.\nExcluded sessions: ' + _EXCLUDED
             + r' (the $G$ fit stopped on a $\kappa$ underflow and is not a valid optimum).'),
]
Z_VECTOR = r'$z_i = (z_{i,\mathrm{S}}, z_{i,\mathrm{AH}}, z_{i,\mathrm{WH}}, z_{i,\mathrm{DC}}, z_{i,\mathrm{IB}}, z_{i,\mathrm{SL}}, z_{i,\mathrm{LL}})$'
CAVEAT = ('text', 'Without SD scaling the WSLS, dynamic, internal-bias and lapse gains are small, so profiles are dominated by '
                  'sensory versus action history.\nNegative held-out gains are kept in the raw exports; clipping defines '
                  'retained positive gain, not true absence of a strategy.')


def page(k):
    return mm.page(f'K={k}: seven coordinates, direct unit-L2 and K-means', [
        ('1  Unique NLL gain per mechanism', GAIN),
        ('2  What the eight fitted M5 models represent', MODELS),
        ('3  Normalization used for distances (no column SD scaling)', [
            ('eq', r'$g^{+}_{ik} = \max(g_{ik},\,0)\qquad\qquad z_{ik} \;=\; '
                   r'\frac{g^{+}_{ik}}{\sqrt{\sum_{j=1}^{7}\left(g^{+}_{ij}\right)^{2}+\varepsilon^{2}}}\qquad\qquad '
                   + mm.THETA[1:]),
            ('defs', mm._POS + r'$j$ = summation index running over the same seven components as $k$;  $\varepsilon = 10^{-12}$ '
                     r'(numerical guard);  $z_{ik}$ = unit-L2 direction, $\sum_k z_{ik}^2 = 1$.' '\n' + mm._UNRESOLVED
                     + mm._THETA_TEXT
                     + '\nAll seven coordinates share one unit (nats/trial), so columns are not divided by a standard deviation.')]),
        ('4  Clustering and interpretation', mm.KMEANS + [KMEANS_DEFS, CAVEAT]),
    ])


# Same K-means as version3; this run reports K = 2..5 only (no K-selection diagnostics were computed).
KMEANS_DEFS = ('defs', Z_VECTOR + r' (unit vectors, Euclidean distance);  $c$ = cluster;  $\mu_c$ = centroid of cluster $c$;  '
               r'$K$ = number of clusters;  $c_i$ = cluster of session $i$.  K-means, 50 initialisations, fixed seed (as version3).'
               '\n' + r'$K = 2,3,4,5$ reported, each fitted independently on the same unit vectors.  Numbering: '
               + mm.M5_NUMBERING + '.')
