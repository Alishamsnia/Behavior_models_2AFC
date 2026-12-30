"""Page 2 (methods) with typeset equations and a definition line for every symbol.

Equations use matplotlib mathtext (no TeX install needed; TrueType text stays editable).
A page is a list of sections; each section is a list of items:
    ('eq', mathtext, fontsize)   centred-left display equation
    ('defs', text)               grey line(s) naming the symbols just used
    ('text', text)               plain sentence(s)
"""
import matplotlib.pyplot as plt

from .pages import INK, NOTE

WIDTH = 18.


def _height(item):
    kind = item[0]
    if kind == 'eq':
        return .95 if r'\frac' in item[1] or r'\sum' in item[1] else .6
    lines = item[1].count('\n') + 1
    tall = sum(r'\sum' in line for line in item[1].split('\n'))
    return .36 * lines + .14 * tall + .14


SIZES = dict(defs=12.5, text=13)


def _wrap(items):
    """Wrap defs/text lines at ';  ' separators so no line runs past the right margin (measured, mathtext included)."""
    scratch = plt.figure(figsize=(WIDTH, 4))
    renderer = scratch.canvas.get_renderer()
    limit = (WIDTH - 1.2 - .5) * scratch.dpi

    def width(line, size):
        t = scratch.text(0, .5, line, fontsize=size)
        w = t.get_window_extent(renderer).width
        t.remove()
        return w
    out = []
    for item in items:
        if item[0] not in SIZES:
            out.append(item)
            continue
        lines = []
        for line in item[1].split('\n'):
            parts = line.split(';  ')
            current = parts[0]
            for part in parts[1:]:
                trial = current + ';  ' + part
                if width(trial, SIZES[item[0]]) > limit:
                    lines.append(current + ';')
                    current = part
                else:
                    current = trial
            lines.append(current)
        for line in lines:
            if width(line, SIZES[item[0]]) > limit:
                raise ValueError(f'methods line too long to wrap: {line[:80]}')
        out.append((item[0], '\n'.join(lines)))
    plt.close(scratch)
    return out


def page(title, sections):
    sections = [(heading, _wrap(items)) for heading, items in sections]
    height = 1.4 + sum(.75 + sum(_height(i) for i in items) + .3 for _, items in sections) + .4
    fig = plt.figure(figsize=(WIDTH, height), facecolor='white')

    def at(x, top, s, **kw):
        kw.setdefault('va', 'top')
        return fig.text(x / WIDTH, 1 - top / height, s, **kw)
    at(.7, .55, title, fontsize=24, weight='bold', color=INK)
    y = 1.4
    for heading, items in sections:
        at(.7, y, heading, fontsize=17, weight='bold', color=INK)
        y += .75
        for item in items:
            h = _height(item)
            if item[0] == 'eq':
                at(1.2, y + h / 2, item[1], fontsize=item[2] if len(item) > 2 else 19, color=INK, va='center')
            elif item[0] == 'defs':
                at(1.2, y, item[1], fontsize=SIZES['defs'], color=NOTE, linespacing=1.75)
            else:
                at(1.2, y, item[1], fontsize=SIZES['text'], color=INK, linespacing=1.75)
            y += h
        y += .3
    return fig


# Shared symbol lines for the M5 joint-model runs.
M5_GAIN = [
    ('eq', r'$g_{ik} \;=\; \frac{1}{T_i}\sum_{t=1}^{T_i}\left[\,\ell_{\mathcal{M}_{-k}}(i,t)\;-\;\ell_{A}(i,t)\,\right]'
           r'\;=\;L_i(\mathcal{M}_{-k})-L_i(A)$'),
    ('eq', r'$g_{i,\mathrm{S}} = L_i(F)-L_i(A)\qquad g_{i,\mathrm{AH}} = L_i(D)-L_i(A)\qquad '
           r'g_{i,\mathrm{WH}} = L_i(C)-L_i(A)\qquad g_{i,\mathrm{DC}} = L_i(B)-L_i(A)$', 16),
    ('defs', r'$i$ = held-out test session, $i = 1,\dots,N$ ($N = 128$: MC06 32, MC07 30, MC08 30, YH24LG 36).    '
             r'$k$ = mechanism $\in\{\mathrm{S},\mathrm{AH},\mathrm{WH},\mathrm{DC}\}$'
             ' = sensory, action history, WSLS history, dynamic context.\n'
             r'$t$ = held-out trial;  $T_i$ = number of test trials of session $i$ scored by every model;  '
             r'$\ell_M(i,t) = -\ln P_M(\mathrm{observed\ choice}_{it})$, the per-trial negative log-likelihood (nats).'
             '\n'
             r'$L_i(M)$ = mean held-out NLL of model $M$ in session $i$ (nats/trial);  $\mathcal{M}_{-k}$ = the joint model '
             r'without mechanism $k$.  $g_{ik} > 0$: removing $k$ worsens held-out prediction.'),
]
M5_MODELS = [
    ('eq', r'$A = \mathrm{S} + \mathrm{AH} + \mathrm{WH} + \mathrm{DC}\qquad F = A \setminus \mathrm{S}\qquad '
           r'D = A \setminus \mathrm{AH}\qquad C = A \setminus \mathrm{WH}\qquad B = A \setminus \mathrm{DC}$', 17),
    ('defs', r'$A$ = full joint M5 model;  $F, D, C, B$ = the joint model with one mechanism removed '
             r'($\setminus$ = "without").'
             '\nEvery reduced model was fitted independently on the same sliding windows, so a contrast measures the '
             'conditional predictive gain of that mechanism.'),
]


_I = r'$i$ = held-out test session, $i = 1,\dots,N$ ($N = 128$: MC06 32, MC07 30, MC08 30, YH24LG 36).    '
_K = (r'$k$ = mechanism $\in\{\mathrm{S},\mathrm{AH},\mathrm{WH},\mathrm{DC}\}$'
      ' = sensory, action history, WSLS history, dynamic context.')
THETA = r'$\theta_i = \operatorname{atan2}\!\left(g^{+}_{i,\mathrm{AH}},\;g^{+}_{i,\mathrm{S}}\right)$'
KMEANS = [
    ('eq', r'$\min_{\{\mu_c\}}\;\sum_{i=1}^{N}\;\min_{c\,\in\,\{1,\dots,K\}}\;\left\|\,z_i-\mu_c\,\right\|_2^{2}$'
           r'$\qquad\qquad c_i = \arg\min_c\,\|z_i-\mu_c\|_2$'),
]


def _kmeans_defs(vector, numbering):
    return ('defs', vector + r';  $c$ = cluster;  $\mu_c$ = centroid of cluster $c$;  $K$ = number of clusters;  $c_i$ = '
            r'cluster of session $i$.  K-means, 50 initialisations, fixed seed; spherical (cosine) K-means as a sensitivity check.'
            '\n' + r'$K = 2,\dots,8$ inspected with silhouette and Davies-Bouldin; $K = 2,3,4,5$ reported, $K = 3$ the '
            'predefined target.  Numbering: ' + numbering + '.')


M5_NUMBERING = r'C1 = highest median signed sensory gain $g_{i,\mathrm{S}}$, then descending'
M5_CAVEAT = ('text', 'Without SD scaling the WSLS and dynamic gains are small, so profiles are dominated by sensory versus '
                     'action history.\nNegative held-out gains are kept in the raw exports; clipping defines retained positive '
                     'gain, not true absence of a strategy.')
Z_VECTOR = r'$z_i = (z_{i,\mathrm{S}}, z_{i,\mathrm{AH}}, z_{i,\mathrm{WH}}, z_{i,\mathrm{DC}})$'


def _m5(k, title, heading3, equation3, defs3, distance):
    return page(f'K={k}: {title}', [
        ('1  Unique NLL gain per mechanism', M5_GAIN),
        ('2  What the five fitted M5 models represent', M5_MODELS),
        (heading3, [('eq', equation3), ('defs', defs3)]),
        ('4  Clustering and interpretation', KMEANS + [_kmeans_defs(Z_VECTOR + ' ' + distance, M5_NUMBERING), M5_CAVEAT]),
    ])


_POS = r'$g^{+}_{ik}$ = retained (positive) gain;  '
_UNRESOLVED = r'If $\sum_j g^{+}_{ij} = 0$ the session is unresolved (label 0) and excluded.  '
_THETA_TEXT = r'$\theta_i = 0$: pure sensory;  $\theta_i = \pi/2$: pure action history.'
_ONE_UNIT = '\nAll four coordinates share one unit (nats/trial), so columns are not divided by a standard deviation.'


def m5_l2(k):
    return _m5(k, 'four coordinates, direct unit-L2 and K-means', '3  Normalization used for distances (no column SD scaling)',
               r'$g^{+}_{ik} = \max(g_{ik},\,0)\qquad\qquad z_{ik} \;=\; '
               r'\frac{g^{+}_{ik}}{\sqrt{\sum_{j=1}^{4}\left(g^{+}_{ij}\right)^{2}+\varepsilon^{2}}}\qquad\qquad ' + THETA[1:],
               _POS + r'$j$ = summation index running over the same four mechanisms as $k$;  $\varepsilon = 10^{-12}$ '
               r'(numerical guard);  $z_{ik}$ = unit-L2 direction, $\sum_k z_{ik}^2 = 1$.' '\n' + _UNRESOLVED + _THETA_TEXT
               + _ONE_UNIT, '(unit vectors, Euclidean distance)')


def m5_linf(k):
    return _m5(k, 'four coordinates, direct row L-inf and K-means', '3  Normalization used for distances (no column SD scaling)',
               r'$g^{+}_{ik} = \max(g_{ik},\,0)\qquad\qquad z_{ik} \;=\; \frac{g^{+}_{ik}}{\max_{j}\,g^{+}_{ij}}\qquad\qquad '
               + THETA[1:],
               _POS + r'$j$ = index running over the same four mechanisms as $k$ (the maximum is taken over $j$);  '
               r'$z_{ik}$ = fraction of the session$\prime$s largest gain: the strongest mechanism has $z = 1$.' '\n'
               + _UNRESOLVED + _THETA_TEXT + _ONE_UNIT, '(max-normalized profiles, Euclidean distance)')


def m5_raw(k):
    return _m5(k, 'four coordinates, no normalization, K-means', '3  No normalization before distances',
               r'$g^{+}_{ik} = \max(g_{ik},\,0)\qquad\qquad z_{ik} \;=\; g^{+}_{ik}\qquad\qquad ' + THETA[1:],
               _POS + r'$z_{ik}$ = clustering input, nothing divided out, so gain magnitude (nats/trial) affects the distances.'
               '\n' + _UNRESOLVED + _THETA_TEXT + _ONE_UNIT, '(nats/trial, Euclidean distance)')


def standalone(k):
    return page(f'K={k}: four standalone-model NLLs, per-session exp(-L) shares, K-means', [
        ('1  Held-out NLL of four standalone models', [
            ('eq', r'$L_{ik} \;=\; \frac{1}{T_i}\sum_{t=1}^{T_i}\ell_{k}(i,t),\qquad \ell_k(i,t) = '
                   r'-\ln P_k(\mathrm{observed\ choice}_{it})$'),
            ('defs', _I + '\n' + r'$k$ = standalone model $\in\{\mathrm{S},\mathrm{AH},\mathrm{WH},\mathrm{DC}\}$ = M0 sensory, '
                     'Extended action, Extended WSLS, Pure dynamic (block length).\n'
                     r'$t$ = held-out trial;  $T_i$ = test trials of session $i$ evaluated by all four models;  $L_{ik}$ = mean '
                     'held-out NLL (nats/trial).  No gains and no reference model: each model alone predicts choice (plus its lapse).'),
        ]),
        ('2  What the four fitted models represent', [
            ('text', 'M0 sensory: psychometric sensory model.    Extended action: delta-rule history of own choices, no sensory input.\n'
                     'Extended WSLS: delta-rule win-stay/lose-shift history, no sensory input.    Pure dynamic: block-context '
                     'belief, no sensory input.\nEach model was fitted independently on the same sliding windows (9 training, '
                     '3 validation, 1 test session).'),
        ]),
        ('3  Per-session normalization (rows only)', [
            ('eq', r'$q_{ik} = e^{-L_{ik}}\qquad\qquad w_{ik} \;=\; \frac{q_{ik}}{\sum_{j=1}^{4} q_{ij}}\qquad\qquad '
                   r'\theta_i = \operatorname{atan2}\!\left(w_{i,\mathrm{AH}},\;w_{i,\mathrm{S}}\right)$'),
            ('defs', r'$q_{ik}$ = geometric-mean probability that model $k$ gave the observed choices (higher = better);  '
                     r'$j$ = summation index over the same four models as $k$.' '\n'
                     r'$w_{ik}$ = share of model $k$, $\sum_k w_{ik} = 1$ (L1); equal fit gives 0.25 each.  No column scaling, '
                     'no mean subtraction, no clamping; a shift that raises all four NLLs of a session equally cancels.\n'
                     r'$\theta_i = 45^\circ$: equal sensory and action-history shares.'),
        ]),
        ('4  Clustering and interpretation', KMEANS + [
            _kmeans_defs(r'$z_i = w_i = (w_{i,\mathrm{S}}, w_{i,\mathrm{AH}}, w_{i,\mathrm{WH}}, w_{i,\mathrm{DC}})$ (Euclidean distance)',
                         r'C1 = lowest median sensory NLL $L_{i,\mathrm{S}}$, then ascending'),
            ('text', 'The three history models overlap (all capture choice repetition), so shares are relative standalone fit, '
                     'not unique contributions.\nRaw NLLs are kept in every export.'),
        ]),
    ])


def star(k):
    return page(f'K={k}: four coordinates, zero anchoring and Ward', [
        ('1  Model comparisons and held-out loss', [
            ('eq', r'$g_{i,\mathrm{S}} = L_i(\mathrm{const})-L_i(\mathrm{S})\qquad g_{i,\mathrm{AH}} = L_i(\mathrm{S})-'
                   r'L_i(\mathrm{S{+}AH})\qquad g_{i,\mathrm{WH}} = L_i(\mathrm{S})-L_i(\mathrm{S{+}WH})\qquad '
                   r'g_{i,\mathrm{DC}} = L_i(\mathrm{S})-L_i(\mathrm{S{+}B_{dyn}})$', 16),
            ('defs', _I + _K + '\n' + r'$L_i(M)$ = mean negative log-likelihood of model $M$ on the evaluated held-out test '
                     r'trials of session $i$ (nats/trial);  $g_{ik}$ = gain of mechanism $k$ over its reference model.' '\n'
                     r'const = Bernoulli choice probability fitted only on evaluated training choices, clipped to '
                     r'$[10^{-12},\,1-10^{-12}]$.'),
        ]),
        ('2  What the four fitted models represent', [
            ('eq', r'$\pi_{t+1} = \pi_t + \alpha\,\left(y_t - \pi_t\right),\quad \alpha = \sigma(a)\qquad\qquad '
                   r'h_B(r) = \sigma\!\left(a_h + b_h\,(r-23)\right)$', 18),
            ('defs', r'S = sensory Bayesian choice model, fixed prior 0.5, fitted sensory noise, decision bias and lapses.' '\n'
                     r'$\pi_t$ = prior on trial $t$;  $y_t$ = history target: past choice (S+AH) or past rewarded side (S+WH: '
                     r'stay after reward, shift after error);  $\sigma$ = logistic function;  $a$ = fitted rate parameter.' '\n'
                     r'S+B$_{dyn}$: latent block prior with run-length-dependent switching hazard $h_B$;  $r$ = trials since the '
                     r'last switch;  $a_h, b_h$ = fitted;  block probabilities use past feedback.'),
        ]),
        ('3  Normalization used for distances', [
            ('eq', r'$g^{+}_{ik} = \max(g_{ik},\,0)\qquad u_{ik} = \frac{g^{+}_{ik}}{\mathrm{SD}_{i^\prime}\!\left(g^{+}_{i^\prime k}'
                   r'\right)}\qquad z_{ik} \;=\; \frac{u_{ik}}{\sqrt{\sum_{j=1}^{4} u_{ij}^{2}+\varepsilon^{2}}}$'),
            ('defs', _POS + r'$\mathrm{SD}_{i^\prime}$ = sample SD (ddof = 1) of column $k$ over all sessions $i^\prime$, no '
                     r'centring;  $u_{ik}$ = column-scaled gain;  $j$ = summation index over the four mechanisms;  '
                     r'$\varepsilon = 10^{-12}$.' '\n'
                     'All-zero columns stay zero; non-zero constant columns fail for review. All-zero sessions are unresolved '
                     '(label 0).'),
        ]),
        ('4  Clustering and interpretation', [
            ('eq', r'$\Delta(A,B) \;=\; \frac{n_A\,n_B}{n_A+n_B}\;\left\|\,\bar{z}_A-\bar{z}_B\,\right\|_2^{2}$'),
            ('defs', r'Euclidean Ward on $z_i$ directly (no RBF affinity, spectral embedding or cosine distance);  $A, B$ = two '
                     r'clusters being merged;  $n_A, n_B$ = their sizes;  $\bar{z}_A, \bar{z}_B$ = their centroids;  $\Delta$ = '
                     'merge cost.\n'
                     r'$K = 2,\dots,8$ inspected; the descriptive selected $K$ maximizes silhouette; $K = 2,3,4,5$ reported.  '
                     r'Numbering: C1 = highest median signed sensory gain $g_{i,\mathrm{S}}$, then descending.'),
            ('text', 'Negative held-out gains are kept in the raw exports; clipping defines retained positive gain, not true '
                     'absence of a strategy.'),
        ]),
    ])


def dynamic(vid, description, counts):
    """Selection variant (K3 groups D / A0 / I); counts = {1: n_D, 2: n_A0, 3: n_I}."""

    def make(k):
        return page(f'{vid}: dynamic-context session selection (no clustering)', [
            ('1  Unique dynamic-context gain', [
                ('eq', r'$g_{i,\mathrm{DC}} = L_i(B)-L_i(A)\qquad\qquad g_{i,\mathrm{S}} = L_i(F)-L_i(A)\qquad\qquad '
                       r'\rho_i = \frac{g_{i,\mathrm{DC}}}{\max\left(g_{i,\mathrm{S}},\;0.001\right)}$'),
                ('defs', _I + '\n' + r'$L_i(M)$ = mean held-out NLL of model $M$ over the shared trials (nats/trial);  $A$ = full '
                         r'joint M5;  $B$ = M5 without dynamic context;  $F$ = M5 without sensory.' '\n' r'$\rho_i$ = dynamic/sensory '
                         'ratio (denominator floored at 0.001 nats/trial).'),
            ]),
            ('2  Selection rule for this variant', [
                ('eq', r'$\mathrm{D}:\;\; w^{\mathrm{dyn}}_i > 0.001\;\;\wedge\;\;$' + _rule_tex(vid), 18),
                ('defs', f'{vid}: {description}.  ' + r'$w^{\mathrm{dyn}}_i$ = fitted dynamic-component weight (active above 0.001).' '\n'
                         + 'Gains and ratios use the held-out TEST session of this window. The same session defines and describes the groups; comparisons are descriptive.'),
            ]),
            ('3  Groups in every figure', [
                ('text', f'D = selected (n = {counts[1]}).    A0 = active dynamic component, not selected (n = {counts[2]}).    '
                         f'I = inactive dynamic component, ' + r'$w^{\mathrm{dyn}}_i \leq 0.001$' + f' (n = {counts[3]}).\n'
                         'The same held-out test sessions and trials as the clustering runs; no clustering is performed here.'),
            ]),
            ('4  Interpretation', [
                ('text', 'B - A removes the whole dynamic-context component, so D sessions show predictive value of context '
                         'tracking, not block-age hazard specifically.\nSee 00_selection for the block-age-specific M2 static - '
                         'dynamic annotation, bootstrap intervals and convergence. Behaviour is descriptive; sessions and events '
                         'are dependent.'),
            ]),
        ])
    return make


def _rule_tex(vid):
    from post_analysis.m5_dynamic_selected.selection import VARIANTS
    kind, threshold = {v[0]: (v[1], v[2]) for v in VARIANTS}[vid]
    if kind == 'absolute':
        return r'$g^{\mathrm{test}}_{i,\mathrm{DC}} > ' + f'{threshold:g}' + r'$'
    if kind == 'ratio':
        return r'$g^{\mathrm{test}}_{i,\mathrm{DC}} > 0\;\;\wedge\;\;\rho^{\mathrm{test}}_i \geq ' + f'{threshold:g}' + r'$'
    return r'$g^{\mathrm{test}}_{i,\mathrm{DC}} > ' + f'{threshold:g}' + r'$'
