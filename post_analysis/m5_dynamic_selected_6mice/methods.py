"""Page 2 (methods) for one selection variant: methods_math.dynamic, written for the six-mouse cohort."""
from post_analysis.cluster_report_pages import methods_math as mm
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import COUNTS

_N = sum(COUNTS.values())
_I = (rf'$i$ = held-out test session, $i = 1,\dots,N$ ($N = {_N}$: ' + ', '.join(f'{m} {n}' for m, n in COUNTS.items()) + ').')


def page(vid, description, counts):
    def make(k):
        return mm.page(f'{vid}: dynamic-context session selection (no clustering)', [
            ('1  Unique dynamic-context gain', [
                ('eq', r'$g_{i,\mathrm{DC}} = L_i(B)-L_i(A)\qquad\qquad g_{i,\mathrm{S}} = L_i(F)-L_i(A)\qquad\qquad '
                       r'\rho_i = \frac{g_{i,\mathrm{DC}}}{\max\left(g_{i,\mathrm{S}},\;0.001\right)}$'),
                ('defs', _I + '\n' + r'$L_i(M)$ = mean held-out NLL of model $M$ over the shared trials (nats/trial);  $A$ = full '
                         r'joint M5;  $B$ = M5 without dynamic context;  $F$ = M5 without sensory.' '\n' r'$\rho_i$ = dynamic/sensory '
                         'ratio (denominator floored at 0.001 nats/trial).'),
            ]),
            ('2  Selection rule for this variant', [
                ('eq', r'$\mathrm{D}:\;\; w^{\mathrm{dyn}}_i > 0.001\;\;\wedge\;\;$' + mm._rule_tex(vid), 18),
                ('defs', f'{vid}: {description}.  ' + r'$w^{\mathrm{dyn}}_i$ = fitted dynamic-component weight (active above 0.001).' '\n'
                         + 'Gains and ratios use the held-out TEST session of this window. The same session defines and describes the '
                           'groups; comparisons are descriptive.'),
            ]),
            ('3  Groups in every figure', [
                ('text', f'D = selected (n = {counts[1]}).    A0 = active dynamic component, not selected (n = {counts[2]}).    '
                         f'I = inactive dynamic component, ' + r'$w^{\mathrm{dyn}}_i \leq 0.001$' + f' (n = {counts[3]}).\n'
                         'The same held-out test sessions, trials and gains as the five-feature six-mouse clustering run; '
                         'no clustering is performed here.'),
            ]),
            ('4  Interpretation', [
                ('text', 'B - A removes the whole dynamic-context component, so D sessions show predictive value of context '
                         'tracking, not block-age hazard specifically.\nSelection rules and thresholds are those of version3 '
                         '(dynamic_context_selected_sessions_m5). Behaviour is descriptive; sessions and events are dependent.'),
            ]),
        ])
    return make
