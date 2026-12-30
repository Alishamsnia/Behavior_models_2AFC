"""Publication-style figures and a self-contained scientific analysis report."""
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from .analysis import MICE, PHASES

COLORS = {"MC06": "#0072B2", "MC07": "#D55E00", "Equal mouse": "#252525"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.titleweight": "bold", "savefig.facecolor": "white"})


def shell(title, subtitle, rows=1, cols=1, size=(11.7, 8.3)):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.subplots_adjust(left=.09, right=.96, bottom=.16, top=.80, hspace=.57, wspace=.32)
    fig.text(.07, .95, title, size=19, weight="bold", va="top")
    fig.text(.07, .895, textwrap.fill(subtitle, width=130), size=10.5, va="top", linespacing=1.4)
    return fig, axes


def footer(fig, text, page):
    fig.text(.07, .065, text, size=8.4, va="top", linespacing=1.45, color="#444444")
    fig.text(.965, .035, str(page), ha="right", size=9, color="#666666")


def save(fig, out, name, pdf):
    folder = out / "figures"; folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=180)
    fig.savefig(folder / f"{name}.svg")
    pdf.savefig(fig)
    plt.close(fig)


def fmt_effect(row):
    return f"{row.contrast * 100:+.2f} pp [{row.ci_low * 100:+.2f}, {row.ci_high * 100:+.2f}]"


def verdict(results, cv):
    r = results[results.subject.eq("Equal mouse")]
    common = r[r.condition.eq("common")].iloc[0]
    rare = r[r.condition.eq("rare")].iloc[0]
    forward = cv[cv.subject.eq("Equal mouse") & cv.scheme.eq("forward")].iloc[0]
    if common.ci_low > 0 and rare.ci_low > 0 and forward.gain_nats_per_trial > 0:
        return "A late-block shift is present; duration awareness remains an exploratory interpretation."
    return "The primary analysis does not establish block-end anticipation."


def summary_page(out, results, cv, metadata, pdf):
    fig = plt.figure(figsize=(11.7, 8.3)); fig.patch.set_facecolor("white")
    fig.text(.07, .94, "Cluster 3 | Does block age add information?", size=21, weight="bold")
    fig.text(.07, .875, verdict(results, cv), size=13, color="#333333")
    fig.text(.07, .81, "Cohort and primary comparison", size=13, weight="bold")
    description = f"Frozen Ward K=5 Cluster 3: 16 sessions, 2 mice (MC06: 5; MC07: 11).\n{metadata['primary_trials']:,} valid choices at formal block ages 8-28; 147 completed biased blocks.\nPrimary contrast: ages 22-28 minus ages 8-21, with current stimulus and observed history controlled."
    fig.text(.07, .775, description, size=11, va="top", linespacing=1.6)
    headers = ["Cohort", "Current common stimulus", "Current rare stimulus"]
    rows = []
    for mouse in [*MICE, "Equal mouse"]:
        rows.append([mouse, *[fmt_effect(results[(results.subject == mouse) & (results.condition == kind)].iloc[0]) for kind in ["common", "rare"]]])
    ax = fig.add_axes([.07, .445, .88, .18]); ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1], colWidths=[.18, .41, .41])
    table.auto_set_font_size(False); table.set_fontsize(10)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E8EDF1" if i == 0 else ("#F4F6F8" if i % 2 else "white"))
        if i == 0: cell.set_text_props(weight="bold")
    fig.text(.07, .412, "Values are changes in P(choose opposite the current block), in percentage points.\nBrackets: 95% conditional moving-block bootstrap intervals; neighboring blocks resampled in groups of 3.", size=9.5, va="top", linespacing=1.4)
    cvrow = cv[(cv.subject == "Equal mouse") & (cv.scheme == "forward")].iloc[0]
    fig.text(.07, .315, "Prediction of later whole blocks", size=13, weight="bold")
    fig.text(.07, .275, f"Equal-mouse held-out gain from adding age: {cvrow.gain_nats_per_trial:+.5f} nats/trial.\nFixed-prediction 95% interval: [{cvrow.gain_ci_low:+.5f}, {cvrow.gain_ci_high:+.5f}].\nPositive favors the age model; negative favors the otherwise identical history-only baseline.", size=11, va="top", linespacing=1.6)
    footer(fig, "Exploratory association in two selected mice. Cluster labels reused the same choices. Intervals are conditional on these sessions,\nfixed observed covariates and overlap support; they are not mouse-population confidence intervals or evidence of a unique internal timer.", 1)
    save(fig, out, "01_summary", pdf)


def support_page(out, full, d, blocks, pdf):
    fig, ax = shell("Data support and the task clock", "Formal recorded block boundaries; omissions retain their original trial positions. Final blocks are right-censored.", 2, 2)
    for mouse in MICE:
        g = blocks[blocks.subject.eq(mouse) & blocks.complete]
        counts = g.observed_length.value_counts().reindex(range(22, 29), fill_value=0)
        ax[0, 0].plot(counts.index, counts, "o-", color=COLORS[mouse], label=f"{mouse}: {len(g)} complete")
    ax[0, 0].set(xlabel="Completed block length (trials)", ylabel="Blocks", title="Recorded block lengths"); ax[0, 0].legend(fontsize=8)
    for mouse in MICE:
        g = d[d.subject.eq(mouse)]
        count = g.groupby("block_age").size()
        ax[0, 1].plot(count.index, count, "o-", color=COLORS[mouse], label=mouse, ms=3)
    ax[0, 1].set(xlabel="Formal block age (trial)", ylabel="Valid choices", title="Available targets by age"); ax[0, 1].legend(fontsize=8)
    biased = full[full.warm_up.eq(0) & full.true_block.isin(["S", "L"])]
    for mouse in MICE:
        g = biased[biased.subject.eq(mouse)].groupby("block_age").is_rare.mean()
        ax[1, 0].plot(g.index, g, "o-", color=COLORS[mouse], label=mouse, ms=3)
    ax[1, 0].set(xlabel="Formal block age (trial)", ylabel="Fraction of rare stimuli", title="Stimulus statistics vary with age", xlim=(1, 28), ylim=(0, .6))
    labels = []; counts = []
    for mouse in MICE:
        for phase in PHASES:
            labels.append(mouse + "\n" + phase)
            g = d[d.subject.eq(mouse) & d.phase.eq(phase)]
            counts.append([int((~g.is_rare).sum()), int(g.is_rare.sum())])
    counts = np.asarray(counts)
    ax[1, 1].bar(np.arange(6), counts[:, 0], color="#7E9BAA", label="Common")
    ax[1, 1].bar(np.arange(6), counts[:, 1], bottom=counts[:, 0], color="#B7C9D0", label="Rare")
    ax[1, 1].set_xticks(range(6), labels, fontsize=7); ax[1, 1].set(ylabel="Valid choices", title="Support by mouse and age band"); ax[1, 1].legend(fontsize=8)
    footer(fig, "No rare stimuli occur in the first four formal block trials. Primary modeling starts at trial8; current physical duration and block direction\nare represented categorically. Later ages contain only surviving blocks, motivating complete-block and threshold sensitivities.", 2)
    save(fig, out, "02_data_support", pdf)


def raw_adjusted_page(out, d, pdf):
    phase = pd.read_csv(out / "tables/three_phase_standardized_probabilities.csv")
    fig, ax = shell("Observed behavior and adjusted age profiles", "Common and rare stimuli are shown separately. Raw points and adjusted profiles represent different covariate distributions.", 2, 2)
    for j, (rare, kind) in enumerate([(False, "common"), (True, "rare")]):
        for mouse in MICE:
            g = d[d.subject.eq(mouse) & d.is_rare.eq(rare)]
            raw = g.groupby(["session_id", "phase"], observed=True).against_block.mean().groupby("phase").mean().reindex(PHASES)
            ax[0, j].plot(range(3), raw, "o-", color=COLORS[mouse], label=mouse)
            v = phase[phase.subject.eq(mouse) & phase.condition.eq(kind)].iloc[0]
            ax[1, j].plot(range(3), v[list(PHASES)].to_numpy(float), "o-", color=COLORS[mouse], label=mouse)
        for row in range(2):
            ax[row, j].set_xticks(range(3), PHASES)
            ax[row, j].set(xlabel="Formal block trial", ylabel="P(opposite-block choice)", ylim=(0, 1), title=f"{'Observed, equal-session means' if row == 0 else 'Adjusted three-band sensitivity'} | {kind}")
            ax[row, j].legend(fontsize=8)
    footer(fig, "Adjusted profiles use the same exact-stimulus/direction overlap reference rows at every age, with nuisance history held fixed.\nLines are descriptive fitted means; these panels do not carry confidence bands. Primary uncertainty is shown on the next page.", 3)
    save(fig, out, "03_raw_and_adjusted_profiles", pdf)


def effects_page(out, results, draws, pdf):
    fig, ax = shell("Primary result | late minus earlier choices", "A positive value means more choices toward the opposite block at ages22-28, after adjustment for stimulus and observed history.", 1, 2)
    displayed = results[results.condition.isin(["common", "rare"])]
    shared_limits = (min(-2, displayed.ci_low.min() * 100 - 2), max(2, displayed.ci_high.max() * 100 + 2))
    for j, kind in enumerate(["common", "rare"]):
        g = results[results.condition.eq(kind)].set_index("subject").loc[[*MICE, "Equal mouse"]]
        for i, (mouse, row) in enumerate(g.iterrows()):
            ax[0, j].plot([row.ci_low * 100, row.ci_high * 100], [i, i], color=COLORS[mouse], lw=2)
            ax[0, j].scatter(row.contrast * 100, i, color=COLORS[mouse], s=65, zorder=3)
            ax[0, j].annotate(f"{row.contrast * 100:+.1f}", (row.contrast * 100, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
        ax[0, j].axvline(0, color=".65", ls="--", lw=1)
        ax[0, j].set_yticks(range(3), [*MICE, "Equal mouse"])
        ax[0, j].set(xlabel="Late - earlier probability (percentage points)", title=f"Current {kind} stimulus", ylim=(2.65, -.65))
        ax[0, j].set_xlim(*shared_limits)
    footer(fig, f"95% pointwise percentile intervals: {draws.replicate.nunique():,} refits, circular groups of3 neighboring formal blocks within each session.\nSame 16 sessions and observed histories; equal-session means within mouse, then equal weighting of the two mice. No population-level test.", 4)
    save(fig, out, "04_primary_effects", pdf)


def cv_page(out, sessions, summary, pdf):
    fig, ax = shell("Does age improve prediction of held-out blocks?", "Baseline and age models use identical nuisance predictors and folds. Positive held-out log-loss gain favors adding age.", 1, 2)
    shared_limits = (min(0, sessions.gain_nats_per_trial.min()) * 1.15 - .0001, max(0, sessions.gain_nats_per_trial.max()) * 1.15 + .0001)
    for j, scheme in enumerate(["forward", "interleaved"]):
        g = sessions[sessions.scheme.eq(scheme)].sort_values(["subject", "session_id"])
        for i, row in enumerate(g.itertuples()):
            ax[0, j].scatter(row.gain_nats_per_trial, i, color=COLORS[row.subject], s=35)
        labels = [r.subject + " " + r.session_id.rsplit("_", 2)[-2][4:] for r in g.itertuples()]
        ax[0, j].set_yticks(range(len(g)), labels, fontsize=7.5)
        ax[0, j].axvline(0, color=".65", ls="--", lw=1)
        equal = summary[summary.scheme.eq(scheme) & summary.subject.eq("Equal mouse")].iloc[0]
        ax[0, j].set(xlabel="Baseline NLL - age-model NLL (nats/trial)", title=f"{'Forward: primary validation' if j == 0 else 'Interleaved: sensitivity'}\nEqual-mouse gain {equal.gain_nats_per_trial:+.5f}")
        ax[0, j].invert_yaxis()
        ax[0, j].set_xlim(*shared_limits)
    footer(fig, "Forward folds train only on earlier whole blocks within each session and predict later disjoint blocks; the first half supplies initial training.\nInterleaved folds cover every target once but may use later training histories. All predictions are one-step conditional on observed prior trials.", 5)
    save(fig, out, "05_held_out_prediction", pdf)


def sensitivity_page(out, sensitivities, results, pdf):
    fig, ax = shell("How fitted shifts depend on the specification", "Exploratory point-estimate checks; Primary has an equal-mouse 95% interval. Positive means common errors or rare accuracy.", 1, 2)
    fig.subplots_adjust(left=.27, right=.96, bottom=.21, wspace=.30)
    specs = sensitivities.specification.drop_duplicates().tolist()
    labels = {"primary": "Primary", "three_phase": "Three age bands", "linear_plus_late_hinge": "Linear age + late hinge", "ten_lags": "10-trial history", "two_memory_scales": "Two history timescales", "nonlinear_history": "Nonlinear history", "mouse_specific_history": "Mouse-specific history", "static_context_prior": "Constant-hazard prior", "completed_blocks": "Completed blocks only", "exclude_first_biased": "Exclude first biased block", "hardest_stimuli": "Hardest stimuli only", "late_from_trial23": "Late starts at trial23", "weaker_penalty": "Weaker penalty", "stronger_penalty": "Stronger penalty"}
    for j, kind in enumerate(["common", "rare"]):
        for mouse, marker in [("MC06", "o"), ("MC07", "s"), ("Equal mouse", "D")]:
            g = sensitivities[sensitivities.condition.eq(kind) & sensitivities.subject.eq(mouse)].set_index("specification").reindex(specs)
            offset = {"MC06": -.16, "MC07": .16, "Equal mouse": 0}[mouse]
            ax[0, j].scatter(g.contrast * 100, np.arange(len(specs)) + offset, color=COLORS[mouse], marker=marker, s=25, label=mouse)
        ax[0, j].axvline(0, color=".65", ls="--", lw=1)
        ax[0, j].set_yticks(range(len(specs)), [labels[s] for s in specs] if j == 0 else [""] * len(specs), fontsize=8)
        primary = results[results.subject.eq("Equal mouse") & results.condition.eq(kind)].iloc[0]
        ax[0, j].plot([primary.ci_low * 100, primary.ci_high * 100], [0, 0], color=COLORS["Equal mouse"], lw=1.4, zorder=1)
        ax[0, j].set(xlabel="Change in P(opposite-block choice), pp", title=f"Current {kind} stimulus", xlim=(-6, 12))
        ax[0, j].set_xticks([-5, 0, 5, 10])
        ax[0, j].invert_yaxis()
    handles, legend_labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.60, .105), ncol=3, frameon=False, fontsize=9)
    footer(fig, "Subset/three-band specifications may change overlap support, so differences are robustness checks, not paired hypothesis tests.\nThe saved leave-one-session-out table additionally reports influence of each session. None of these analyses identifies a unique cognitive mechanism.", 6)
    save(fig, out, "06_sensitivity", pdf)


METHODS = """## Scope and interpretation
This is analysis 1 only: whether formal block age adds information about observed choices beyond physical stimulus and specified causal histories in frozen K5 Cluster 3. It does not implement a rare-event perturbation analysis, compare clusters, or refit the original Bayesian models. K5-C3 equals K3-C3 exactly. Selecting clusters and characterizing them with the same choices makes these findings exploratory.

## Inputs and reconstruction
All 16 original sessions are rejoined to MC06/MC07_final_data.csv by date and zero-based source trial index. Trial populations, duration, category, block, warm-up, outcome, reverse contingency and physical lick-side choices are verified. The complete timeline is retained. Block age counts every row, including omissions; formal boundaries are never shifted into preceding rare runs. No optogenetic, jittered or anti-bias trials occur in this cohort. Saved constant-hazard pre-choice priors are used only as an additional-history sensitivity and come from models fitted to earlier sessions.

## Eligibility
The primary target is every valid, non-warm-up choice in a biased block at formal ages8-28. Missing previous choices do not delete target rows: their history signals are zero and explicit omission indicators are included. The first four trials have no rare stimuli. The primary age restriction reduces the forced-prefix confound and permits five preceding trial positions without crossing the current block start. Causal longer-memory traces remain session-continuous. Final blocks are retained as observed right-censored blocks; completed-only and first-biased-block exclusions are sensitivities. Long realized blocks necessarily supply later ages; age is not randomized within a trial.

## Response and nuisance model
The binary response is choosing opposite the current block's common category: long in S blocks and short in L blocks. This equals an error for a current common stimulus and a correct choice for a current rare stimulus. Current physical duration crossed with formal block direction is categorical (fixed treatment coding); session intercepts and session-specific side offsets control session/side preferences. Session reference offsets are dropped to avoid redundant global direction terms.

History predictors are signed actions, signed WSLS signals, signed reward indicators and missingness at lags1-5; action/WSLS signs are oriented relative to the CURRENT block. On valid two-choice trials, WSLS=choice*(2correct-1) is identical to feedback category, so category history is not duplicated. Additional exponentially weighted action, WSLS and missingness traces (alpha=.05) start beyond lag5; they reset only at session onset, use zero initialization, and decay through missing feedback. Session progress (trial index/300 and its square) and biased-block order are covariates. These control observed progression, not an animal's known clock. The primary model shares history coefficients across mice; mouse-specific history is a sensitivity.

## Age terms and primary estimand
The primary age model adds four indicators: late(age>=22) x mouse x current-common/rare status. The baseline has exactly the same nuisance terms and no explicit age terms. Effects are therefore specific to each mouse and current stimulus class. No assumption is made that common and rare effects have the same sign. Three-band age, linear-plus-late-hinge, and a trial23 late threshold are prespecified sensitivities; a switch after trial22 first changes the following trial's pre-choice hazard.

For standardization, each session's exact-duration x block-direction cells must have both earlier and late targets. Cell weight is the smaller phase count. Reference mass is split equally across phases and across observed rows within each cell/phase. The SAME nuisance reference rows are predicted at earlier and late ages. Results average sessions equally within mouse, and mice equally; common/rare are reported separately. A balanced summary averages the common and rare contrasts 50:50 rather than following their changing prevalence. Three-band sensitivity requires all three phases in a cell and averages ages8-21 equally. Current-stimulus overlap does NOT imply complete history-overlap or causal exchangeability. These are conditional fitted contrasts, not interventions that randomize age.

## Estimation and diagnostics
The objective is summed Bernoulli negative log likelihood plus 0.5*sum(lambda_j*beta_scaled_j^2). Lambda=.5 for stimulus, history, progression and age slopes; session/intercept offsets are unpenalized. Continuous history/progression features use weighted TRAINING-only centering/scaling; binary treatment/age columns retain 0/1 units. Constant columns in a training sample are excluded. Newton fits require a finite coefficient vector and maximum gradient divided by sample weight below1e-7. Coefficients, active dimensions, conditioning/rank and every bootstrap/CV convergence are exported. Penalties .05 and2 are sensitivity choices, not selected using the results.

## Uncertainty
Primary 95% pointwise percentile intervals use1000 conditional refits. Within each observed session, circular groups of3 consecutive formal blocks are resampled until the original eligible-block count is reached. Original trial rows keep their already-constructed histories; blocks are never stitched into artificial timelines. The ORIGINAL overlap reference and its covariates remain fixed. These intervals quantify conditional regression uncertainty in the selected sessions, not animal-population uncertainty, label uncertainty, or all possible history-model misspecification. Circular resampling approximately preserves neighboring-block dependence but assumes local stationarity after modeled progression. A500-refit independent-block sensitivity samples separately within session AND block direction, preserving the original number of short/long blocks and identified side offsets. Leave-one-session-out estimates are also saved. No uncorrected trial-level t tests or population p-values are reported.

## Prediction validation
Primary validation is three forward folds within every session: the first half of eligible blocks supplies initial training, later whole blocks are partitioned into three disjoint successive chunks, and each fold trains only on blocks preceding its targets in the same session. Nuisance coefficients and scaling are fitted using training weights only. Baseline and age models share folds. Their paired held-out NLL differences are averaged within session, within mouse, then across mice equally. These are conditional one-step choice predictions given actual preceding trials, not simulations or forecasts of an entire unobserved block. Five interleaved whole-block folds are a sensitivity; later training histories can contain earlier held-out actions, so forward results take priority. Fixed-prediction gain intervals use circular groups of min(3,n_blocks-1) within session (minimum1); shortening for sessions with three or fewer validation blocks avoids deterministic resampling. This is conditional on fitted predictions, not a refit of the entire CV procedure. Same-session cluster selection remains even with this CV.

## Sensitivities and limits
Saved sensitivity results cover three bands; linear age plus hinge; ten history lags; two memory timescales; nonlinear tail/lag interactions; mouse-specific history; the existing constant-hazard pre-choice prior; completed blocks; exclusion of the first biased block; hardest presented durations0.8/1.7s; threshold23; and weaker/stronger penalties. Ten-lag analyses retain zero-initialized session histories and can cross the formal block boundary at ages8-10; this is explicit and causal. The original slow tail still begins at lag6 in that sensitivity, so overlap with lags6-10 is intentional redundant memory coverage, not duplicated columns.

Only two mice are represented (5 and11 sessions); MC06 C3 sessions are early in training. Rare late support is168 choices, and exact sensory support reduces the standardization population further. There are no near-boundary or zero-evidence stimuli:0.8 and1.7s are the hardest presented durations. A late age association can reflect omitted/nonlinear history, engagement, or survival composition, and cannot demonstrate conscious awareness or a unique latent block clock. Absence of positive effects does not prove the animal lacks duration information. Unit-test recovery is numerical fixed-design validation, not a behavioral false-positive or power simulation.
"""


def write_markdown(out, results, cv, sensitivities, metadata):
    lines = ["# Cluster 3 block-age analysis", "", "**" + verdict(results, cv) + "**", "", "Primary contrast: change in opposite-block choice probability at ages22-28 versus8-21, after adjustment.", "", "| Mouse | Common stimulus: effect [95% interval] | Rare stimulus: effect [95% interval] |", "|---|---|---|"]
    for mouse in [*MICE, "Equal mouse"]:
        lines.append("| " + mouse + " | " + " | ".join(fmt_effect(results[(results.subject == mouse) & (results.condition == kind)].iloc[0]) for kind in ["common", "rare"]) + " |")
    lines += ["", "Positive contrasts indicate increased choice toward the opposite block. On common stimuli this means more errors; on rare stimuli it means greater accuracy. A shared positive shift would be consistent with weakened current-block bias. Opposing signs may instead reflect changes in sensory discrimination or history use.", "", "## Held-out predictive results", "", "| Validation | Mouse | Gain from age (nats/trial) | Fixed-prediction 95% interval |", "|---|---|---:|---|"]
    for row in cv.itertuples():
        lines.append(f"| {row.scheme} | {row.subject} | {row.gain_nats_per_trial:+.6f} | [{row.gain_ci_low:+.6f}, {row.gain_ci_high:+.6f}] |")
    lines += ["", "Positive gain favors the age model; negative gain favors the history-only baseline. Forward validation is primary. Gain intervals resample paired block losses with the fitted out-of-fold predictions fixed; they do not include refitting uncertainty for the entire CV procedure.", "", "## What these results support", "", "The fitted late-block contrasts point toward a modest relaxation of current-block choice bias. This is compatible with anticipation but is not specific to it. The common-stimulus contrast reflects additional errors, while the rare-stimulus contrast reflects improved accuracy; displaying them separately prevents a changing rare/common mixture from creating an apparent effect.", "", "MC06 and MC07 need not express the same effect: their estimates and interval widths must be read separately. The equal-mouse result describes only these two animals. Thirteen alternative specifications and leave-one-session-out estimates are provided to assess sensitivity, not to select a favorable model or claim replication.", "", "The primary forward validation does not show a positive point improvement from adding explicit age. Therefore, the full-data fitted shift should not be described as a validated predictive signature of an internal block timer. It also does not prove duration information is absent: the signal may be small, the history baseline may absorb temporal information, or the selected regression may be misspecified.", "", f"Primary sample: {metadata['primary_trials']} choices, {metadata['primary_biased_blocks']} observed biased blocks with eligible targets,16 sessions,2 mice. Complete-block count:147; all observed biased blocks:163.", "", "## Files", "", "- `cluster3_block_age_report.pdf`: eight-page figure and methods report.", "- `figures/`: PNG and editable SVG versions of every figure.", "- `tables/primary_results.csv`: mouse-specific and equal-mouse effects and intervals.", "- `tables/held_out_predictions.csv`: every conditional CV probability and log loss.", "- `tables/sensitivity_results.csv`: all prespecified alternative specifications.", "- `tables/leave_one_session_out.csv`: individual-session influence.", "- `tables/annotated_full_timeline.csv`: original source indices and causal history fields.", "- `input_source_manifest.json`: SHA256 of every source, rechecked unchanged at completion.", "", "## Reproduce", "", "```bash", "python -m post_analysis.cluster3_block_age --bootstrap 1000 --sensitivity-bootstrap 500", "```", "", METHODS]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def text_page(out, title, sections, page, name, pdf):
    fig = plt.figure(figsize=(11.7, 8.3)); fig.patch.set_facecolor("white")
    fig.text(.07, .94, title, size=20, weight="bold", va="top")
    y = .855
    for heading, body in sections:
        fig.text(.07, y, heading, size=12, weight="bold", va="top"); y -= .034
        for line in textwrap.wrap(body, width=123):
            fig.text(.07, y, line, size=10.2, va="top"); y -= .022
        y -= .025
    if y < .105:
        raise RuntimeError(f"Report text page overflows: {name}, y={y}")
    footer(fig, "Detailed model definitions, limitations and reproduction command: README.md. Trial-level source indices and numerical results are in tables/.", page)
    save(fig, out, name, pdf)


def make_report(out, full, d, blocks, results, draws, cv_sessions, cv, sensitivity, metadata):
    out = Path(out)
    with PdfPages(out / "cluster3_block_age_report.pdf") as pdf:
        summary_page(out, results, cv, metadata, pdf)
        support_page(out, full, d, blocks, pdf)
        raw_adjusted_page(out, d, pdf)
        effects_page(out, results, draws, pdf)
        cv_page(out, cv_sessions, cv, pdf)
        sensitivity_page(out, sensitivity, results, pdf)
        text_page(out, "Methods | a conditional test of block age", [
            ("Data and the trial clock", "Frozen K5-C3 membership is retained. Original CSV timelines and physical choices are verified against the saved audit. Formal recorded boundaries define block age; no transition is moved backward using later stimulus information. Omissions remain in the clock and history. Targets are valid non-warm-up biased-block choices at ages8-28. Final blocks are right-censored, not treated as known complete blocks."),
            ("What the logistic model controls", "The response is choosing opposite the current block's common category. Nuisance terms include exact physical duration crossed with block direction, session intercepts and session-specific side offsets; five prior actions, WSLS/category feedback, outcomes and missingness indicators; slow action/feedback/missingness traces beyond lag5 (alpha=.05); session progress and block order. Histories are causal and session-continuous. Formal block labels are observer-defined covariates, not evidence that the animal knows the block."),
            ("Primary age comparison and averaging", "Four late-age indicators allow separate common/rare effects for each mouse. The baseline has the same nuisance terms without explicit age. Shared exact-duration/direction cells define fixed within-session reference weights. Identical nuisance rows are predicted at earlier and late ages. Session means are averaged within each mouse, then the two mice equally. History overlap is not guaranteed merely by matching stimulus cells. These are fitted conditional contrasts, not randomized causal effects."),
            ("Estimation and uncertainty", f"Weak ridge penalty lambda=.5 applies to slopes; session/intercept offsets are unpenalized. Continuous features are scaled using training rows only. Primary fits are full rank and convergence is audited. The {metadata['bootstrap_repetitions']:,} moving-block bootstrap refits resample groups of3 neighboring formal blocks within each session while keeping the original overlap reference fixed. The intervals are pointwise and conditional on these observed sessions; they are not confidence intervals across an animal population."),
        ], 7, "07_methods", pdf)
        text_page(out, "Validation, interpretation and practical limits", [
            ("Whole-block forward prediction", "Within every session, the first half of eligible blocks provides initial training. Later blocks form three successive disjoint validation chunks; each model is trained only on earlier blocks of that session. Scaling is training-only, and the baseline and age models share folds. Predictions use actual observed past feedback, so they are one-step conditional predictions rather than unobserved-block forecasts. Five interleaved folds are a secondary sensitivity. Paired gain intervals keep the fitted out-of-fold predictions fixed."),
            ("How to interpret the observed shift", "A rise in opposite-block choices on both common and rare stimuli is compatible with reduced current-block bias near the expected end. Here the fitted shifts are modest and differ across mice, while the primary held-out point gain is not positive. This combination does not establish block-end anticipation. It does not rule out weak duration information, nor establish equivalence of age and no-age models. Baseline history and progression predictors can themselves carry indirect information about age."),
            ("Robustness checks", "Prespecified alternatives vary the age function, use10 history lags or a second memory timescale, allow nonlinear or mouse-specific history terms, add the existing constant-hazard pre-choice prior, exclude incomplete or first biased blocks, use hardest stimuli only, start late at trial23, and change the penalty. Independent-block intervals and leave-one-session-out influence are saved. Sensitivities are not selected by which gives the largest effect."),
            ("Limits and reproducibility", "Only two mice contribute, with5 and11 sessions; there are168 late rare-stimulus choices. Cluster selection reused the same choices. Later ages preferentially sample surviving long blocks. Circular moving-block resampling approximately handles neighboring dependence, not all nonstationarity or shared label uncertainty. There are no near-boundary stimuli:0.8 and1.7s are the hardest presented. Reproduce with: python -m post_analysis.cluster3_block_age --bootstrap 1000 --sensitivity-bootstrap 500. Original inputs and previous model/cluster results are unchanged."),
        ], 8, "08_validation_and_limits", pdf)
    write_markdown(out, results, cv, sensitivity, metadata)
