"""Shared plotting style constants for the project plotting modules."""

# The two models, in every figure.
MODEL_COLOURS = {'BE': '#4682B4', 'SC': '#FF8C00'}      # steel blue, dark orange

# Per-parameter colours, used across SBI posterior / diagnostic plots.
PARAM_COLOURS = {
    'sigma_percep': '#1f77b4',   # blue
    'A_repulsion':  '#ff7f0e',   # orange
    'eta_learning': '#2ca02c',   # green
    'eta_relax':    '#d62728',   # red
    'gamma':        '#9467bd',   # purple (SC)
    'sigma_update': '#8c564b',   # brown  (SC)
}

# Per-parameter names for axis labels: the lab manuscript's (its Fig S4E).
PARAM_LABELS = {
    'sigma_percep': 'perceptual noise',
    'A_repulsion':  'repulsion',
    'eta_learning': 'learning rate',
    'eta_relax':    'forgetting rate',
    'gamma':        'belief inertia',
    'sigma_update': 'update width',
}

# Per-call colours for the model-identification figures: BE and SC as everywhere, the calls without a winner grey.
CALL_COLOURS = {**MODEL_COLOURS, 'Unclear': '#bdbdbd', 'Split': '#6e6e6e'}

# How figures and tables name the calls: 'Split' (votes both ways) would read as split 1 or 2.
CALL_NAMES = {'BE': 'BE', 'SC': 'SC', 'Unclear': 'Unclear', 'Split': 'Tied'}

# Per-condition colours for the opto / masking session breakdown.
CONDITION_COLOURS = {
    'baseline': '#1f77b4', 'regular': '#1f77b4', 'masking': '#ff7f0e',
    'all_opto': '#2ca02c', 'opto_off': '#9467bd', 'opto_on': '#d62728',
    'post_opto': '#8c564b',
}

# Per-distribution colours and per-session-type markers for the experiment
# overview / timeline plots. Hard-A / Hard-B are this project's distributions,
# so these live project-side, not in the task-agnostic behav_utils.
DIST_COLOURS = {'Uniform': '#1f77b4', 'Hard-A': '#d62728', 'Hard-B': '#2ca02c'}
TYPE_MARKERS = {'regular': 'o', 'masking': 's', 'opto': '^', 'washout': 'D'}

# The lab manuscript's colours for the three distributions (its Fig 1 B-D: Uniform green, Hard-A red, Hard-B blue),
# for the thesis figures that show the distributions (Figs 1.1 and 2.1, Appendix F). Its green and red look alike to
# red-green colour-blind readers, so a figure never tells those two apart by colour alone (titles, labels, order).
MANUSCRIPT_COLOURS = {'Uniform': '#2f9a76', 'Hard-A': '#c23f63', 'Hard-B': '#007dc7'}
