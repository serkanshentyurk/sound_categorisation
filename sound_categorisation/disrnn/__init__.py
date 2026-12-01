"""disRNN and the GRU (thesis analysis 5).

``data`` is the adaptor from behav_utils: it turns the BE/SC fits' sessions into plain arrays and is the only module
here that reads behav_utils (numpy only; it runs in the main environment). Everything after it takes plain arrays,
so data from anywhere can be used: ``networks`` builds the four networks on them and ``training`` trains one.
``sweep`` joins the two for the thesis runs (which network on which sessions, where the results go) and ``choose``
picks each network's strength or size from round 1 (tables only).

``networks`` and ``training`` need the ``[disrnn]`` extra (the ``sound_cat_disrnn`` environment, SETUP.md) and import
JAX themselves; ``sweep`` imports it only where it trains, so importing this package, ``data``, ``sweep`` or ``choose``
does not.
"""
