"""disRNN and the GRU (thesis analysis 5).

``data`` is the adaptor from behav_utils: it turns the BE/SC fits' sessions into plain arrays and is the only module
here that reads behav_utils (numpy only; it runs in the main environment). Everything after it takes plain arrays,
so data from anywhere can be used: ``networks`` builds the four networks on them. The network, training and scoring
modules need the ``[disrnn]`` extra (the ``sound_cat_disrnn`` environment, SETUP.md) and import JAX themselves, so
importing this package does not.
"""
