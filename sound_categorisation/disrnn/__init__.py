"""disRNN and the GRU (thesis analysis 5).

``data`` turns the BE/SC fits' sessions into the arrays the networks train on; it is numpy only and runs in the
main environment. The network, training and scoring modules need the ``[disrnn]`` extra (the ``sound_cat_disrnn``
environment, SETUP.md) and import JAX themselves, so importing this package does not.
"""
