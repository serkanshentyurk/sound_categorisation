"""disRNN and the GRU (thesis analysis 5).

``data`` is the adaptor from behav_utils: it turns the BE/SC fits' sessions into plain arrays and is the only module
here that reads behav_utils (numpy only; it runs in the main environment). Everything after it takes plain arrays,
so data from anywhere can be used: ``networks`` builds the four networks on them and ``training`` trains one.
``sweep`` joins the two for the thesis runs (which network on which sessions, where the results go) and ``choose``
picks each network's strength or size from round 1 (tables only). ``agent`` lets a trained network play sessions
itself, and ``score`` scores the round-2 networks on the test sessions beside BE and SC.

``networks``, ``training`` and ``agent`` need the ``[disrnn]`` extra (the ``sound_cat_disrnn`` environment, SETUP.md)
and import JAX themselves; ``sweep`` and ``score`` import it only where they train or score, so importing this
package, ``data``, ``sweep``, ``choose`` or ``score`` does not.
"""
