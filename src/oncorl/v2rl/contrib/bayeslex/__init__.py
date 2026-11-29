"""Bayesian-informed lexicographic TD3 (research only; simulated patients).

Spec: ``docs/research/bayes_lex_specification.md``; architecture: ``docs/research/bayes_lex_architecture.md``;
report: ``docs/research/bayes_lex_report.md``. The external benchmark's verified particle filter supplies belief
features (:mod:`.belief`) that are appended to the unchanged base observation of the standard (Lagrangian) TD3 and
the noise-aware lexicographic TD3 learners (:mod:`.learners`), trained by :mod:`.train` under the frozen champion's
protocol. Frozen learners and the simulator are imported, never modified.
"""
