# Evaluation compatibility of the reused checkpoints (S21 -> S22 harness)

`bayeslex.evaluate.run_task` re-simulated LXn (frozen champion, PLS checkpoints) and TD3c (S21 "TD3", best.pt)
on validation 100-199, medium noise, episodes 0, 37 and 211 of seeds 0 and 1, and compared them with the stored
S21 rows (`results/studies/external_benchmark/eval/{LXn,TD3}/validation_medium/`):

- patient ids identical, DSN identical in all 12 episodes;
- |delta TC| <= 2.2e-6 and |delta cumulative dose| <= 4.8e-4 mg/m2 (the S21 CSV float format; 6 significant digits).

Conclusion: the reused checkpoints evaluate identically in the S22 harness (spec §2, "reuse verification").
