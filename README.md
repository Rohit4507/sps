# Solvendo internship exercise

Problem A, **The Reconciler**, is implemented in [`problem_a/`](problem_a/).

```sh
cd problem_a
./run.sh data/register_a.csv data/register_b.csv matches.csv
python3 check_format.py matches.csv
```

The offline, single-core matcher completed the supplied 50,000 × 50,000 run in 85.6 seconds. Its grouped five-fold sample-key estimate is F1 0.9190; it allows multiple matches and does not force one-to-one assignments. See [`problem_a/SETUP.md`](problem_a/SETUP.md) for details and [`problem_a/claims.json`](problem_a/claims.json) for the validation methodology.
