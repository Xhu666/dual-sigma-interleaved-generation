**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../../README.md)

# Results dictionary

Start with [summary_abc.csv](summary_abc.csv). [Raw outputs](../outputs/) follow the same test order.

## Reading the tables

- Group B stores the original evaluator’s metrics and predictions. Numeric objects use five-decimal character encoding. The budget stays an integer. `output_ids` stores token IDs and the first eight entries of `sequence` preserve the full-precision prompt for scoring.
- `summary_abc.csv` gives counts and percentages per model. Every rate uses 5,000 cases. Correct answers require parsing, point distance below 0.1 and absolute value error below 0.1. Validity requires matching actions, types and termination plus independent replay, where exactly 0.1 is allowed. Joint success requires both. Continuous errors use parseable cases in original units.
- `length_match` compares object counts. `type_match` distinguishes symbols, points and scalars. `matched` also checks symbol identity. `first_three` checks that the initial three outputs are scalars with errors at most 0.1. All diagnostics include parse failures. Invalid B strings remain string placeholders.
- Lengths ending in `objects` exclude the prompt. Fields ending in `positions` count model positions, one per object in A/C or per token in B. Only `mean_full_reference_positions` includes the input. EOS counts.
- `archived_train_s_mps` comes from [historical timings](../../baselines/results.csv). `free_s_cpu` includes CPU generation, replay and writing. It excludes loading and teacher forcing. Load, batching, output length and completion checks affect timings.
- `paired_abc.csv` reports joint and answer rates as later minus earlier. For C−A, first_only counts A-only successes and second_only counts C-only successes. The 95% percentile intervals use 50,000 paired draws with seed 20261221 and multinomial sampling from the three empirical differences. Each model used one seed.
- `branches_abc.csv` groups by reference actions. Each case counts once per action and may enter multiple groups. `steps_abc.csv` counts REFLECT operations. The 2+3 row combines two and three updates. Both analyses are descriptive.
- `checks_abc.json` records checkpoint and test digests, case counts and a rounding check. Only reference outputs were encoded and decoded using B’s format. Original inputs were preserved, so the check cannot rule out an effect of input rounding.

## Scale diagnostics

`summary.csv` details A and C. `paired.csv` records per-case outcomes and `paired.json` aggregates them. `branches.csv` cross-tabulates outcomes by action. `checks.json` covers copying, scale doubling and gradients. `counterexample.json` compares analytic and implemented results. `repeat_check.json` compares two deterministic A/C runs, with timings from the first.
