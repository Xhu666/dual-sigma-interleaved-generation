**English** · [简体中文](ai_usage.zh-CN.md)　|　[UniSigma](../README.md)

# AI assistance record

See the [team record](../experiments/simplex/ablations/ai_usage.md) for the derivations, evaluations and writing for the scale ablation.

## Model and benchmark development

This account covers the model and benchmark and both supplementary studies. The evidence comes from records retained during the research.

| Stage | Team decisions and AI assistance | Evidence |
| --- | --- | --- |
| Task definition | The team chose a numerical program with branches and variable slots. AI helped represent commands, scalars and 2D points as one sequence and specify replay rules. | Independent implementations of the solver and checker. The solver produced the example in Table 3 and the checker located all six injected errors. |
| Probability model | The team proposed separate scales for slot choice and coordinate generation. AI helped derive integrated candidate scores, conditional Gaussian likelihood and loss, and helped implement the model. | Project tests compared log probabilities and gradients against categorical and conditional Gaussian distributions, and cached outputs against full prefixes. |
| Sampling | The team requested stochastic sampling. AI proposed sampling from normalized candidate probabilities and then using the independent value scale for scalars and points. Main results use greedy decoding. | Checks covered frequencies, means, standard deviations, coordinate correlation and feedback. Five fixed seeds each covered 5,000 cases. |
| Acceptance and writing | AI helped reconstruct data, refine notation, plot figures, draft sections and implement analysis scripts. | The project checked 110,000 reference traces and individual outputs, recomputed validation and test statistics and identified the success in case 45 and failure in case 439. |
| Scaling and transfer | The team chose sizes and conditions. AI helped organize three early-stopped histories, five-size fits and the matched QM9 comparison. | The archive retains forecasts, predictions, configurations and paired statistics. |

Inference uses only the problem prefix and generated history. The generator calls neither the reference solver nor an external language model. Test cases come from the original review set. The initial publication reorganized files and commands without rerunning the experiments.
