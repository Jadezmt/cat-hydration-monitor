# Model comparison: run `cmp-1212`, test set

Generated 2026-12-13T03:06-08:00. Scored on the test set (events from 2026-12-11 on): 170 events (12 drinking, 9 sniffing, 0 other, 149 no_cat).

## Recommendation

**qwen3.5:2b / frame-short-v1 / thinking off**

Between the models, each at the configuration chosen for it below: qwen3.5:2b / frame-short-v1 / thinking off (F1 0.92, median 3.36 s) against qwen3.5:4b / seq-detailed-v1 / thinking off (F1 0.81, median 4.01 s): F1 difference +0.10 (95% interval -0.04 to +0.27), p = 0.375. At this sample size (170 events, 12 of them drinking) qwen3.5:2b and qwen3.5:4b cannot be told apart on accuracy, so the faster, qwen3.5:2b, wins. "Cannot be told apart" is not "equal": the interval shows how large a real difference could still be.

On this set (170 events, 12 of them drinking) the recommended configuration has drinking F1 0.92 (95% interval 0.75 to 1.00), precision 0.92, recall 0.92, accuracy 0.84, 0.0% failed replies, and a median of 3.36 s per event (95th percentile 3.60 s).

The rule: accuracy comes first, so the higher drinking F1 wins; if the two cannot be told apart at this sample size (exact paired test, p >= 0.05), the faster one wins. It is applied twice: within each model, to choose that model's prompt and thinking setting, and then between the models at those choices.

| Model | Configuration chosen for it | F1 (95% interval) | Median | Why |
|---|---|---|---|---|
| qwen3.5:2b | `frame-short-v1`, thinking off | 0.92 (0.75 to 1.00) | 3.36 s | highest F1, and the others are distinguishably worse |
| qwen3.5:4b | `seq-detailed-v1`, thinking off | 0.81 (0.62 to 0.96) | 4.01 s | fastest of the 3 that cannot be told apart; the highest F1 is 0.91 (frame-short-v1, thinking off) |

More than one configuration per model was scored on the test set. Choosing among them here makes the test set a second development set; the numbers to quote are those of the configurations chosen beforehand on the development set.

## Read this before quoting a number

- Sample size: 170 events, 12 drinking. Precision, recall and F1 rest on the drinking events and drinking verdicts alone, so their intervals are wide.
- The models differ in quantisation as well as size: qwen3.5:2b is 1.9B at Q8_0 and qwen3.5:4b is 4.2B at Q4_K_M. This compares these downloads, not the smaller model against the larger one in general: at equal quantisation the result could differ.
- Label sources included: blind (0), review (170). 'review' labels were made while looking at the production model's verdict, so they lean towards that model: numbers that include them favour it.
- Events are treated as independent. Events from one visit to the bowl are not, so the intervals and tests are, if anything, too confident.
- A failed verdict (error, timeout or a reply that could not be parsed) counts as a wrong answer and as "not drinking"; it is never dropped.
- Latency is the judge's wall time per event with the model already loaded and warm, called from the dev Mac over the LAN. In production the Pi makes the call. Anything else using the GPU during the run (the production worker included) slows these numbers.
- The model was found unloaded 2 times mid-run (expired, or evicted by another model) and was warmed again before timing went on.

## Results

| Configuration | Events | Accuracy | Precision | Recall | F1 (95% interval) | Failed | Median | 95th pct |
|---|---|---|---|---|---|---|---|---|
| qwen3.5:2b / frame-short-v1 / thinking off | 170 | 0.84 | 0.92 | 0.92 | 0.92 (0.75 to 1.00) | 0.0% | 3.36 s | 3.60 s |
| qwen3.5:4b / frame-short-v1 / thinking off | 170 | 0.92 | 1.00 | 0.83 | 0.91 (0.74 to 1.00) | 0.0% | 4.62 s | 4.91 s |
| qwen3.5:4b / frame-detailed-v1 / thinking off | 170 | 0.88 | 0.79 | 0.92 | 0.85 (0.64 to 0.97) | 0.0% | 5.19 s | 5.74 s |
| qwen3.5:4b / seq-detailed-v1 / thinking off | 170 | 0.74 | 0.73 | 0.92 | 0.81 (0.62 to 0.96) | 0.0% | 4.01 s | 4.59 s |
| qwen3.5:2b / seq-detailed-v1 / thinking off | 170 | 0.89 | 0.47 | 0.58 | 0.52 (0.22 to 0.72) | 0.6% | 2.91 s | 2.96 s |
| qwen3.5:4b / seq-short-v1 / thinking off | 170 | 0.55 | 0.28 | 0.92 | 0.43 (0.24 to 0.59) | 0.0% | 4.28 s | 5.16 s |
| qwen3.5:2b / seq-short-v1 / thinking off | 170 | 0.76 | 0.26 | 0.67 | 0.37 (0.16 to 0.55) | 0.0% | 3.20 s | 3.59 s |
| qwen3.5:2b / frame-detailed-v1 / thinking off | 170 | 0.71 | 0.07 | 0.17 | 0.10 (0.00 to 0.22) | 0.0% | 3.70 s | 3.76 s |

Precision, recall and F1 are for drinking against everything else. Accuracy is over all four classes. "undefined" means the denominator is zero (no drinking events, or no drinking verdicts), which is not the same as a score of 0.

## Are the differences real?

Each table compares the highest-F1 configuration of a group against the others in it, on the same events.

**Between the models**: against qwen3.5:2b / frame-short-v1 / thinking off (F1 0.92)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b / seq-detailed-v1 / thinking off | 0.81 | +0.10 | -0.04 to +0.27 | p = 0.375 | cannot be told apart | 24 / 8 | p = 0.007 |

**Within qwen3.5:2b**: against qwen3.5:2b / frame-short-v1 / thinking off (F1 0.92)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:2b / seq-detailed-v1 / thinking off | 0.52 | +0.40 | +0.19 to +0.67 | p = 0.002 | different | 11 / 21 | p = 0.110 |
| qwen3.5:2b / seq-short-v1 / thinking off | 0.37 | +0.54 | +0.37 to +0.75 | p < 0.001 | different | 30 / 17 | p = 0.079 |
| qwen3.5:2b / frame-detailed-v1 / thinking off | 0.10 | +0.82 | +0.65 to +0.96 | p < 0.001 | different | 26 / 5 | p < 0.001 |

**Within qwen3.5:4b**: against qwen3.5:4b / frame-short-v1 / thinking off (F1 0.91)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b / frame-detailed-v1 / thinking off | 0.85 | +0.06 | -0.10 to +0.25 | p = 0.625 | cannot be told apart | 11 / 3 | p = 0.057 |
| qwen3.5:4b / seq-detailed-v1 / thinking off | 0.81 | +0.09 | -0.08 to +0.29 | p = 0.375 | cannot be told apart | 32 / 1 | p < 0.001 |
| qwen3.5:4b / seq-short-v1 / thinking off | 0.43 | +0.48 | +0.29 to +0.68 | p < 0.001 | different | 68 / 4 | p < 0.001 |

"Different" means the exact paired test gives p < 0.05. "Cannot be told apart" means the data are compatible with no difference; it does not show the two are equal, and the interval gives the range of differences the data still allow. Two things make a lead look larger than it is: each row is its own test with no correction for running 7 of them, and the best of a group is picked after seeing the scores. The clean comparison is one test, on the test set, between configurations chosen beforehand.

## What was compared

| Prompt id | What it does |
|---|---|
| `frame-detailed-v1` | one call per frame, scene description and visual cues for each class |
| `frame-short-v1` | one call per frame, one-line class definitions, answers combined by rule |
| `seq-detailed-v1` | all frames in one call, scene description and visual cues for each class |
| `seq-short-v1` | all frames in one call, one-line class definitions, the model labels the clip |

Judge settings when the run was made: `IMAGE_MAX_SIDE` = 640, `MAX_FRAMES` = 8, `NUM_CTX` = 16384, `NUM_PREDICT_ANSWER` = 768, `NUM_PREDICT_THINKING` = 2048 (per_frame) / 4096 (sequence).

Ollama 0.40.21 at http://192.168.6.242:11434.

## Speed and GPU memory

| Model | Parameters | Quantisation | File on disk | GPU memory when loaded | Context length | All on GPU | Time to load |
|---|---|---|---|---|---|---|---|
| qwen3.5:2b | 1.9B | Q8_0 | 2.68 GB | 2.60 GB | 16384 | yes | 7.59 s (2 measured) |
| qwen3.5:4b | 4.2B | Q4_K_M | 3.32 GB | 3.65 GB | 16384 | yes | 8.87 s (1 measured) |

GPU memory is `size_vram` from Ollama's `/api/ps`, read right after the judge's own warm-up call, so it reflects the context length the judge asks for. It includes the context buffers, which is why it is larger than the file. "Time to load" was measured only on occasions when the model happened not to be in memory at the start of a configuration; the harness never unloads a model to measure it. It matters in production: Ollama drops an idle model after its keep-alive time (5 minutes unless set otherwise), and an event that arrives after that pays the load time on top of the latencies above.

| Model | Thinking | Configurations | Fastest median | Slowest median |
|---|---|---|---|---|
| qwen3.5:2b | off | 4 | 2.91 s | 3.70 s |
| qwen3.5:4b | off | 4 | 4.01 s | 5.19 s |

## Drinking time

Span error covers only events where the label and the verdict both give a drinking span: verdict span length minus label span length, so positive means the model overestimates. Daily error covers every scored event of a day and counts drinking time the way the product does (the span when there is one, the whole event for a drinking answer without one, nothing otherwise), so it also includes missed and invented drinks. It is over labelled events only, not everything the camera recorded that day.

| Configuration | Events with both spans | Mean abs span error | Mean span error | Days | Mean abs daily error | Total error |
|---|---|---|---|---|---|---|
| qwen3.5:2b / frame-short-v1 / thinking off | 11 | 7.9 s | +5.3 s | 2 | 112.4 s | -49.0 s |
| qwen3.5:4b / frame-short-v1 / thinking off | 10 | 2.7 s | +2.7 s | 2 | 68.0 s | -135.9 s |
| qwen3.5:4b / frame-detailed-v1 / thinking off | 11 | 0.0 s | +0.0 s | 2 | 51.7 s | -100.9 s |
| qwen3.5:4b / seq-detailed-v1 / thinking off | 11 | 8.0 s | +8.0 s | 2 | 98.3 s | -16.6 s |
| qwen3.5:2b / seq-detailed-v1 / thinking off | 7 | 15.7 s | -5.6 s | 2 | 64.3 s | -128.5 s |
| qwen3.5:4b / seq-short-v1 / thinking off | 11 | 10.7 s | +10.7 s | 2 | 311.1 s | +622.1 s |
| qwen3.5:2b / seq-short-v1 / thinking off | 8 | 32.2 s | +32.2 s | 2 | 338.3 s | +676.7 s |
| qwen3.5:2b / frame-detailed-v1 / thinking off | 2 | 45.3 s | -45.3 s | 2 | 184.3 s | -368.6 s |

Per day, for qwen3.5:2b / frame-short-v1 / thinking off (every configuration is in `daily.csv`):

| Day | Events | Labelled drinking | Model drinking | Error | Events with both spans | Span error |
|---|---|---|---|---|---|---|
| 2026-12-11 | 108 | 225.1 s | 313.0 s | +87.9 s | 6 | +72.6 s |
| 2026-12-12 | 62 | 359.0 s | 222.1 s | -136.9 s | 5 | -14.5 s |

## Each configuration

### qwen3.5:2b / frame-short-v1 / thinking off

- Events: 170 (12 drinking, 9 sniffing, 0 other, 149 no_cat)
- Accuracy: 0.84 (142/170; 95% interval 0.77 to 0.88)
- Drinking precision: 0.92 (11/12; 95% interval 0.65 to 0.99)
- Drinking recall: 0.92 (11/12; 95% interval 0.65 to 0.99)
- Drinking F1: 0.92 (95% interval 0.75 to 1.00)
- Failed replies: 0/170 (0.0%)
- Latency: median 3.36 s, 95th percentile 3.60 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 11 | 0 | 0 | 1 | 0 | 12 |
| sniffing | 0 | 7 | 1 | 1 | 0 | 9 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 1 | 2 | 22 | 124 | 0 | 149 |

### qwen3.5:4b / frame-short-v1 / thinking off

- Events: 170 (12 drinking, 9 sniffing, 0 other, 149 no_cat)
- Accuracy: 0.92 (157/170; 95% interval 0.87 to 0.95)
- Drinking precision: 1.00 (10/10; 95% interval 0.72 to 1.00)
- Drinking recall: 0.83 (10/12; 95% interval 0.55 to 0.95)
- Drinking F1: 0.91 (95% interval 0.74 to 1.00)
- Failed replies: 0/170 (0.0%)
- Latency: median 4.62 s, 95th percentile 4.91 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 10 | 1 | 0 | 1 | 0 | 12 |
| sniffing | 0 | 7 | 0 | 2 | 0 | 9 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 0 | 4 | 5 | 140 | 0 | 149 |

### qwen3.5:4b / frame-detailed-v1 / thinking off

- Events: 170 (12 drinking, 9 sniffing, 0 other, 149 no_cat)
- Accuracy: 0.88 (149/170; 95% interval 0.82 to 0.92)
- Drinking precision: 0.79 (11/14; 95% interval 0.52 to 0.92)
- Drinking recall: 0.92 (11/12; 95% interval 0.65 to 0.99)
- Drinking F1: 0.85 (95% interval 0.64 to 0.97)
- Failed replies: 0/170 (0.0%)
- Latency: median 5.19 s, 95th percentile 5.74 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 11 | 0 | 0 | 1 | 0 | 12 |
| sniffing | 0 | 4 | 2 | 3 | 0 | 9 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 3 | 0 | 12 | 134 | 0 | 149 |

### qwen3.5:4b / seq-detailed-v1 / thinking off

- Events: 170 (12 drinking, 9 sniffing, 0 other, 149 no_cat)
- Accuracy: 0.74 (126/170; 95% interval 0.67 to 0.80)
- Drinking precision: 0.73 (11/15; 95% interval 0.48 to 0.89)
- Drinking recall: 0.92 (11/12; 95% interval 0.65 to 0.99)
- Drinking F1: 0.81 (95% interval 0.62 to 0.96)
- Failed replies: 0/170 (0.0%)
- Latency: median 4.01 s, 95th percentile 4.59 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 11 | 0 | 0 | 1 | 0 | 12 |
| sniffing | 1 | 2 | 5 | 1 | 0 | 9 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 3 | 0 | 33 | 113 | 0 | 149 |

### qwen3.5:2b / seq-detailed-v1 / thinking off

- Events: 170 (12 drinking, 9 sniffing, 0 other, 149 no_cat)
- Accuracy: 0.89 (152/170; 95% interval 0.84 to 0.93)
- Drinking precision: 0.47 (7/15; 95% interval 0.25 to 0.70)
- Drinking recall: 0.58 (7/12; 95% interval 0.32 to 0.81)
- Drinking F1: 0.52 (95% interval 0.22 to 0.72)
- Failed replies: 1/170 (0.6%): 1 timeout
- Latency: median 2.91 s, 95th percentile 2.96 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 7 | 4 | 0 | 1 | 0 | 12 |
| sniffing | 5 | 0 | 0 | 4 | 0 | 9 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 3 | 0 | 0 | 145 | 1 | 149 |

### qwen3.5:4b / seq-short-v1 / thinking off

- Events: 170 (12 drinking, 9 sniffing, 0 other, 149 no_cat)
- Accuracy: 0.55 (93/170; 95% interval 0.47 to 0.62)
- Drinking precision: 0.28 (11/39; 95% interval 0.17 to 0.44)
- Drinking recall: 0.92 (11/12; 95% interval 0.65 to 0.99)
- Drinking F1: 0.43 (95% interval 0.24 to 0.59)
- Failed replies: 0/170 (0.0%)
- Latency: median 4.28 s, 95th percentile 5.16 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 11 | 0 | 0 | 1 | 0 | 12 |
| sniffing | 0 | 8 | 1 | 0 | 0 | 9 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 28 | 27 | 20 | 74 | 0 | 149 |

### qwen3.5:2b / seq-short-v1 / thinking off

- Events: 170 (12 drinking, 9 sniffing, 0 other, 149 no_cat)
- Accuracy: 0.76 (129/170; 95% interval 0.69 to 0.82)
- Drinking precision: 0.26 (8/31; 95% interval 0.14 to 0.43)
- Drinking recall: 0.67 (8/12; 95% interval 0.39 to 0.86)
- Drinking F1: 0.37 (95% interval 0.16 to 0.55)
- Failed replies: 0/170 (0.0%)
- Latency: median 3.20 s, 95th percentile 3.59 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 8 | 3 | 0 | 1 | 0 | 12 |
| sniffing | 1 | 2 | 1 | 5 | 0 | 9 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 22 | 1 | 7 | 119 | 0 | 149 |

### qwen3.5:2b / frame-detailed-v1 / thinking off

- Events: 170 (12 drinking, 9 sniffing, 0 other, 149 no_cat)
- Accuracy: 0.71 (121/170; 95% interval 0.64 to 0.77)
- Drinking precision: 0.07 (2/30; 95% interval 0.02 to 0.21)
- Drinking recall: 0.17 (2/12; 95% interval 0.05 to 0.45)
- Drinking F1: 0.10 (95% interval 0.00 to 0.22)
- Failed replies: 0/170 (0.0%)
- Latency: median 3.70 s, 95th percentile 3.76 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 2 | 9 | 0 | 1 | 0 | 12 |
| sniffing | 1 | 6 | 1 | 1 | 0 | 9 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 27 | 0 | 9 | 113 | 0 | 149 |

## Methods

- **Intervals for accuracy, precision and recall** are Wilson score intervals. Each of the three is a proportion; the Wilson interval stays inside 0 to 1 and stays honest when the observed proportion is 0 or 1, where the usual normal approximation fails at small n.
- **Interval for F1** is a percentile bootstrap: events are resampled with replacement 2000 times (seed 5100) and F1 recomputed. With this few drinking events it tends to be somewhat too narrow. When the observed F1 is exactly 0 or 1 every resample gives the same value and the interval is shown as "collapsed": it does not mean the score is certain, and the precision and recall intervals are the ones to read.
- **Is a difference in F1 real** is answered by an exact paired randomization test on the events both configurations judged. If two configurations were interchangeable, swapping their answers on any subset of events would be as likely as what was observed; the p-value is the share of all such swaps with an F1 difference at least as large as the observed one. It is exact at any sample size and assumes no distribution. The interval for the difference is a paired bootstrap (both configurations scored on the same resampled events).
- **Is a difference in accuracy real** is answered by the exact McNemar test, which looks only at events one configuration got right and the other got wrong.
- **Latency** median and 95th percentile are over every stored verdict, failed ones included (a timeout costs its full time). The 95th percentile is nearest-rank, an observed value; with fewer than 20 events it is the slowest one.
- **Timeout**: 120 s for each call to the model (a prompt that sends one frame per call makes several calls per event); an event with a call that runs out of time counts as failed.

## Files

- `configs.csv`: one row per configuration with every number above.
- `confusion.csv`: the confusion matrices in long form.
- `events.csv`: one row per event and configuration (truth, verdict, error text, latency, spans).
- `daily.csv`: drinking seconds per day and configuration.
- `comparisons.csv`: the paired tests.

An empty cell in a CSV means the value is undefined or was not measured.
