# Model comparison: run `holdout-1214`, test set

Generated 2026-12-14T17:20-08:00. Scored on the test set (events from 2026-12-13 on): 127 events (10 drinking, 13 sniffing, 0 other, 104 no_cat).

## Recommendation

**qwen3.5:2b / frame-short-v1 / thinking off**

Between the models, each at the configuration chosen for it below: qwen3.5:4b / frame-short-v1 / thinking off (F1 1.00, median 4.74 s) against qwen3.5:2b / frame-short-v1 / thinking off (F1 0.95, median 3.49 s): F1 difference +0.05 (95% interval +0.00 to +0.20), p = 1.000. At this sample size (127 events, 10 of them drinking) qwen3.5:4b and qwen3.5:2b cannot be told apart on accuracy, so the faster, qwen3.5:2b, wins. "Cannot be told apart" is not "equal": the interval shows how large a real difference could still be.

On this set (127 events, 10 of them drinking) the recommended configuration has drinking F1 0.95 (95% interval 0.80 to 1.00), precision 0.91, recall 1.00, accuracy 0.75, 0.0% failed replies, and a median of 3.49 s per event (95th percentile 3.98 s).

The rule: accuracy comes first, so the higher drinking F1 wins; if the two cannot be told apart at this sample size (exact paired test, p >= 0.05), the faster one wins. It is applied twice: within each model, to choose that model's prompt and thinking setting, and then between the models at those choices.

| Model | Configuration chosen for it | F1 (95% interval) | Median | Why |
|---|---|---|---|---|
| qwen3.5:2b | `frame-short-v1`, thinking off | 0.95 (0.80 to 1.00) | 3.49 s | highest F1, and the others are distinguishably worse |
| qwen3.5:4b | `frame-short-v1`, thinking off | 1.00 (collapsed, see precision and recall) | 4.74 s | highest F1, and the others are distinguishably worse |

More than one configuration per model was scored on the test set. Choosing among them here makes the test set a second development set; the numbers to quote are those of the configurations chosen beforehand on the development set.

## Read this before quoting a number

- Sample size: 127 events, 10 drinking. Precision, recall and F1 rest on the drinking events and drinking verdicts alone, so their intervals are wide.
- The models differ in quantisation as well as size: qwen3.5:2b is 1.9B at Q8_0 and qwen3.5:4b is 4.2B at Q4_K_M. This compares these downloads, not the smaller model against the larger one in general: at equal quantisation the result could differ.
- Label sources included: blind (0), review (127). 'review' labels were made while looking at the production model's verdict, so they lean towards that model: numbers that include them favour it.
- Events are treated as independent. Events from one visit to the bowl are not, so the intervals and tests are, if anything, too confident.
- A failed verdict (error, timeout or a reply that could not be parsed) counts as a wrong answer and as "not drinking"; it is never dropped.
- Latency is the judge's wall time per event with the model already loaded and warm, called from the dev Mac over the LAN. In production the Pi makes the call. Anything else using the GPU during the run (the production worker included) slows these numbers.

## Results

| Configuration | Events | Accuracy | Precision | Recall | F1 (95% interval) | Failed | Median | 95th pct |
|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b / frame-short-v1 / thinking off | 127 | 0.87 | 1.00 | 1.00 | 1.00 (collapsed, see precision and recall) | 0.0% | 4.74 s | 5.03 s |
| qwen3.5:2b / frame-short-v1 / thinking off | 127 | 0.75 | 0.91 | 1.00 | 0.95 (0.80 to 1.00) | 0.0% | 3.49 s | 3.98 s |
| qwen3.5:4b / frame-detailed-v1 / thinking off | 127 | 0.77 | 0.62 | 1.00 | 0.77 (0.53 to 0.93) | 0.0% | 5.22 s | 5.96 s |
| qwen3.5:2b / frame-detailed-v1 / thinking off | 127 | 0.69 | 0.14 | 0.30 | 0.19 (0.00 to 0.36) | 0.0% | 4.16 s | 4.18 s |

Precision, recall and F1 are for drinking against everything else. Accuracy is over all four classes. "undefined" means the denominator is zero (no drinking events, or no drinking verdicts), which is not the same as a score of 0.

## Are the differences real?

Each table compares the highest-F1 configuration of a group against the others in it, on the same events.

**Between the models**: against qwen3.5:4b / frame-short-v1 / thinking off (F1 1.00)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:2b / frame-short-v1 / thinking off | 0.95 | +0.05 | +0.00 to +0.20 | p = 1.000 | cannot be told apart | 18 / 2 | p < 0.001 |

**Within qwen3.5:2b**: against qwen3.5:2b / frame-short-v1 / thinking off (F1 0.95)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:2b / frame-detailed-v1 / thinking off | 0.19 | +0.76 | +0.57 to +0.94 | p < 0.001 | different | 15 / 8 | p = 0.210 |

**Within qwen3.5:4b**: against qwen3.5:4b / frame-short-v1 / thinking off (F1 1.00)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b / frame-detailed-v1 / thinking off | 0.77 | +0.23 | +0.07 to +0.47 | p = 0.031 | different | 13 / 0 | p < 0.001 |

"Different" means the exact paired test gives p < 0.05. "Cannot be told apart" means the data are compatible with no difference; it does not show the two are equal, and the interval gives the range of differences the data still allow. Two things make a lead look larger than it is: each row is its own test with no correction for running 3 of them, and the best of a group is picked after seeing the scores. The clean comparison is one test, on the test set, between configurations chosen beforehand.

## What was compared

| Prompt id | What it does |
|---|---|
| `frame-detailed-v1` | one call per frame, scene description and visual cues for each class |
| `frame-short-v1` | one call per frame, one-line class definitions, answers combined by rule |

Judge settings when the run was made: `IMAGE_MAX_SIDE` = 640, `MAX_FRAMES` = 8, `NUM_CTX` = 16384, `NUM_PREDICT_ANSWER` = 768, `NUM_PREDICT_THINKING` = 2048 (per_frame) / 4096 (sequence).

Ollama 0.40.21 at http://192.168.6.242:11434.

## Speed and GPU memory

| Model | Parameters | Quantisation | File on disk | GPU memory when loaded | Context length | All on GPU | Time to load |
|---|---|---|---|---|---|---|---|
| qwen3.5:2b | 1.9B | Q8_0 | 2.68 GB | 2.60 GB | 16384 | yes | 7.41 s (1 measured) |
| qwen3.5:4b | 4.2B | Q4_K_M | 3.32 GB | 3.65 GB | 16384 | yes | 2.19 s (1 measured) |

GPU memory is `size_vram` from Ollama's `/api/ps`, read right after the judge's own warm-up call, so it reflects the context length the judge asks for. It includes the context buffers, which is why it is larger than the file. "Time to load" was measured only on occasions when the model happened not to be in memory at the start of a configuration; the harness never unloads a model to measure it. It matters in production: Ollama drops an idle model after its keep-alive time (5 minutes unless set otherwise), and an event that arrives after that pays the load time on top of the latencies above.

| Model | Thinking | Configurations | Fastest median | Slowest median |
|---|---|---|---|---|
| qwen3.5:2b | off | 2 | 3.49 s | 4.16 s |
| qwen3.5:4b | off | 2 | 4.74 s | 5.22 s |

## Drinking time

Span error covers only events where the label and the verdict both give a drinking span: verdict span length minus label span length, so positive means the model overestimates. Daily error covers every scored event of a day and counts drinking time the way the product does (the span when there is one, the whole event for a drinking answer without one, nothing otherwise), so it also includes missed and invented drinks. It is over labelled events only, not everything the camera recorded that day.

| Configuration | Events with both spans | Mean abs span error | Mean span error | Days | Mean abs daily error | Total error |
|---|---|---|---|---|---|---|
| qwen3.5:4b / frame-short-v1 / thinking off | 10 | 0.0 s | +0.0 s | 2 | 0.0 s | +0.0 s |
| qwen3.5:2b / frame-short-v1 / thinking off | 10 | 1.1 s | +1.1 s | 2 | 5.9 s | +11.7 s |
| qwen3.5:4b / frame-detailed-v1 / thinking off | 10 | 0.0 s | +0.0 s | 2 | 15.1 s | +30.2 s |
| qwen3.5:2b / frame-detailed-v1 / thinking off | 3 | 35.4 s | -35.4 s | 2 | 165.2 s | -330.3 s |

Per day, for qwen3.5:2b / frame-short-v1 / thinking off (every configuration is in `daily.csv`):

| Day | Events | Labelled drinking | Model drinking | Error | Events with both spans | Span error |
|---|---|---|---|---|---|---|
| 2026-12-13 | 112 | 325.4 s | 326.4 s | +1.0 s | 7 | +0.0 s |
| 2026-12-14 | 15 | 144.7 s | 155.4 s | +10.7 s | 3 | +10.7 s |

## Each configuration

### qwen3.5:4b / frame-short-v1 / thinking off

- Events: 127 (10 drinking, 13 sniffing, 0 other, 104 no_cat)
- Accuracy: 0.87 (111/127; 95% interval 0.81 to 0.92)
- Drinking precision: 1.00 (10/10; 95% interval 0.72 to 1.00)
- Drinking recall: 1.00 (10/10; 95% interval 0.72 to 1.00)
- Drinking F1: 1.00 (95% interval collapsed, see precision and recall)
- Failed replies: 0/127 (0.0%)
- Latency: median 4.74 s, 95th percentile 5.03 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 10 | 0 | 0 | 0 | 0 | 10 |
| sniffing | 0 | 4 | 0 | 9 | 0 | 13 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 0 | 1 | 6 | 97 | 0 | 104 |

### qwen3.5:2b / frame-short-v1 / thinking off

- Events: 127 (10 drinking, 13 sniffing, 0 other, 104 no_cat)
- Accuracy: 0.75 (95/127; 95% interval 0.67 to 0.82)
- Drinking precision: 0.91 (10/11; 95% interval 0.62 to 0.98)
- Drinking recall: 1.00 (10/10; 95% interval 0.72 to 1.00)
- Drinking F1: 0.95 (95% interval 0.80 to 1.00)
- Failed replies: 0/127 (0.0%)
- Latency: median 3.49 s, 95th percentile 3.98 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 10 | 0 | 0 | 0 | 0 | 10 |
| sniffing | 0 | 2 | 2 | 9 | 0 | 13 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 1 | 1 | 19 | 83 | 0 | 104 |

### qwen3.5:4b / frame-detailed-v1 / thinking off

- Events: 127 (10 drinking, 13 sniffing, 0 other, 104 no_cat)
- Accuracy: 0.77 (98/127; 95% interval 0.69 to 0.84)
- Drinking precision: 0.62 (10/16; 95% interval 0.39 to 0.82)
- Drinking recall: 1.00 (10/10; 95% interval 0.72 to 1.00)
- Drinking F1: 0.77 (95% interval 0.53 to 0.93)
- Failed replies: 0/127 (0.0%)
- Latency: median 5.22 s, 95th percentile 5.96 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 10 | 0 | 0 | 0 | 0 | 10 |
| sniffing | 0 | 0 | 0 | 13 | 0 | 13 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 6 | 0 | 10 | 88 | 0 | 104 |

### qwen3.5:2b / frame-detailed-v1 / thinking off

- Events: 127 (10 drinking, 13 sniffing, 0 other, 104 no_cat)
- Accuracy: 0.69 (88/127; 95% interval 0.61 to 0.77)
- Drinking precision: 0.14 (3/22; 95% interval 0.05 to 0.33)
- Drinking recall: 0.30 (3/10; 95% interval 0.11 to 0.60)
- Drinking F1: 0.19 (95% interval 0.00 to 0.36)
- Failed replies: 0/127 (0.0%)
- Latency: median 4.16 s, 95th percentile 4.18 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 3 | 7 | 0 | 0 | 0 | 10 |
| sniffing | 2 | 2 | 0 | 9 | 0 | 13 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| no_cat | 17 | 1 | 3 | 83 | 0 | 104 |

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
