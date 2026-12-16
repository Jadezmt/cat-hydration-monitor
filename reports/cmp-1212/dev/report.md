# Model comparison: run `cmp-1212`, development set

Generated 2026-12-13T09:17-08:00. Scored on the development set (events before 2026-12-11): 126 events (8 drinking, 7 sniffing, 1 other, 110 no_cat).

## Recommendation

**qwen3.5:2b / frame-short-v1 / thinking off**

Between the models, each at the configuration chosen for it below: qwen3.5:2b / frame-short-v1 / thinking off (F1 0.89, median 3.45 s) against qwen3.5:4b / seq-detailed-v1 / thinking off (F1 0.88, median 4.01 s): F1 difference +0.01 (95% interval -0.24 to +0.26), p = 1.000. At this sample size (126 events, 8 of them drinking) qwen3.5:2b and qwen3.5:4b cannot be told apart on accuracy, so the faster, qwen3.5:2b, wins. "Cannot be told apart" is not "equal": the interval shows how large a real difference could still be.

On this set (126 events, 8 of them drinking) the recommended configuration has drinking F1 0.89 (95% interval 0.67 to 1.00), precision 0.80, recall 1.00, accuracy 0.80, 0.0% failed replies, and a median of 3.45 s per event (95th percentile 4.05 s).

The rule: accuracy comes first, so the higher drinking F1 wins; if the two cannot be told apart at this sample size (exact paired test, p >= 0.05), the faster one wins. It is applied twice: within each model, to choose that model's prompt and thinking setting, and then between the models at those choices.

| Model | Configuration chosen for it | F1 (95% interval) | Median | Why |
|---|---|---|---|---|
| qwen3.5:2b | `frame-short-v1`, thinking off | 0.89 (0.67 to 1.00) | 3.45 s | fastest of the 2 that cannot be told apart; the highest F1 is 0.94 (frame-short-v1, thinking on) |
| qwen3.5:4b | `seq-detailed-v1`, thinking off | 0.88 (0.62 to 1.00) | 4.01 s | fastest of the 3 that cannot be told apart; the highest F1 is 1.00 (frame-short-v1, thinking off) |

These are development-set numbers. The configurations were chosen on these same events, so their numbers here are optimistic. The numbers to quote come from running the chosen configurations, and only those, on the test set:

```
python -m polo.eval run --run cmp-1212 --split test --models qwen3.5:2b --prompts frame-short-v1 --thinking off
python -m polo.eval run --run cmp-1212 --split test --models qwen3.5:4b --prompts seq-detailed-v1 --thinking off
python -m polo.eval report --run cmp-1212 --split test
```

## Read this before quoting a number

- Sample size: 126 events, 8 drinking. Precision, recall and F1 rest on the drinking events and drinking verdicts alone, so their intervals are wide.
- The models differ in quantisation as well as size: qwen3.5:2b is 1.9B at Q8_0 and qwen3.5:4b is 4.2B at Q4_K_M. This compares these downloads, not the smaller model against the larger one in general: at equal quantisation the result could differ.
- Label sources included: blind (0), review (126). 'review' labels were made while looking at the production model's verdict, so they lean towards that model: numbers that include them favour it.
- Events are treated as independent. Events from one visit to the bowl are not, so the intervals and tests are, if anything, too confident.
- A failed verdict (error, timeout or a reply that could not be parsed) counts as a wrong answer and as "not drinking"; it is never dropped.
- Latency is the judge's wall time per event with the model already loaded and warm, called from the dev Mac over the LAN. In production the Pi makes the call. Anything else using the GPU during the run (the production worker included) slows these numbers.
- The model was found unloaded 6 times mid-run (expired, or evicted by another model) and was warmed again before timing went on.

## Results

| Configuration | Events | Accuracy | Precision | Recall | F1 (95% interval) | Failed | Median | 95th pct |
|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b / frame-short-v1 / thinking off | 126 | 0.88 | 1.00 | 1.00 | 1.00 (collapsed, see precision and recall) | 2.4% | 4.66 s | 5.74 s |
| qwen3.5:2b / frame-short-v1 / thinking on | 126 | 0.52 | 0.89 | 1.00 | 0.94 (0.78 to 1.00) | 19.0% | 74.15 s | 100.39 s |
| qwen3.5:4b / frame-short-v1 / thinking on | 126 | 0.74 | 1.00 | 0.88 | 0.93 (0.75 to 1.00) | 2.4% | 58.77 s | 118.01 s |
| qwen3.5:2b / frame-short-v1 / thinking off | 126 | 0.80 | 0.80 | 1.00 | 0.89 (0.67 to 1.00) | 0.0% | 3.45 s | 4.05 s |
| qwen3.5:4b / seq-detailed-v1 / thinking off | 126 | 0.70 | 0.88 | 0.88 | 0.88 (0.62 to 1.00) | 0.0% | 4.01 s | 4.66 s |
| qwen3.5:4b / frame-detailed-v1 / thinking off | 126 | 0.81 | 0.57 | 1.00 | 0.73 (0.47 to 0.90) | 0.0% | 5.16 s | 6.01 s |
| qwen3.5:2b / seq-detailed-v1 / thinking off | 126 | 0.90 | 0.47 | 0.88 | 0.61 (0.32 to 0.82) | 0.0% | 2.94 s | 3.14 s |
| qwen3.5:2b / seq-short-v1 / thinking off | 126 | 0.78 | 0.43 | 0.75 | 0.55 (0.27 to 0.78) | 0.0% | 3.21 s | 3.88 s |
| qwen3.5:4b / seq-short-v1 / thinking off | 126 | 0.47 | 0.36 | 1.00 | 0.53 (0.30 to 0.72) | 0.0% | 4.26 s | 5.16 s |
| qwen3.5:2b / frame-detailed-v1 / thinking off | 126 | 0.70 | 0.00 | 0.00 | 0.00 (collapsed, see precision and recall) | 0.0% | 4.17 s | 4.18 s |

Precision, recall and F1 are for drinking against everything else. Accuracy is over all four classes. "undefined" means the denominator is zero (no drinking events, or no drinking verdicts), which is not the same as a score of 0.

## Are the differences real?

Each table compares the highest-F1 configuration of a group against the others in it, on the same events.

**Between the models**: against qwen3.5:2b / frame-short-v1 / thinking off (F1 0.89)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b / seq-detailed-v1 / thinking off | 0.88 | +0.01 | -0.24 to +0.26 | p = 1.000 | cannot be told apart | 21 / 8 | p = 0.024 |

**Within qwen3.5:2b**: against qwen3.5:2b / frame-short-v1 / thinking on (F1 0.94)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:2b / frame-short-v1 / thinking off | 0.89 | +0.05 | -0.12 to +0.27 | p = 1.000 | cannot be told apart | 4 / 39 | p < 0.001 |
| qwen3.5:2b / seq-detailed-v1 / thinking off | 0.61 | +0.33 | +0.15 to +0.60 | p = 0.008 | different | 4 / 51 | p < 0.001 |
| qwen3.5:2b / seq-short-v1 / thinking off | 0.55 | +0.40 | +0.20 to +0.67 | p = 0.004 | different | 8 / 40 | p < 0.001 |
| qwen3.5:2b / frame-detailed-v1 / thinking off | 0.00 | +0.94 | +0.78 to +1.00 | p < 0.001 | different | 12 / 34 | p = 0.002 |

**Within qwen3.5:4b**: against qwen3.5:4b / frame-short-v1 / thinking off (F1 1.00)

| Configuration | F1 | Best minus this | 95% interval | F1 test | At this sample size | Only best right / only this right | Accuracy test |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b / frame-short-v1 / thinking on | 0.93 | +0.07 | +0.00 to +0.25 | p = 1.000 | cannot be told apart | 25 / 7 | p = 0.002 |
| qwen3.5:4b / seq-detailed-v1 / thinking off | 0.88 | +0.12 | +0.00 to +0.38 | p = 0.500 | cannot be told apart | 29 / 6 | p < 0.001 |
| qwen3.5:4b / frame-detailed-v1 / thinking off | 0.73 | +0.27 | +0.10 to +0.53 | p = 0.031 | different | 14 / 5 | p = 0.064 |
| qwen3.5:4b / seq-short-v1 / thinking off | 0.53 | +0.47 | +0.28 to +0.70 | p < 0.001 | different | 55 / 3 | p < 0.001 |

"Different" means the exact paired test gives p < 0.05. "Cannot be told apart" means the data are compatible with no difference; it does not show the two are equal, and the interval gives the range of differences the data still allow. Two things make a lead look larger than it is: each row is its own test with no correction for running 9 of them, and the best of a group is picked after seeing the scores. The clean comparison is one test, on the test set, between configurations chosen beforehand.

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
| qwen3.5:2b | 1.9B | Q8_0 | 2.68 GB | 2.60 GB | 16384 | yes | 7.37 s (3 measured) |
| qwen3.5:4b | 4.2B | Q4_K_M | 3.32 GB | 3.65 GB | 16384 | yes | 8.89 s (2 measured) |

GPU memory is `size_vram` from Ollama's `/api/ps`, read right after the judge's own warm-up call, so it reflects the context length the judge asks for. It includes the context buffers, which is why it is larger than the file. "Time to load" was measured only on occasions when the model happened not to be in memory at the start of a configuration; the harness never unloads a model to measure it. It matters in production: Ollama drops an idle model after its keep-alive time (5 minutes unless set otherwise), and an event that arrives after that pays the load time on top of the latencies above.

| Model | Thinking | Configurations | Fastest median | Slowest median |
|---|---|---|---|---|
| qwen3.5:2b | off | 4 | 2.94 s | 4.17 s |
| qwen3.5:2b | on | 1 | 74.15 s | 74.15 s |
| qwen3.5:4b | off | 4 | 4.01 s | 5.16 s |
| qwen3.5:4b | on | 1 | 58.77 s | 58.77 s |

## Drinking time

Span error covers only events where the label and the verdict both give a drinking span: verdict span length minus label span length, so positive means the model overestimates. Daily error covers every scored event of a day and counts drinking time the way the product does (the span when there is one, the whole event for a drinking answer without one, nothing otherwise), so it also includes missed and invented drinks. It is over labelled events only, not everything the camera recorded that day.

| Configuration | Events with both spans | Mean abs span error | Mean span error | Days | Mean abs daily error | Total error |
|---|---|---|---|---|---|---|
| qwen3.5:4b / frame-short-v1 / thinking off | 8 | 3.5 s | +2.8 s | 4 | 5.5 s | +22.1 s |
| qwen3.5:2b / frame-short-v1 / thinking on | 8 | 12.5 s | +12.5 s | 4 | 25.8 s | +103.3 s |
| qwen3.5:4b / frame-short-v1 / thinking on | 7 | 10.6 s | +8.1 s | 4 | 5.8 s | +23.3 s |
| qwen3.5:2b / frame-short-v1 / thinking off | 8 | 7.7 s | +3.7 s | 4 | 15.0 s | +60.1 s |
| qwen3.5:4b / seq-detailed-v1 / thinking off | 7 | 8.2 s | +8.2 s | 4 | 12.6 s | +50.5 s |
| qwen3.5:4b / frame-detailed-v1 / thinking off | 8 | 0.0 s | +0.0 s | 4 | 20.8 s | +83.3 s |
| qwen3.5:2b / seq-detailed-v1 / thinking off | 7 | 5.4 s | -2.3 s | 4 | 45.5 s | +117.4 s |
| qwen3.5:2b / seq-short-v1 / thinking off | 6 | 8.9 s | +8.9 s | 4 | 86.3 s | +316.8 s |
| qwen3.5:4b / seq-short-v1 / thinking off | 8 | 10.5 s | +10.5 s | 4 | 44.0 s | +175.8 s |
| qwen3.5:2b / frame-detailed-v1 / thinking off | 0 | undefined | undefined | 4 | 124.8 s | -31.0 s |

Per day, for qwen3.5:2b / frame-short-v1 / thinking off (every configuration is in `daily.csv`):

| Day | Events | Labelled drinking | Model drinking | Error | Events with both spans | Span error |
|---|---|---|---|---|---|---|
| 2026-12-07 | 11 | 0.0 s | 0.0 s | +0.0 s | 0 | undefined |
| 2026-12-08 | 31 | 236.6 s | 290.0 s | +53.4 s | 6 | +38.5 s |
| 2026-12-09 | 61 | 53.3 s | 53.3 s | +0.0 s | 1 | +0.0 s |
| 2026-12-10 | 23 | 59.8 s | 66.5 s | +6.7 s | 1 | -8.8 s |

## Each configuration

### qwen3.5:4b / frame-short-v1 / thinking off

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.88 (111/126; 95% interval 0.81 to 0.93)
- Drinking precision: 1.00 (8/8; 95% interval 0.68 to 1.00)
- Drinking recall: 1.00 (8/8; 95% interval 0.68 to 1.00)
- Drinking F1: 1.00 (95% interval collapsed, see precision and recall)
- Failed replies: 3/126 (2.4%): 3 timeout
- Latency: median 4.66 s, 95th percentile 5.74 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 8 | 0 | 0 | 0 | 0 | 8 |
| sniffing | 0 | 6 | 0 | 1 | 0 | 7 |
| other | 0 | 1 | 0 | 0 | 0 | 1 |
| no_cat | 0 | 5 | 5 | 97 | 3 | 110 |

### qwen3.5:2b / frame-short-v1 / thinking on

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.52 (66/126; 95% interval 0.44 to 0.61)
- Drinking precision: 0.89 (8/9; 95% interval 0.57 to 0.98)
- Drinking recall: 1.00 (8/8; 95% interval 0.68 to 1.00)
- Drinking F1: 0.94 (95% interval 0.78 to 1.00)
- Failed replies: 24/126 (19.0%): 2 timeout, 22 truncated
- Latency: median 74.15 s, 95th percentile 100.39 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 8 | 0 | 0 | 0 | 0 | 8 |
| sniffing | 1 | 1 | 1 | 4 | 0 | 7 |
| other | 0 | 0 | 1 | 0 | 0 | 1 |
| no_cat | 0 | 1 | 29 | 56 | 24 | 110 |

### qwen3.5:4b / frame-short-v1 / thinking on

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.74 (93/126; 95% interval 0.66 to 0.81)
- Drinking precision: 1.00 (7/7; 95% interval 0.65 to 1.00)
- Drinking recall: 0.88 (7/8; 95% interval 0.53 to 0.98)
- Drinking F1: 0.93 (95% interval 0.75 to 1.00)
- Failed replies: 3/126 (2.4%): 2 timeout, 1 truncated
- Latency: median 58.77 s, 95th percentile 118.01 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 7 | 0 | 0 | 0 | 1 | 8 |
| sniffing | 0 | 3 | 2 | 2 | 0 | 7 |
| other | 0 | 0 | 1 | 0 | 0 | 1 |
| no_cat | 0 | 0 | 26 | 82 | 2 | 110 |

### qwen3.5:2b / frame-short-v1 / thinking off

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.80 (101/126; 95% interval 0.72 to 0.86)
- Drinking precision: 0.80 (8/10; 95% interval 0.49 to 0.94)
- Drinking recall: 1.00 (8/8; 95% interval 0.68 to 1.00)
- Drinking F1: 0.89 (95% interval 0.67 to 1.00)
- Failed replies: 0/126 (0.0%)
- Latency: median 3.45 s, 95th percentile 4.05 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 8 | 0 | 0 | 0 | 0 | 8 |
| sniffing | 0 | 4 | 2 | 1 | 0 | 7 |
| other | 0 | 0 | 1 | 0 | 0 | 1 |
| no_cat | 2 | 6 | 14 | 88 | 0 | 110 |

### qwen3.5:4b / seq-detailed-v1 / thinking off

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.70 (88/126; 95% interval 0.61 to 0.77)
- Drinking precision: 0.88 (7/8; 95% interval 0.53 to 0.98)
- Drinking recall: 0.88 (7/8; 95% interval 0.53 to 0.98)
- Drinking F1: 0.88 (95% interval 0.62 to 1.00)
- Failed replies: 0/126 (0.0%)
- Latency: median 4.01 s, 95th percentile 4.66 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 7 | 1 | 0 | 0 | 0 | 8 |
| sniffing | 0 | 3 | 3 | 1 | 0 | 7 |
| other | 0 | 0 | 1 | 0 | 0 | 1 |
| no_cat | 1 | 0 | 32 | 77 | 0 | 110 |

### qwen3.5:4b / frame-detailed-v1 / thinking off

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.81 (102/126; 95% interval 0.73 to 0.87)
- Drinking precision: 0.57 (8/14; 95% interval 0.33 to 0.79)
- Drinking recall: 1.00 (8/8; 95% interval 0.68 to 1.00)
- Drinking F1: 0.73 (95% interval 0.47 to 0.90)
- Failed replies: 0/126 (0.0%)
- Latency: median 5.16 s, 95th percentile 6.01 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 8 | 0 | 0 | 0 | 0 | 8 |
| sniffing | 0 | 3 | 0 | 4 | 0 | 7 |
| other | 0 | 0 | 1 | 0 | 0 | 1 |
| no_cat | 6 | 0 | 14 | 90 | 0 | 110 |

### qwen3.5:2b / seq-detailed-v1 / thinking off

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.90 (113/126; 95% interval 0.83 to 0.94)
- Drinking precision: 0.47 (7/15; 95% interval 0.25 to 0.70)
- Drinking recall: 0.88 (7/8; 95% interval 0.53 to 0.98)
- Drinking F1: 0.61 (95% interval 0.32 to 0.82)
- Failed replies: 0/126 (0.0%)
- Latency: median 2.94 s, 95th percentile 3.14 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 7 | 1 | 0 | 0 | 0 | 8 |
| sniffing | 4 | 0 | 0 | 3 | 0 | 7 |
| other | 0 | 0 | 0 | 1 | 0 | 1 |
| no_cat | 4 | 0 | 0 | 106 | 0 | 110 |

### qwen3.5:2b / seq-short-v1 / thinking off

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.78 (98/126; 95% interval 0.70 to 0.84)
- Drinking precision: 0.43 (6/14; 95% interval 0.21 to 0.67)
- Drinking recall: 0.75 (6/8; 95% interval 0.41 to 0.93)
- Drinking F1: 0.55 (95% interval 0.27 to 0.78)
- Failed replies: 0/126 (0.0%)
- Latency: median 3.21 s, 95th percentile 3.88 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 6 | 2 | 0 | 0 | 0 | 8 |
| sniffing | 1 | 0 | 2 | 4 | 0 | 7 |
| other | 0 | 0 | 0 | 1 | 0 | 1 |
| no_cat | 7 | 0 | 11 | 92 | 0 | 110 |

### qwen3.5:4b / seq-short-v1 / thinking off

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.47 (59/126; 95% interval 0.38 to 0.56)
- Drinking precision: 0.36 (8/22; 95% interval 0.20 to 0.57)
- Drinking recall: 1.00 (8/8; 95% interval 0.68 to 1.00)
- Drinking F1: 0.53 (95% interval 0.30 to 0.72)
- Failed replies: 0/126 (0.0%)
- Latency: median 4.26 s, 95th percentile 5.16 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 8 | 0 | 0 | 0 | 0 | 8 |
| sniffing | 0 | 6 | 0 | 1 | 0 | 7 |
| other | 0 | 1 | 0 | 0 | 0 | 1 |
| no_cat | 14 | 26 | 25 | 45 | 0 | 110 |

### qwen3.5:2b / frame-detailed-v1 / thinking off

- Events: 126 (8 drinking, 7 sniffing, 1 other, 110 no_cat)
- Accuracy: 0.70 (88/126; 95% interval 0.61 to 0.77)
- Drinking precision: 0.00 (0/22; 95% interval 0.00 to 0.15)
- Drinking recall: 0.00 (0/8; 95% interval 0.00 to 0.32)
- Drinking F1: 0.00 (95% interval collapsed, see precision and recall)
- Failed replies: 0/126 (0.0%)
- Latency: median 4.17 s, 95th percentile 4.18 s

Rows are the person's label, columns the model's verdict.

| truth \ verdict | drinking | sniffing | other | no_cat | failed | total |
|---|---|---|---|---|---|---|
| drinking | 0 | 8 | 0 | 0 | 0 | 8 |
| sniffing | 3 | 2 | 1 | 1 | 0 | 7 |
| other | 1 | 0 | 0 | 0 | 0 | 1 |
| no_cat | 18 | 0 | 6 | 86 | 0 | 110 |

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
