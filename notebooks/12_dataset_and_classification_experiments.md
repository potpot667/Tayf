# 12 · Dataset and classification experiments (bandwidth, V2a, V2b, V2c, chirps)

## 0 · Protocol, written on 2026-12-27 before any result below existed

**What never changes:** the 22 features, XGBoost (depth 4, rate 0.05, 600 rounds), the vote (up to 32 windows, at least 3 valid ones of 6 dB, limits 0.6 / 0.6), the
distance check's recipe (refitted on each training set), seeds 0, 1, 2, 2000 windows per class, the split of the 100 groups per class. The synthetic test split,
Refusal B and any new recording day stay closed. Nothing in the app changes.

**Versions, one change at a time.** Example *i* of a class is the same transmitter, with the same strength and group, in every V2 version.

| Version | Change against the one before |
|---|---|
| V0 | the set behind the app's model |
| V1 | broadcast FM replaced by realistic programmes |
| V2a | the other 11 classes get realistic waveforms, still inserted into windows in V0's way |
| V2b | the same transmitters as raw 8-bit HackRF captures, then Tayf's own Inspector, channel cut and window choice |
| V2c | V2b seen through a realistic radio environment |

V1b (notebook 11) is not in this line.

**The five tests** are those of `tayf/ml/compare_v1.py`, unchanged, against V0 and also against the version before:
December signals won minus lost at least 6; no new wrong name; key fob, Bluetooth and noise stay right; recipe test loses at most 2 points of macro F1;
Refusal A rises at most 2 points. A signal's answer is what at least 2 of 3 seeds say.
Against the version *before*, "at least 6 won" is not expected of every small step, so that line is reported but only the test against V0 decides adoption.

**Bandwidth approaches.** A: 22 features. B: 22 + log10 of the measured 99 % bandwidth in Hz. C: 22 features, and if the FM family is accepted the measured bandwidth
names it (above 30 kHz WBFM, below NBFM; limit fixed in notebook 11). Bandwidth is always measured from the received samples by the same code in training and use:
the 99 % width that the feature extractor itself finds in the 4096-sample window. The generator's own number is never used.
B or C is preferred to A only if it gains on real or other-software signals without adding wrong names on real signals and without losing more than 2 points on the recipe test.

**Generators.** GNU Radio and TorchSig are also our only independent test. If their signals enter the training set, that test is spent. So they are compared with
our own generator, and enter training only if our own generator is clearly worse on a class and cannot be corrected.

---
*Findings below are added as each experiment finishes. All real signals here (98, up to 26-12-2026) were already known from notebooks 06-11: they are a second check, not a blind one.*

## 1 · Does the bandwidth in Hz help? (V0 and V1)

Three seeds. Real signals: 58 FM, 40 others (28 key fob, 3 Bluetooth, 9 noise).

| | V0: A | V0: B | V0: C | V1: A | V1: B | V1: C |
|---|---|---|---|---|---|---|
| Real FM right (of 58) | 20.7 | 21.0 | **30.0** | 46.0 | 36.7 | 46.0 |
| Real FM right, next second | 21.7 | 19.7 | **27.0** | 47.0 | 35.7 | 48.0 |
| Wrong names, real | 0.3 | 0 | 0.3 | 0 | 0 | 1.0 |
| Bluetooth right (of 3) | 3 | **0** | 3 | 3 | **0** | 3 |
| Recipe test, macro F1 | 78.0 | 78.8 | 78.5 | 76.7 | 77.8 | 78.8 |
| Single sideband windows named | 68 % | 1 % | | 67 % | 1 % | |
| LoRa windows named | 35 % | 11 % | | 61 % | 25 % | |
| 8PSK windows named | 18 % | 10 % | | 20 % | 10 % | |

- **B (23 features) loses real signals** (Bluetooth is no longer named; V1 loses 9 of 46 FM), but refuses unsupported signals far better.
- **C (width rule) turns "FM family" answers into names**: +9 on V0. On V1 almost nothing is left to win, and it adds one wrong name: R112, a quiet programme read as 24 kHz, which the
  model alone had right. A rule that speaks only when the model does *not* name the class would avoid this case; that is an idea made after seeing it, not a tested result.
- **By the rule fixed in section 0 neither is preferred:** B fails on real signals, C on V1's one new wrong name (on V0 it would qualify).

**Wrong width readings** (every width multiplied by a factor; real signals right, %):

| Factor | 0.5 | 0.7 | 1 | 1.4 | 2 |
|---|---|---|---|---|---|
| V0, B | 62 | 59 | 59 | 56 | 41 |
| V0, C | 70 | 71 | 71 | 71 | 71 |
| V1, B | 83 | 83 | 75 | 75 | 62 |
| V1, C | 85 | 88 | 88 | 89 | 89 |

C hardly reacts to errors; B collapses when the width reads double. B even *improves* on V1 when widths read too small, so it has learnt the training set's own widths.

**How good is the reading?** (other software's signals with known width; `scripts/exp12/6_width_accuracy.py`) Within 20 % of the truth: 80-91 % of signals above 20 dB, 49-63 % at 6-12 dB, where
about a third is off by more than a factor of 2. AM and on/off keying collapse onto their carrier at any strength (40-60 % off by more than 2). The Inspector's own width (longer capture)
is better everywhere: at 6-12 dB 61-78 % within 20 %.

**Classes the model never saw** (trained without GMSK, 16QAM and NBFM; share of such whole signals that still gets a class name; C is the same as A here, since without NBFM the rule never speaks):

| | V0: A | V0: B | V1: A | V1: B |
|---|---|---|---|---|
| Other software's signals | 27 % | **2 %** | 29 % | **2 %** |
| Own validation groups | 24 % | **0 %** | 32 % | **5 %** |

B's strength is refusing, not naming. In B both the model and the distance check see the width; which of the two does the refusing was not separated.

**A mistake on the way, corrected:** the first run of B had its distance check fitted on the wrong column (`features.csv` names `airtime` twice), so it refused nearly everything. It showed up as 0 % on
B's own validation data. Checks refitted, models unchanged, test added; the old log is in `bandwidth/superseded/`.

## 2 · Which generator for which class?

Small sets (150-180 windows per class and maker, 6-32 dB), a small model per maker, tested on the other makers' signals. Macro F1, %:

| trained on \ tested on | GNU Radio | TorchSig | ours (V2a) | V0 |
|---|---|---|---|---|
| GNU Radio | *87* | 75 | 59 | 65 |
| TorchSig | 71 | *81* | 51 | 60 |
| ours (V2a) | 70 | 64 | *69* | 75 |
| V0 | 72 | 68 | 69 | *82* |

(*italic* = own held-out signals.) Ours is the hardest set to recognise for everyone, itself included, because it is the most varied, but it does **not** transfer better than V0's.
Real key fob and Bluetooth values inside each maker's range: V0 95 / 93 %, ours 91 / 92 %, GNU Radio 79 / 98 %, TorchSig 71 / 96 %.

| Class | Chosen | Why |
|---|---|---|
| WBFM | V1's station | matches real FM; GNU Radio's and TorchSig's models find 52 % and 17 % of other makers' FM, V1-type ours 73 % |
| NBFM | own mixture (handheld + plain) | V0's, V1b's and the mixture are level (41-48 % of GNU Radio's found, 0-2 % of TorchSig's): kept for variety, not for a gain |
| AM | own airband voice | TorchSig transfers better (85 against 65 %), but its AM has no speech, pauses or push-to-talk |
| OOK | own remote-control codes | GNU Radio's and TorchSig's keying does not look like the real fob (79 and 71 % covered). **Too narrow, see section 3** |
| 2FSK, GMSK, BPSK, QPSK, 16QAM, OFDM | own | equal or better transfer than the two tools |
| GFSK | own | TorchSig transfers much better (79 against 37 %); ours is confused with GMSK, whose waveform overlaps with it by nature |

GMSK with BT 0.5 was removed from our recipe: at index 0.5 it *is* Bluetooth's GFSK, so the same waveform had two labels.
Following section 0, no GNU Radio or TorchSig signal enters training, so they remain an independent test.

## 3 · V2a: realistic waveforms for the other 11 classes

24 000 examples, none missing. **Not adopted: passes 1 of 5 tests.**

| Test | against V0 | limit | against V1 |
|---|---|---|---|
| December, won - lost | +6 | >= 6 | -5 |
| New wrong names | 1 | 0 | 1 |
| Key fob, Bluetooth, noise | 39 of 40 | 40 | 39 of 40 |
| Recipe test | -5.7 | >= -2 | -4.4 |
| Refusal A | +12.6 | <= +2 | +3.6 |

- **Main cause: on/off keying.** Other software's plain random-bit keying is found in 56 % instead of 95 % of windows (34 % called 2FSK). Our OOK is almost only remote-control pulse codes. The real fob stays 28 of 28.
- Better: AM 72 -> 81 %, BPSK 80 -> 83 %. Worse: GFSK 68 -> 59 %, narrow FM 38 -> 33 %, 16QAM 80 -> 76 %; 8PSK is named twice as often (20 -> 43 %).
- One FM station (R107) is called OFDM and one Bluetooth signal (R027) becomes Unknown, by all three seeds.
- V2a's three models were trained a second time: the first set (kept in `compare/V2a_first`) could not be reproduced exactly from the final data file, the second can. The verdict and every real signal count are the same; the scores moved by 0.2 points at most.
- The recipe was **not** adjusted after this result: that would tune it to the test. V2b and V2c therefore carry the same gap.

## 4 · V2b: raw captures through Tayf's own steps

The same transmitters, now as raw 8-bit HackRF captures with realistic tuning offset, then the app's Inspector, its **classifier** channel cut (never the Inspector's tapered channel) and its choice of
windows around bursts. A test checks that a training window equals what the app would give the model. 23 998 examples (2 AM attempts failed and were dropped). **Not adopted: passes 0 of 5 tests against V0.**

| Test | against V0 | limit | against V2a |
|---|---|---|---|
| December, won - lost | +2 | >= 6 | -4 |
| New wrong names | 1 | 0 | 0 |
| Key fob, Bluetooth, noise | **23 of 40** | 40 | 23 (V2a: 39) |
| Recipe test | -2.7 | >= -2 | +3.1 |
| Refusal A | +4.2 | <= +2 | -8.4 |

- **The key fob falls from 28 to 14, although the model is sure of it.** The distance check withdraws the name (section 6).
- What the app really sees differs from the ideal window: on/off keying reads 0.46 of its true width, AM 0.87, both with a wide spread, because the carrier holds most of the power. The model must learn from such cuts.
- Random keying recovers from V2a's fall (windows of GNU Radio 62 -> 91 %, TorchSig 51 -> 83 %).

## 5 · V2c: a realistic radio environment

Everything is drawn in the same way for every class, except what the band itself dictates (FM broadcast: more neighbours, longer echoes).

| Effect | Range | Basis |
|---|---|---|
| SNR in the signal's width | 6-46 dB, even | the app's 6 dB rule; our strongest recordings |
| Frequency, clock error | crystal error, applied to carrier and sample clock together | one crystal in the HackRF |
| Echoes | 75 % of signals, 1-6 paths, delays 20 ns - 4 µs, direct path 0-20 dB stronger, a quarter of them moving | usual indoor / outdoor values |
| Neighbour | 25 % (FM broadcast 60 %, 200-400 kHz away), -30 to +6 dB | crowded band |
| Span shape, HackRF line | tilt, filter edges, line in 10 % of groups | measured, notebook 02 |
| Mirror image | -34 to -50 dB | our measurement gave only "34-38 dB or better" |
| DC offset, 8 bits, level | -36 to -44 dBFS, real rounding, 3 % driven near clipping | measured |
| Clicks | 5 % | assumption |

23 973 examples. **Shortcut check:** guessing the class from the bookkeeping alone (SNR, echoes, neighbour, level ...) is right in 9.6 % of cases, chance is 10 %, so no class can be recognised by its radio conditions
(12.2 against 9.1 % with FM broadcast, the intended exception). **Not adopted: passes 3 of 5 tests against V0.**

| Test | against V0 | limit | against V2b |
|---|---|---|---|
| December, won - lost | -3 | >= 6 | -5 |
| New wrong names | 0 | 0 | 0 |
| Key fob, Bluetooth, noise | **15 of 40** | 40 | 15 (V2b: 23) |
| Recipe test | **+3.1** | >= -2 | +5.8 |
| Refusal A | **-12.3** | <= +2 | -16.4 |

- The best **model** of all versions: best on other software's windows, fewest unsupported signals named, no wrong name on a real signal, 8PSK named 0 %.
- V2c's data now cover the real signals: 99.7 % of the key fob's feature values lie inside the training range (V0 89), FM 96 (V0 84), Bluetooth 91 (V0 85).
- The worst **answers** of all versions on real signals, because of the distance check.
- Real FM: 20 right, 24 "FM family", 14 Unknown. With handheld and broadcast FM both realistic, the model hesitates between them.

## 6 · Why V2b and V2c refuse the real key fob (diagnosis made after the results)

Example: key-fob capture R000 gets on/off keying with a score of 0.9999 in every window. Its relative distance is 0.524, the limit 0.506: refused.

**The limit is measured on the wrong kind of group.** The check's recipe takes groups of 20 *different* transmitters and uses the middle distance of each group. That averages the differences between transmitters away.
A real signal is *one* transmitter, so its value scatters much more. The tighter a class sits in the training data, the lower the limit: on/off keying 0.81 (V0), 0.79 (V2b), 0.51 (V2c).
V2c's check even refuses 21-41 % of V2c's own simulated signals of each class, where 5 % was intended (V0's check: 6-67 %, so **the app's check has the same fault**).

Same models, three rules for the limit (mean of 3 seeds; "whole signals" = limits from V2c's simulated validation captures; no real signal and no other software used):

| | Limit | Real FM (58) | Fob (28) | Bluetooth (3) | Wrong, real | Other software right / wrong | Unsupported named |
|---|---|---|---|---|---|---|---|
| V0 | as in the app | 20.7 | 28 | 3 | 0.3 | 44 / 6 % | 42 % |
| V0 | whole signals | 21.7 | 28 | 3 | **4.0** | 58 / 11 % | 60 % |
| V1 | as in the app | 46.0 | 28 | 3 | 0 | 46 / 6 % | 49 % |
| V1 | whole signals | 50.0 | 28 | 3 | 0 | 57 / 10 % | 61 % |
| V2c | as in the app | 20.0 | **5** | 1.3 | 0 | 34 / 4 % | 31 % |
| V2c | whole signals | 46.0 | **28** | 1.3 | 0.7 | 61 / 8 % | 45 % |
| V2c | no check | 51.0 | 28 | 1.3 | 0.7 | 67 / 8 % | 52 % |

- With limits from whole signals, V2c keeps every fob and names FM as V1 does. It names about as many unsupported signals as the app's setup today (45 against 42 %).
- The price: 0.7 wrong names on real signals (R107, called OFDM) and more names for unsupported signals than with the tight limit.
- With correct limits the check does little: "whole signals" is close to "no check" in every row. **Today it protects mainly by refusing too much.** A better way to recognise foreign signals is needed, not only a better limit.
- This is a diagnosis on signals we already knew. It changes no verdict above and needs a fresh test.

## 7 · Bandwidth on the V2 versions

Real FM right of 58 / wrong names on real signals / recipe test:

| | V0 | V1 | V2a | V2b | V2c |
|---|---|---|---|---|---|
| A: 22 features | 21 / 0.3 / 78.0 | 46 / 0 / 76.7 | 39 / 1 / 72.2 | 37 / 1 / 75.3 | 20 / 0 / 81.1 |
| B: 23 features | 21 / 0 / 78.8 | 37 / 0 / 77.8 | 30 / 0 / 79.3 | 33 / 0.7 / 78.3 | 19 / 0 / 83.8 |
| C: width rule | **30** / 0.3 / 78.5 | 46 / 1 / 78.8 | 38 / 2 / 74.1 | 37 / 1 / 76.6 | **44** / 0 / 83.3 |

- **C qualifies by the rule of section 0 on V0 and on V2c**, not on V1, V2a and V2b. On V2c it settles exactly the hesitation described in section 5.
- **B does not qualify:** fewer real signals named in V1, V2a, V2b, V2c. Its strength stays the refusal (single sideband named 0-2 % in every version).
- **Narrow FM of other software** (whole signals, V2c): 17 -> 46 % right with the rule. LoRa gets worse with it on V2c (66 -> 81 % named), so the rule needs the chirp check beside it.
- **Wrong widths, V2c:** from 0.85 to 2 times the true width C gives the same answers (60.5 % of the real signals right, none wrong). At half the width 5 % of the real signals get a wrong name.
- **SNR and neighbours** (signals within 20 % of the true width, V2c captures):

| | 6-12 dB | 12-20 | 20-30 | > 30 | no neighbour | weak neighbour | strong neighbour (> -10 dB) |
|---|---|---|---|---|---|---|---|
| in the 4096-sample window | 54 % | 71 | 76 | 82 | 77 | 76 | **53** |
| Inspector, whole capture | 70 % | 80 | 84 | 90 | 84 | 80 | 85 |

  The Inspector's width is the better one everywhere and does not suffer from a strong neighbour. A width rule in the app should use it; the rule tested here used the window's width.

## 8 · LoRa chirps: an independent check (isolated)

**Idea.** A chirp's frequency climbs at a constant rate *k*. Multiply the signal by a copy of itself delayed by *t*: a chirp becomes a steady tone at *k·t*, whatever the data and the tuning error. At five delays the tone must move
in proportion. Constants set beforehand, no training (`tayf/ml/chirp_eval.py`).

| | Found |
|---|---|
| LoRa-type signals of TorchSig (6-40 dB) | **48 of 59** |
| Everything else of other software (11 known kinds, 8PSK, single sideband) | **0 of 1586** |
| Our V2b / V2c captures | 0 of 736 |
| Our real recordings | 0 of 98 |
| Noise alone | 0 of 300 |
| Own chirps, spreading 7, 9, 11 | all from 3 dB on, none at 0 dB or below |
| Own chirps, spreading 12 | **none at any strength** |

- It catches what all versions call broadcast FM (52-85 % of the LoRa signals). For comparison, no dataset version cured it.
- **Limits:** spreading 12 climbs so slowly that its tone sits too close to 0 for the short delays used; longer delays should solve it (not tried). The 11 misses are strong signals too, so the cause is the waveform, not noise.
  **No real LoRa signal has been recorded yet.**
- First run stopped on an empty bandwidth reading and used the generator's bandwidth; both corrected before the numbers above (the width is now the Inspector's; own chirps use their known width).

## 9 · Everything side by side

22 features, limits as in the app, mean of three seeds.

| | V0 (app) | V1 | V2a | V2b | V2c | V2c + width rule |
|---|---|---|---|---|---|---|
| **Five tests passed** | reference | 4 | 1 | 0 | 3 | not judged |
| Real FM right, earlier days (30) | 10.7 | 25.0 | 23.0 | 22.0 | 10.0 | 27.0 |
| Real FM right, December (28) | 10.0 | 21.0 | 16.0 | 15.0 | 10.0 | 17.0 |
| Real FM "FM family" / Unknown | 9.3 / 27.7 | 1 / 11 | 0 / 18 | 0 / 20 | 24 / 14 | 0 / 14 |
| Fob, Bluetooth, noise right (40) | 40 | 40 | 39 | 23 | 15.3 | 15.3 |
| Wrong names, real (98) | 0.3 | 0 | 1 | 1 | 0 | 0 |
| Other software, whole signals: right | 45 % | 47 | 48 | 43 | 34 | 40 |
| ... right or right family | 53 % | 53 | 57 | 51 | 46 | 48 |
| ... Unknown | 42 % | 41 | 36 | 44 | 50 | 50 |
| ... wrong | 5.5 % | 6.0 | 6.6 | 5.2 | 3.6 | 2.5 |
| Recipe test, macro F1 (single windows) | 78.0 | 76.7 | 72.2 | 75.3 | 81.1 | 83.3 |
| 8PSK / single sideband / LoRa named | 10 / 69 / 52 % | 11 / 69 / 85 | 38 / 65 / 71 | 20 / 54 / 62 | 0 / 43 / 66 | 1 / 43 / 81 |
| Own simulated V2c captures: right / wrong | 58 / 4.2 % | 60 / 4.5 | 70 / 2.7 | 65 / 1.9 | 63 / 1.2 | 65 / 1.1 |

Whole signals of other software, right class in %:

| | AM | WBFM | NBFM | OOK | 2FSK | GFSK | GMSK | BPSK | QPSK | 16QAM | OFDM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V0 | 19 | 57 | 4 | 83 | 39 | 23 | 24 | 51 | 65 | 54 | 78 |
| V1 | 19 | 73 | 4 | 87 | 42 | 24 | 22 | 51 | 65 | 54 | 77 |
| V2a | 25 | 68 | 10 | 49 | 53 | 22 | 27 | 66 | 73 | 62 | 79 |
| V2b | 19 | 67 | 3 | 25 | 45 | 33 | 24 | 50 | 68 | 61 | 78 |
| V2c | 12 | 53 | 17 | 2 | 35 | 24 | 33 | 52 | 51 | 48 | 48 |
| V2c, limits from whole signals (section 6) | 33 | 88 | 25 | 58 | 67 | 53 | 51 | 82 | 72 | 72 | 79 |
| V0, limits from whole signals | 40 | 79 | 14 | 89 | 63 | 45 | 31 | 73 | 70 | 68 | 82 |

Confusion matrices, curves over SNR and all tables: `data/ml/exp12/report/`.

### Recommendations

1. **Keep the app's model for now.** No version passes all five tests.
2. **Repair the distance check's limits first** (measured on whole simulated signals). This is the biggest single effect found. Fix the rule in writing, then test it once on a new recording day.
3. **Continue from V2c, not V2a or V2b**, with the width rule (Inspector's width) and the chirp check beside it.
4. **Do not add bandwidth as the 23rd feature.** It helps to refuse, but costs real signals.
5. If one small gain is wanted without retraining: the width rule on today's model (real FM 21 -> 30 of 58, no added wrong name).

### Remaining weaknesses

- On/off keying is too narrow in V2 (remote-control codes only); random keying is 58 % right even with repaired limits (V0: 89 %).
- GFSK and GMSK overlap by nature; Bluetooth is often answered "FSK family" with V2c.
- AM of other software is weak in every version (12-40 %), narrow FM too (4-25 % without the width rule).
- Single sideband is called OFDM (41 % with V2c).
- Real signals exist for only four classes (FM, one key fob, Bluetooth, noise). The 98 were all known before; none is a blind test.
- Neighbour and echo ranges in V2c are plausible assumptions, not measured in Lebanon.

### Next

1. New limits + V2c + width rule + chirp check as **one** fixed candidate, same five tests, then the new recording day, once.
2. V2d: only on/off keying changed (add plain random keying, several duty cycles).
3. A better recogniser of foreign signals than the relative distance; the bandwidth is a promising ingredient (section 1).
4. Recordings that would help most: airband AM, a handheld radio, a LoRa device, a second key fob.

## 10 · Files and sources

- Data, models, answers, logs: `data/ml/exp12/` (about 27 GB, of which 19 GB raw V2c captures; not in Git). Scripts: `scripts/exp12/` (README there; `run_all.sh` continues where it stopped).
- V2b keeps raw captures only for the validation part; the training part can be made again from the seeds.
- Signal parameters: [wireless M-Bus](https://www.analog.com/en/resources/app-notes/an-0987.html), [Bluetooth LE](https://docs.silabs.com/bluetooth/10.1.0/bluetooth-le-fundamentals/03-physical-layer),
  [AIS](https://www.itu.int/dms_pubrec/itu-r/rec/m/R-REC-M.1371-1-200108-S!!MSW-E.doc), [LTE](https://helpfiles.keysight.com/csg/89600b/webhelp/subsystems/lte/content/lte_overview.htm), [DAB](https://www.ant.uni-bremen.de/sixcms/media.php/97/s628.pdf),
  [airband radios](https://www.etsi.org/deliver/etsi_EN/300600_300699/300676/01.02.01_60/en_300676v010201p.pdf), [KeeLoq remote](https://www.alldatasheet.com/datasheet-pdf/pdf/74925/MICROCHIP/HCS301.html).
  From memory, not checked: KeeLoq pulse timing, classic Bluetooth's index, GSM figures.
