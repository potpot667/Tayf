# 14 · Neural networks against the best XGBoost, and the final choice (steps 5 and 6)

## 0 · Rules, written on 2026-12-28 before any network was trained

**To beat:** V2e with 25 features (notebook 13), chosen by the user. Everything from notebook 13 is known; no signal here is a blind test. The synthetic test split, Refusal B and any new recording day stay unopened.

### Step 5, three networks
- **CNN** (I/Q only), **CNN + LSTM** (I/Q only), **hybrid** (the CNN's summary together with the 25 features). One design each, no search over designs. Seeds 0, 1, 2.
- Input: the same 4096-sample windows as XGBoost, set to strength 1. Training: the transmissions of V2e, up to 4 windows of each instead of 1, because networks need more examples. **Control: XGBoost with 25 features on the same windows**, so a gain from more
  data is not taken for a gain from the network.
- Each time a window is seen it is turned in phase, shifted in time and slightly in frequency, sometimes mirrored in frequency, sometimes with added noise. The last training round is chosen on simulated validation captures (even groups).
- Everything after the model is identical: vote, limits from whole signals, distance check on the 25 features, width rule, chirp check.
- **A network replaces XGBoost only if all of these hold** (GNU Radio and real signals; TorchSig is in the training data):
  1. real signals: none lost, no new wrong name;
  2. GNU Radio: average right at least 3 points higher (a clear win, not luck);
  3. GNU Radio: wrong names at most 1 point more;
  4. GNU Radio: unsupported signals named at most 2 points more.
- The control replaces the present XGBoost under the same rules, with 1 point instead of 3 in rule 2.

### Step 6, 8PSK, then one winner
- **Phase rule (tried first):** QPSK raised to the 4th power leaves one clear line, 8PSK does not. A signal named QPSK (or 16QAM, BPSK) keeps the name only if the median of its line feature (`c40_line`; for BPSK `c20_line`) is at least the 5th percentile of whole simulated signals of that
  class (even groups); otherwise "PSK/QAM family". Kept if 8PSK named falls by at least 20 points on GNU Radio, right names fall by at most 2 points, and no real signal is lost.
- **Only if that fails:** 8PSK is taught as a 13th class (TorchSig transmissions on our simulated air), judged on GNU Radio's 8PSK.
- **The winner** is the version that is left. It is then put to the **five tests against V0** of notebook 10 (December won minus lost at least 6; no new wrong name; key fob, Bluetooth and noise stay right; recipe test at most 2 points lower; Refusal A at most 2 points
  more) and frozen whatever the result, with the result written beside it. Frozen means: files and checksums stored, no further change before the new recording day.

**Added on 2026-12-28 after the phase rule had failed (right names -4.4 points, allowed -2) and before 8PSK was taught.** The 13-class version is kept if, on GNU Radio and real signals, against the 12-class version:
1. real signals: none lost, no new wrong name;
2. 8PSK given another class's name: at least 20 points less;
3. the 11 old signal classes: average right at most 2 points lower, wrong names at most 1 point more ("8PSK" for another signal counts as wrong);
4. single sideband and LoRa given a name: at most 2 points more.
8PSK's own 5 % limit comes from simulated TorchSig captures (even groups), because there is no other 8PSK in the set.

**Training schedule, fixed before the first network was trained:** 30 rounds (40 were planned; shortened for time, before any training), one random window of every transmission per round (the computer has no graphics build of PyTorch; four windows per round would cost four times as much).

**Fixed before the five tests were run on the 13-class version:** Refusal A was written when no version knew 8PSK. A window of 8PSK called "8PSK" is now a right answer, so the test counts the windows given a **wrong** name; the old count (any name) is shown beside it.
Windows are judged one by one as before (score at least 0.6, distance check with the version's own limits); width rule and chirp check need a whole signal and do not take part.

---

# Results (2026-12-28)

**Winner: XGBoost with 25 features and 8PSK added as a 13th class.** Frozen in `data/ml/candidate_v1` (3 models, code copy, settings, checksums). It passes four of the five final tests, not the fifth. The app still uses V0.

## Step 5: networks against XGBoost

Whole signals, average of three seeds. Simulated signals: GNU Radio only, which no version was trained on.

| | XGBoost 25 | XGBoost, 4 windows (control) | CNN | CNN + LSTM | CNN + 25 features |
|---|---|---|---|---|---|
| Real FM right, of 58 | **53** | 53 | 43.3 | 43.3 | 46 |
| Key fob 28 / Bluetooth 3 / noise 9 | 28 / 3 / 9 | 28 / 3 / 9 | 28 / 3 / 9 | 28 / 2.3 / 9 | 28 / 3 / 9 |
| Real signals named wrongly | 0 | 0 | 0 | 0 | 0 |
| GNU Radio right % | 73.5 | 73.5 | 75.5 | **75.6** | 75.0 |
| GNU Radio wrong % | 2.1 | 3.1 | 1.4 | 1.3 | 2.2 |
| Unsupported signals named % | **39.1** | 42.1 | 52.8 | 50.8 | 53.0 |
| Real signals won / lost (majority) | | 0 / 0 | 3 / 12 | 3 / 13 | 2 / 9 |
| Kept by the rules | | no | no | no | no |

The networks are better on single windows (GNU Radio 91-92 % against 88 %), but gain only 1.5-2 points on whole signals, lose real FM stations and name foreign signals more often. The training data is simulated, and the networks follow it more closely than the features do.
One design each was tried, on a CPU, for 30 rounds: this shows that these networks do not win with this data, not that no network could. The third CNN + LSTM run was interrupted and repeated from the start with the same settings.

## Step 6: 8PSK and the final choice

- **Phase rule: dropped.** 8PSK named wrongly 74 -> 9 %, but right names fell 4.4 points (allowed 2).
- **8PSK as a class: kept, all four rules passed.** On GNU Radio 71 % right, 5 % given another name (74 % before). Price: QPSK 82 -> 73 % right.

The winner against the app's model:

| | App (V0) | Winner |
|---|---|---|
| Real FM right, of 58 | 20.7 | **53** |
| Key fob / Bluetooth / noise | 28 / 3 / 9 | 28 / 3 / 9 |
| Real signals named wrongly | 0.3 | 0 |
| GNU Radio, supported classes right % | 46.1 | **72.6** |
| GNU Radio, supported classes wrong % | 4.6 | 2.7 |
| 8PSK given another name % (GNU Radio) | 10 | 5 |
| Single sideband named % (GNU Radio / with TorchSig) | 50 / 69 | 4.5 / 51 |
| LoRa named % (whole signals, TorchSig) | 52 | 14 |

Right on GNU Radio, % (app -> winner): 16QAM 54 -> 80, 2FSK 37 -> 75, AM 30 -> 86, BPSK 51 -> 83, GFSK 24 -> 67, GMSK 16 -> 48, NBFM 9 -> 57, QPSK 67 -> 73, WBFM 63 -> 89. **Lower:** OFDM 72 -> 63, on/off keying 85 -> 77 (more Unknown, no wrong names).

| Final test against V0 | Result | |
|---|---|---|
| December FM, won - lost | 14 - 0 | pass |
| New wrong names on real signals | 0 | pass |
| Key fob, Bluetooth, noise | 40 of 40 | pass |
| Recipe test | +11.6 points | pass |
| Refusal A, wrong names (limit +2 points) | +7.4 points | **fail** |

The failure is LoRa on single windows (35 -> 80 %). The chirp check needs a whole signal, so it takes no part in that test. The verdict stays "fail" as the rule was written.

## Limits

- The 98 real signals are known: they were looked at while the versions were developed. Only a new recording day is a fair test.
- No real AM, narrow FM, PSK, QAM, 2FSK, GMSK or LoRa has been recorded.
- The TorchSig part of the recipe test and Refusal A is not independent, because the winner trained on TorchSig signals (LoRa and single sideband not among them).

## Checks

Production files: unchanged by checksum. Tests: all pass except `test_record_from_live_with_retune`, which fails about half the time: the simulated radio makes samples at 0.78 x real time on this PC. With a fast source the current code and the last commit both record exactly 1.21 s, nothing lost.

Rerun: `scripts/exp14/` 1 to 6, in order (networks: about 4 hours on this CPU).
