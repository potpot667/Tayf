# 13 · The candidate, steps 1 to 4 (decisions, weak signals, features, training data)

## 0 · Rules, written on 2026-12-27 before the results of steps 1 to 4

**What was already known when these rules were written:** everything in notebook 12, and one diagnosis of AM (section 2.1). All 98 real signals and all GNU Radio / TorchSig signals are old
acquaintances. Nothing here is a blind test; that is the new recording day, which stays unopened, like Refusal B and the test split.

**Fixed throughout:** XGBoost depth 4 / rate 0.05 / 600 rounds, seeds 0, 1, 2, the vote (at least 3 valid windows of 6 dB, limits 0.6 / 0.6), 2000 windows per class. Nothing in the app changes.

**What is measured.** Whole signals through the app's own path: 98 real signals; 780 GNU Radio and 960 TorchSig signals (11 classes the model knows, and 8PSK, single sideband, LoRa, which it does not);
V2c validation captures. The validation captures are split by group: **even groups set limits, odd groups are scored.** No limit is ever set on a real, GNU Radio or TorchSig signal.

**A change is kept only if all four hold against the version before it** (real signals: the answer of at least 2 of 3 seeds; others: mean of the seeds):

1. real signals: no new wrong name, and at least as many won as lost;
2. other software: average over the classes of "right" rises by at least 1 point, or the class the change is meant for rises by at least 5;
3. other software: wrong names rise by at most 1 point;
4. unsupported signals named: at most 2 points more.

Step 1 as a whole is compared with **V0 as it is in the app**, because it changes the meaning of the distance check itself.

**Step 1, decisions**
- *Limits:* 95th percentile, per class, of the relative distance of whole simulated signals (V2c validation captures, even groups, at least 3 valid windows).
- *Width inside the check:* the same check with the measured width as 23rd number (the model keeps 22). Taken only if it names at least 5 points fewer unsupported signals and loses at most 2 points of right answers and no real signal.
- *Width rule:* FM family accepted, then above 30 kHz WBFM, below NBFM.
- *Chirp check:* a found chirp is answered "LoRa-type chirp" before the model speaks. Constants as in notebook 12.

**Step 2, weak signals**
- *AM:* if the Inspector finds a carrier (at least 25 % of the power) and a width under 8 kHz, the channel is cut as if the signal were 8 kHz wide (or a quarter of the capture's rate, if that is less). The training and calibration windows are cut again
  the same way, and the model is trained again ("V2d"). The rule looks at the carrier and the width, never at the class.
- *Narrow FM:* the width rule with the Inspector's width instead of the window's.
- *GFSK / GMSK:* a name is given only if the winner has at least the share *r* of the two scores together, otherwise "FSK family". *r* is the smallest value at which at most 5 % of the names on the even validation groups are the sibling's.

**Step 3, features:** the 22 against the 25 of notebook 06 ("set I", unchanged), each with its own model and distance check.

**Step 4, training data:** V2d against V2e, in which every second example of ten classes (not WBFM, not Noise) is a TorchSig transmission put through the same simulated air, receiver and cut. TorchSig is then no longer independent: **step 4 is judged on
GNU Radio and real signals only.** The limits still come from our own captures.

# Results (2026-12-28)

## 1 · In short

Right answers rise at every step, and the last version is far ahead of the app's V0 on known signals. The price is always the same one: **the better the model knows PSK / QAM, the more often it gives 8PSK, which it was never taught, the name QPSK.**

"Real" counts are means of three seeds; "other" = GNU Radio and TorchSig, average over the classes.

| | V0, as in the app | Step 1: V2c, repaired decisions | Step 2: V2d, AM cut + Inspector width | Step 3: V2d, 25 features | Step 4: V2e (TorchSig mixed in), 22 | Step 4: V2e, 25 |
|---|---|---|---|---|---|---|
| Real FM right, of 58 | 20.7 | 51.0 | 51.7 | 53.0 | 51.0 | **53.0** |
| Key fob 28 / Bluetooth 3 / noise 9 | 28 / 3 / 9 | 28 / 1.3 / 9 | 28 / 1.7 / 9 | 28 / 3 / 9 | 28 / 2 / 9 | **28 / 3 / 9** |
| Real, wrong names | 0.3 | 0.7 | 1.0 | 0 | 0 | **0** |
| Other: right % | 45.4 | 64.1 | 67.5 | 69.4 | 72.3 * | 76.0 * |
| Other, GNU Radio only: right % | 46.1 | 61.8 | 65.6 | 67.3 | 70.5 | **73.5** |
| GNU Radio only: wrong names % | 4.6 | 5.2 | 5.2 | 4.6 | 3.6 | **2.1** |
| Unsupported signals named % | 43.8 | **26.3** | 27.0 | 44.8 | 34.2 | 46.2 |
| of these 8PSK / single sideband / LoRa | 10 / 69 / 52 | 17 / 50 / 12 | 19 / 50 / 12 | 67 / 54 / 14 | 41 / 48 / 14 | 75 / 51 / 14 |

\* TorchSig is in the training data from step 4 on, so only the GNU Radio rows are independent there.

## 2 · Verdicts by the rules of section 0

| Change | Real signals | Rules 1-4 | Kept by the rules? |
|---|---|---|---|
| 1 V0 -> V2c with repaired decisions | won 30, lost 2 (Bluetooth), new wrong name R107 (FM called OFDM) | no, yes, yes, yes | **No** (rule 1) |
| 1b width inside the distance check | lost 17 FM | fails | **No**, although unsupported names fall to 10 % |
| 2a AM cut | AM right 41 -> 72 %; new wrong name R112 (FM called narrow FM) | no, yes, yes, yes | **No on its own** |
| 2b Inspector's width in the FM rule | R112 repaired, one more right | yes, no, yes, yes | **No on its own** (too small a gain) |
| 2c GFSK / GMSK share | no change at all | - | **No**: the calibrated limit is 0.50 to 0.52, it never acts |
| 3 25 features | won 2, lost 0, no wrong name | yes, yes, yes, **no** (+17.8) | **No** (8PSK named) |
| 4 TorchSig, 22 features | lost 1 | no, yes, yes, no (+12.0) | **No** |
| 4 TorchSig, 25 features, against V2d with 25 | won 0, lost 0; GNU Radio +6.2 | yes, yes, yes, yes | **Yes**, but it stands on step 3 |

**Two comparisons made afterwards, not in the rules, so only a hint:** 2a and 2b together pass all four against step 1. V2e with 22 features passes all four against V0 as it is in the app, also on GNU Radio alone
(won 30, lost 1, no new wrong name; right +24.4 points; unsupported -7.4 points). V2e with 25 features fails there only on unsupported names (+2.4 with both programs, +9.1 with GNU Radio alone; allowed +2).

## 3 · What was learned

- **The limits were the largest fault.** Measured on whole signals they bring V2c from 20 to 36 real FM stations and the key fob from 5 to 28; the width rule brings FM to 51.
- **AM was a cutting problem.** An AM signal is mostly carrier, reads far too narrow, and gave too few windows. Cut at least 8 kHz wide, right answers rise from 41 to 72 % (GNU Radio 48 -> 77).
- **Narrow FM:** 4 % (V0) -> 58 %, almost all from step 1. No real narrow FM is recorded yet.
- **GFSK / GMSK** remain the weakest pair (GNU Radio, best version: 65 and 48 %). They are seldom confused (about 10 %); mostly the answer is Unknown. The measured FSK index overlaps (GMSK 0.34-0.42, GFSK 0.36-0.72), so it is a hint at most.
- **LoRa:** the chirp check finds 81 % and never fired on another signal here.
- **On/off keying of other software:** 83 % (V0) -> 49 % (V2c) -> 76 % (V2e, 25). TorchSig repairs what our remote-control-only recipe lost, but V0 is still ahead there.
- **8PSK called QPSK:** the same family with more phases. Single sideband is called OFDM about half the time.

## 4 · Limits

All 98 real signals were known before, and 58 of them are FM. There is no real AM, narrow FM, GMSK, PSK, QAM or LoRa. Limits come from simulated signals. TorchSig examples share their generator with the TorchSig test signals (another seed).
Step 1's check with limits "from groups" repeats the production recipe exactly (asserted), but the candidate as a whole does not run inside the app yet.

**One error found on the way:** the TorchSig loader also "slowed down" signals that read too narrow, which would have sped AM up several hundred times. It crashed before writing anything, was repaired, and now has a test.

## 5 · Decision for the user before steps 5 and 6

Which version the neural networks must beat: **V2e with 25 features** (best names, but 8PSK is called QPSK) or **V2e with 22** (4 points fewer right, refuses more). Recommended: 25, and in step 6 a rule written first for 8PSK:
either answer "PSK/QAM family" when the number of phases is not clear, or teach 8PSK as a class.

## 6 · Files

`tayf/ml/candidate.py`, `scripts/exp13/1_torchsig_clean.py`, `2_step1.py`, `3_steps_2_to_4.py`, `4_against_v0.py`; data, models and tables `data/ml/exp13/`; `tests/test_exp13.py`.
