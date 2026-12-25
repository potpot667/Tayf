# Architecture corrections (December 2026)

Seven corrections to the pipeline as audited at commit `61820ac`. No model was retrained, no class or threshold
was changed, the dashboard was not redesigned.

**Rule used throughout:** new information is *added beside* the old fields. `modulation.decision`, `status`,
`confidence` and the rest keep their old values, so the frozen model and its decisions stay a reproducible baseline.
The one part whose *results* change is live / playback detection (section 1).

| # | Correction | Where |
|---|---|---|
| 1 | Detection separate from the display; complete search of recordings | `tayf/dsp/engine.py`, `tayf/session/manager.py` |
| 2 | Presence, classification, uncertainty and failures are separate outcomes | `tayf/ml/outcome.py` |
| 3 | One documented channel cut for training and inference | `tayf/dsp/preprocess.py`, `tayf/ml/preprocess_eval.py` |
| 4 | Absolute and relative distance side by side | `tayf/ml/ood.py` (`distances`) |
| 5 | Verification evidence placed in frequency and time | `tayf/dsp/evidence.py`, `tayf/dsp/verify.py` |
| 6 | Clipping and lost samples travel with the samples | `tayf/core/quality.py`, `tayf/sources/live.py`, `tayf/core/sigmf_io.py` |
| 7 | Probabilities, window agreement and verification reported separately | `tayf/ml/outcome.py` (`evidence`) |

## 1. Detection is separate from the display

**Before.** The detector ran on the spectrum drawn on the screen. That spectrum used at most the first 262 144 samples
of each frame: at 20 frames/s, 52 % of the samples at 10 MS/s and 26 % at 20 MS/s. The display's FFT size and DC switch
changed what was detected; pausing the display stopped live detection; a recording was only searched where it was played.

**Now.** `DetectionEngine` has its own FFT (2048), DC removal and sample count. The detector's mathematics (FCME, 6 dB rule,
0.3 s peak hold) and the tracker are unchanged. It still runs once per 50 ms, so the tracker's "3 of the last 5" means the same
at every rate; above about 5 MS/s that step now holds 2 to 4 spectra, all entering the peak hold.

- *Playback:* every sample the playback advances over is examined.
- *Whole recording:* a background search starts when a recording is opened in the dashboard, first sample to last,
  whatever the play position (`GET /api/session/detections/offline`, or `python -m tayf detect <file>`). It is not shown in the
  dashboard yet. When it has finished, its signals are what the history stores, once per playback session.
- *Live:* a thread of its own follows the radio, also while the display is paused.

**Why every sample counts equally.** Welch weights samples by a Hann window w. With 50 % overlap, each sample lies in two
windows and w[i] + w[i + N/2] = 1. Consecutive blocks therefore also overlap by N/2 and the last block is moved back to end
on the last sample. No FFT spans a retune or a known sample loss.

**When a signal was on.** The peak hold keeps a burst for up to 0.3 s after it ended. The times reported by the complete search
come from the newest spectrum alone: the synthetic 200 ms key-fob burst reads 197 ms (492 ms with the hold).

| Whole recording | Rate | Examined before (display cap) | Examined now | In clipped blocks | Time needed |
|---|---|---|---|---|---|
| synthetic scene, 5 s | 2 MS/s | 100 % (played through) | 100 % | 0 % | 0.9 s |
| FM 98 MHz, 22.3 s | 10 MS/s | 52 % | 100 % | 0 % | 10 s |
| Wi-Fi channel 7, 2.0 s | 20 MS/s | 26 % | 100 % | 1.95 % | 1.5 s |

Test: a 12 ms burst placed in the part of a frame that is never drawn is now found, by playback and by the complete search,
with identical results for display FFT sizes 512, 2048 and 8192.

**Live**, measured with a stand-in radio replaying real recordings in real time (6 s each, display running):

| Rate | Samples examined before | now | Display frames/s before | now |
|---|---|---|---|---|
| 2 MS/s | 88 % | 100 % | 19.2 | 19.2 |
| 10 MS/s | 44 % | 100 % | 16.8 | 19.2 |
| 20 MS/s | 19 % | 79 % | 15.6 | 19.5 |

A first version of the live thread was *worse* than before (12 % at 10 MS/s): both spectra competed for the processor. The Welch
spectrum is now computed in single precision (35 → 10 ms per 262 144 samples, equal to SciPy's within 0.001 dB), for the display too, and on
four threads for detection. What is skipped is counted (`coverage` in the detection messages). CPU at 20 MS/s: 1.0 → 1.8 cores.

**Tracked signals after 60 frames of playback:**

| Recording | Before | Now |
|---|---|---|
| synthetic scene | 3 | 3 (same, SNR within 0.1 dB) |
| FM, 10 MS/s | 31 | 32: 30 in common (SNR within 1.8 dB), 1 lost (94.892 MHz), 2 gained (99.302 and 102.700 MHz) |
| Wi-Fi channel 7, 20 MS/s | 50 fragments | **1 signal** |

The Wi-Fi signal was breaking up because the detector saw only a quarter of each packet sequence.

**Limits.** Blocks with more than 0.01 % clipped samples still give no detections (as before), but are now counted and located.
Detection resolution is fixed (fs / 2048: 9.8 kHz bins at 20 MS/s) and no longer follows a finer display FFT; use `--nfft` in the CLI.
With a display FFT other than 2048, the top of a wide signal's box can sit a few dB off the drawn trace.

## 2. and 7. Separate outcomes, separate evidence

**Before.** One word, `modulation.status`, answered every question. Three different situations shared an answer:

| Situation | Old answer | New answer (`outcome`) |
|---|---|---|
| The classifier crashed | "Unknown" | processing *partial* (which step, which error), classification *failed*, presence *present* |
| Model not sure | "Unknown" | classification *none*, uncertainty *unresolved*, reason `low_score` / `windows_disagree` / `few_windows` / `unlike_training` |
| Signal measured, but no usable window | "Noise" | presence *present*, classification *none*, reason `no_usable_window` |
| Capture refused (LO in the channel, too wide) | "Unknown" | classification *not_attempted*, reason `lo_in_channel` / `out_of_spec` |
| Nothing found | no decision | presence *not_detected* (none above the sensitivity, not proof of absence) |
| Capture or measurement failed | plain error | the same error text, plus presence *undetermined* and the failed step |

`outcome.evidence` has three blocks that are never combined into one score:

- **ml:** mean probability per class, p̄_c = (1/W) Σ_w p_c(w); window agreement, the share of windows whose own best class is the winner;
  and every window with its time, SNR, probabilities and whether it contains clipping or a gap. Mean and agreement differ on purpose:
  windows at 0.55 / 0.45 can agree 100 % with a mean of only 0.55.
- **distance:** section 4. **verification:** section 5.

`classification.model_label` keeps what the model alone said when a check decides.

## 3. Preprocessing

One function, `preprocess.cut`, now makes all three channel cuts, each described by a named specification. Tests compare it
with the old code, kept verbatim: identical bit for bit.

| | inspector-v1 | classifier-v1 | dataset-v1 |
|---|---|---|---|
| Use | measuring | model input | examples from recordings |
| Channel width | 3 × selected width | 4 × occupied bandwidth | 4 × labelled or measured width |
| Edges | outer 10 % on each side tapered | flat | flat |
| Receiver lines | kept | replaced by noise | kept |
| DC removed first | yes | yes | no |

**Why the taper matters to the model.** The features take the noise floor from the quietest bins. A tapered edge has bins far
below the true noise N₀, so the estimate falls and SNR = P / N₀ rises with nothing changed in the signal. The synthetic training
windows have a floor that is flat to the edges.

**Experiment** (35 real signals that fit the model, frozen model, one change at a time; `python -m tayf ml-preprocess-eval`):

| Variant | Right | Decisions changed | Median largest Δp | Worst Δp | Window SNR shift |
|---|---|---|---|---|---|
| classifier-v1 (reference) | 31 | – | – | – | – |
| dataset-v1 | 31 | 0 | 0.0002 | 0.027 | −0.02 dB |
| lines not replaced | 31 | 0 | 0 | 0.0015 | 0 |
| DC not removed | 31 | 0 | 0.00002 | 0.0007 | 0 |
| stored as float16, unit RMS | 31 | 0 | 0 | 0.0007 | 0 |
| 4 × *selected* width | 27 | 5 (all FM) | 0.004 | 0.97 | +1.6 dB |
| inspector-v1 (tapered) | **1** | 31 | 0.56 | 0.89 | **+19.6 dB** |

The classifier and dataset cuts are interchangeable. The Inspector's channel must never be given to the model. Choosing the
width from the selection lets neighbouring FM stations in. **No variant was adopted.** Saved captures hold the Inspector's tapered
channel, so re-classifying one of those files is not equivalent to the original classification. Every inspection now records the cuts it used (`preprocessing`).

## 4. Two distances

With d_c(w) = Mahalanobis distance of window w to class c, divided by the 95th percentile of the class's own training windows:

- **absolute** = median over w of d_c. 1.0 is that percentile by construction. "Does it look like the training data?"
- **relative** = median over w of d_c / min over c′≠c of d_c′. "Is it clearly nearer this class than another?"

Both are reported, with the distance to every class. Only the relative one decides, with its old limits.
They are independent: a signal far from everything can still be clearly nearest to one class.

On the 44 real signals the distance applies to 35. **All 35 lie outside the absolute range** (1.06 to 2.49; key fob median 1.23, FM 1.50,
BLE 2.20), including every correct answer. That is the synthetic-to-real gap, now visible in each result as the caution `outside_training_range`.
It is also why the absolute distance is reported and not used: at 1.0 it would withdraw every correct answer.

## 5. Evidence in frequency and time

**Before.** A pass meant "somewhere in the analysed band, some time in the capture". **Now** each check that finds something says where:

| Check | Time | Frequency |
|---|---|---|
| OFDM prefix | 1 ms blocks with \|Σ y[n+L] y*[n]\| / Σ\|y\|² ≥ max(0.01, 5 / √(B·T)); chance gives about 1 / √(B·T) | the same test in 8 sub-bands |
| DSSS Barker | 0.5 ms blocks with the code | Δf = angle(matched peak of y[n] y*[n−chip]) / 2π · 11 MHz. The data bit multiplies both chips and cancels. |
| BLE decode | start and length of every packet with a valid CRC | middle of the two FSK levels, also per device |

The evidence E is then compared with the selected signal's activity A: \|E∩A\| / \|A\| (how much of the signal it explains),
\|E∩A\| / \|E\| (how much of it falls while the signal is on), and the overlap of the bands. The result is stated; it changes no decision.
A pass that lies elsewhere gives the caution `evidence_elsewhere`.

Accuracy on synthetic signals: Barker carrier within 0.12 kHz at offsets up to 1.5 MHz and 125.0 ms found of 125 ms sent; BLE packet edges within
12 µs, carrier within 15 kHz. One crashing check no longer cancels the others.

**Real recordings.** All 10 passes (6 OFDM, 2 DSSS, 2 BLE) lie in the selected signal's band and time, so every verified answer holds. New information from the same data:

- One BLE selection is explained only to 1.3 % of its on-time by decoded BLE packets (the other to 17 %): the rest of the activity there is something else, or undecoded.
- In one OFDM recording the 802.11b packets that are "also present" fall at other times than the selected signal, 4.2 MHz away: another transmitter.
- The prefix explains 76 to 100 % of the OFDM signals' on-time, the Barker code 84 and 95 % of the DSSS signals'.

**Limits.** The prefix is located to 1 ms, the code to 0.5 ms, so short packets are covered generously. The Barker carrier is unambiguous within ±5.5 MHz.
Overlap in band and time is strong support, not proof: two transmitters can overlap in both.

## 6. Acquisition quality

**Before.** Lost samples were a counter without a position, and clipping a display readout; neither reached the result or the saved file.

**Now** every block of samples carries both. Clipping: |I| or |Q| ≥ 127/128, counted on the raw samples before DC removal (which would move full scale),
located in 1 ms slots. Lost samples: position in the stream; the number lost is "unknown" when the driver does not say. Why position matters: losing d samples
makes a carrier at offset f jump by 2π f d / fs, a false burst edge at that point.

- States: *good*, *degraded* (a gap, or > 0.1 % clipped), *unknown*. Old recordings are *unknown*: they never stored losses, and that is not the same as none.
- Live recordings store `tayf:discontinuities`; also samples dropped by a slow disk. Positions of retunes after such a drop are now correct (they were late by the dropped amount).
- Saved captures keep the record of the capture they came from (a filtered channel cannot show clipping any more).
- Nothing is excluded from the vote because of it; the affected windows are marked.

## Before and after on the 44 real signals

`data/ml/inspector_eval/arch1` against `step4` (the baseline):

- **Every old field is identical for all 44 signals** (status, decision, score, agreement, window counts, distance, checks), and the 756 synthetic rows too.
- Known classes 31/35 right, 1 family, 3 unanswered, 0 wrong; OFDM and DSSS 8/8 verified.
- Inspection time: 42.9 → 42.7 s median at 20 MS/s, 5.8 → 6.4 s at 10 MS/s (timings vary with the PC's load; other tests ran during part of this run).

What the new block says about the four known signals without a class: 95.3 and 99.9 MHz `low_score` (the second still gets "FM family"), 97.9 MHz twice
`unlike_training`. The 8 Wi-Fi signals: the model was never applied (`out_of_spec`), the checks decided. 5 recordings hold clipped samples, at most 0.048 %.
All 44 have acquisition state *unknown*, because they were recorded before losses were stored.

## Not verified

- No HackRF was connected: live detection and the marking of lost samples were tested with the simulated and stand-in radios only.
- The dashboard does not show the new information yet (no redesign was wanted). It was checked in the browser with a synthetic recording: boxes and tracks as before, no errors.

## Reproduce

```
python -m tayf ml-inspector-eval --name arch1        # then: --compare step4 arch1
python -m tayf ml-preprocess-eval
python -m tayf detect <recording>.sigmf-meta
pytest tests/test_arch_detection.py tests/test_arch_preprocess.py tests/test_arch_outcome.py
```

The code before the corrections is commit `61820ac`; its evaluation is `data/ml/inspector_eval/step4`.
