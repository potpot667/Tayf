# 15 · The new recording day (28 December 2026): blind test, and what it led to

Folder `data/sessions/28-12-2026-home`, 17 recordings. **Sections 1 and 2 were written before the new model saw any of these files.** (The user had inspected some signals in the app, so the app's own answers on a few of them were known: the walkie-talkie "Unknown", FM, key fob, Bluetooth and LTE fine.)

## 1 · What the signals are, proven without any classifier

| Signal | Proof | Count |
|---|---|---|
| FM broadcast | own 19 kHz stereo pilot (`detector_eval.fm_pilots`) | 59 sightings, about 40 stations |
| **GSM (GMSK)**, 931.2-937.4 MHz | squaring the signal leaves two lines exactly 270.833 kHz apart (GSM's symbol rate), all with the same tuning error of +0.7 to +1.3 kHz | 19 carriers |
| Narrow FM, Icom IC-V80 at 145.525 MHz | silence = a bare carrier, tone = sidebands at 1 kHz steps, own licensed radio | 4 (tone, speech 1, speech 2, short); "silence" is judged apart |
| Key fob | own remote, 314.35 MHz | 1 |
| Bluetooth LE | packets decoded with a valid checksum | ESP32 and laptop |
| Noise | 50 Ohm load | 2 recordings x 2 places x 2 widths |
| LTE, 806.7-820.2 MHz | cyclic prefix of 66.7 us, 186 sigma | 1, for the OFDM check |
| 3G (UMTS), 925-929.7 MHz | 5 MHz channel, no cyclic prefix, no GSM lines | 1, unsupported: must not get a name |

The recording named "gsm maybe" was opened on the 3G block. The real GSM carriers are in the same file, 8 MHz higher.

## 2 · Rules, written before scoring

- **Versions:** V0 (the app), V1 (realistic FM only) and the frozen candidate `data/ml/candidate_v1`. Three seeds each; the answer is what at least two seeds say. Once.
- **Path:** Inspector -> cut -> up to 32 windows -> model -> vote -> checks, each version with its own settings. FM and GSM are asked with a width of 200 kHz, narrow FM 25 kHz, key fob 100 kHz, Bluetooth 1.5 MHz.
- **Stretch:** FM and GSM one second, narrow FM four seconds inside the transmission, key fob two seconds around the strongest press (the whole 20 MS/s file does not fit in memory; changed before scoring), Bluetooth two seconds holding decoded packets.
- **Left out for every version** (added before any model ran): FM sightings more than 0.45 x the sample rate from the radio's centre, because the app refuses to inspect there.
- **Score:** exact name = right; right family = family; Unknown = unknown; any other name = wrong (GFSK for GMSK counts as wrong, noted apart).
- **The candidate wins** if (1) more signals are right than with V0, (2) no more wrong names than with V0, (3) key fob, Bluetooth and noise lose nothing against V0. Classes are also shown one by one: FM has most of the signals and would hide the others.
- After this test the files are known. Changes made because of them need another day to be proven.

---
*Everything below was written after scoring.*

## 3 · Blind result (models alone, without the new checks)

87 signals (3G and the silent carrier are judged apart).

| | right | right family | Unknown | wrong name | wrong family |
|---|---|---|---|---|---|
| V0 (the app) | 24 | 10 | 46 | 6 | 1 |
| V1 | 49 | 1 | 32 | 5 | 0 |
| Candidate | **54** | 5 | 20 | **7** | 1 |

| Right names | WBFM (53) | GMSK (19) | NBFM (4) | OOK (1) | GFSK (2) | Noise (8) |
|---|---|---|---|---|---|---|
| V0 | 13 | 0 | 0 | 1 | 2 | 8 |
| V1 | 38 | 0 | 0 | 1 | 2 | 8 |
| Candidate | 42 | 1 | 0 | 1 | 2 | 8 |

**Verdict by section 2: the candidate is not adopted.** Rules 1 and 3 pass; rule 2 fails (7 wrong names, V0 has 6). It calls all four walkie-talkie recordings AM (V0: Unknown) and three GSM carriers OFDM (V0: five).

## 4 · Why the app failed

- **"GSM" was 3G.** The block opened (925-929.7 MHz) is a 5 MHz wide 3G carrier. Its channel at 4 x the width holds the radio's own centre, so the model refuses ("contains the LO (HackRF DC spike)"). Real GSM is in the same file, from 931 MHz up.
- **Real GSM** fails too: the model learned GMSK from clean simulated signals. Real carriers have echoes, and neighbours every 200 kHz.
- **Walkie-talkie:** with normal speech the swing was small: 98-99 % of the power stays in the carrier. The 99 % bandwidth is then about 60 Hz, and the model sees a thin line instead of a voice channel. Quiet AM has the same spectrum, which is why the candidate says AM.
- **Time:** 3G at 20 MS/s took 48 s: long FFTs repeated, burst searches done twice, one core.

## 5 · Four new independent checks (`tayf/dsp/fingerprints.py`)

When the voice check settles it, the Inspector's "AM-like" hint is taken away (it sees only the carrier).
They work like the existing ones (cyclic prefix, Barker, Bluetooth decode): a pass proves the signal and outranks the model, a miss changes nothing. The model, the vote, the distance check and all their limits are unchanged. Off switch: `classify.USE_FINGERPRINTS = False`.

| Check | What it looks for | Limit |
|---|---|---|
| Voice on a carrier | The sidebands' angle to the carrier. In phase they change its strength (AM), at 90 degrees its phase (FM). Neither: an unmodulated carrier | 10 dB between the two, noise removed; not if keyed on and off |
| GSM symbol rate | The signal squared has two lines exactly 270.833 kHz apart, both standing out. GSM bands and 200 kHz raster only | 20 x the surroundings |
| 3G chip rate | A line at 3.84 MHz in the squared strength | 30 x |
| FM stereo pilot | The 19 kHz line in the demodulated signal | 20 dB |

**False alarms: none** in the final version, on the 98 older real signals (28 key fobs: none is voice), 1740 GNU Radio and TorchSig signals (GSM check tried as if they were in the GSM band: highest 18.7), and 262 empty channels (highest 13.6; the GSM recording itself gives 24 carriers).
Two faults were found and fixed on the simulated signals: over-modulated AM and on/off keying were first called narrow FM.

**The app's own path, 1 s of signal as the Inspect button takes:**

| | before | after |
|---|---|---|
| WBFM, 53 stations with a pilot | 13 right | 49 right, 4 no signal |
| GSM, 19 carriers | 0 | 14 right, 2 OFDM (wrong), 2 Unknown, 1 no signal |
| Walkie-talkie, 26 moments x 2 widths | 0 | 50 narrow FM, 2 "Unmodulated carrier" (one quiet moment) |
| Walkie-talkie, nothing said, 8 x 2 | Unknown | 16 "Unmodulated carrier" |
| 3G | refused | WCDMA (3G) |
| Noise, key fob | right | right |
| Older recordings: WBFM, 58 | 19 | 57 |

With the checks on, V0 and the candidate are equal on this day (74 of 87 right each; wrong names 2 and 1).

**How far to trust this.** The checks were built on this day's files, so another day has to confirm them. For FM and GSM the check looks for the same thing that proved the signals in section 1: those two rows show that it also works on 1 s in the app, not an independent accuracy. The walkie-talkie row is independent (your own radio).

**Still open:** FM stations without a pilot (mono, e.g. 100.5 MHz here) depend on the model, and V0 often says Unknown; weak or short GSM stays with the model; no real AM recorded, so AM is proven on simulated signals only.

## 6 · Faster inspection, same results (`tayf/dsp/fast.py`)

What changed: single precision, elementwise work on all cores, one long FFT serving both burst searches, lists of runs instead of a label for every sample, no repeated averaging, the picture's columns computed only where they are drawn, all checks at the same time as the model.
A long FFT split over all cores was tried and dropped: not faster.

| Whole Inspect button | before | after |
|---|---|---|
| 3G block at 20 MS/s (the one you opened) | 48.4 s, refused | **15.0 s**, WCDMA (3G) |
| LTE | 45.9 s | **15.7 s** |
| Bluetooth | 27.8 s | **10.5 s** (same 54 packets decoded) |
| GSM | 4.0-5.5 s | 3.6-4.8 s |
| Key fob | 3.7 s | 3.1 s |
| FM | 2.7 s | 2.1 s |
| Walkie-talkie | 0.5 s | 0.4 s |

Inspector and classifier alone, 16 real signals: **253 -> 85 s**. All measured values, notes and hints are the same (to 0.1 %) in all 16.

The 44 older labelled signals through the app: 2065 -> 413 s; three FM stations go from Unknown / FM family to WBFM, no other answer, score or window count changes.

## 7 · Live test, 29 December: mono FM stations

**Seen live:** ordinary stations were named; 88.7 and 98.5 MHz came out Unknown (8 inspections).
**Why:** they send no 19 kHz stereo pilot (-2 to 5 dB; the named stations have 44-56 dB), so the pilot check cannot prove them. The model is then alone, and talk with pauses shrinks to a bare carrier between words, which looks like AM to it. Three of the eight were refused because the radio's centre was inside the channel.

**New check: undo the FM** (`fingerprints.fm_undo`). The instantaneous frequency below 15 kHz is the audio. Turning the signal back by it leaves one thin line only when the signal changes no faster than audio.

| Share of the power in one line | before | after |
|---|---|---|
| 88.7 MHz (4 inspections) | 1-4 % | 88-93 % |
| 98.5 MHz (4) | 12-35 % | 94-96 % |
| 100.5 MHz, 28 December (3 moments) | 1-2 % | 99 % |
| Noise, empty channels, GSM, 3G, Bluetooth | 0-43 % | 1-40 % |
| Key fob, 29 presses | 43 % (median) | up to 59 % |

**Pass:** at least 70 % after, at most 60 % before, swing of 5 kHz or more, steady strength, and only in the FM broadcast band (87.5-108 MHz). The band limit is needed: slow digital signals (2-FSK, LoRa chirps) also collapse, 23 of 394 simulated ones as wide as a station pass.

**Result:** all 8 go from Unknown to WBFM, "FM broadcast (no stereo pilot: mono)"; the stereo ones do not change. No false pass on real signals. By itself it proves about 80 % of the stereo stations too, so it is a second proof, not a replacement for the pilot. The limits were set on these same recordings; 100.5 MHz was looked at only afterwards.
In the FM band the voice check no longer says "two-way radio" for a station in a quiet moment.
