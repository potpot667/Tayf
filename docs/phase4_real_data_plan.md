# Tayf Phase 4: real-data recording plan

**Status:** plan only. Nothing is recorded or trained until it is reviewed (2026-11-12).
**Goal:** a *small* set of real recordings whose labels we can trust and repeat. They will test the synthetic-trained classifier *unchanged* (step 7) before any retraining.

**Principle: a label is only as good as its proof.** Every recording gets:
- a **source-off twin**, showing the signal disappears when the source stops;
- a **settings note**, recording what the transmitter was configured to send;
- an **Inspector check**, confirming the measured bandwidth and timing match that configuration.

If any of the three disagree, the recording is not labelled.

---

## 0 · What you need

| Item | Use |
|---|---|
| HackRF One + Tayf (`python -m tayf serve`) | receive and record (never transmit) |
| 5 dBi magnetic whip (40–860 MHz) | FM, airband, 315/433 MHz key fob, 446 MHz walkie-talkies |
| 8 dBi rubber duck (2.4 / 5 GHz) | ESP32-C5 Wi-Fi, BLE, 802.15.4 |
| 50 Ω SMA load | noise-only recordings (the receiver's own noise) |
| ESP32-C5 dev board + USB cable | controlled Wi-Fi, BLE and 802.15.4 transmitter |
| key fob | real OOK (already verified: 314.35 MHz, OOK, observation #51) |
| walkie-talkies (type to be confirmed) | NBFM, possibly a digital mode (see §5.4) |
| tape measure, notebook or the session sheet (§6.2) | distance and labels |

**Antenna choice (receive only):**

| Band | Antenna | Why |
|---|---|---|
| FM 87.5–108 MHz | whip (#4) | rated 40–860 MHz. Telescopic at ~0.75 m (λ/4) also works |
| Airband 118–137 MHz | whip (#4) | same |
| Key fob 314–316 / 433.92 MHz | whip (#4) | verified on 2026-11-12 (41 dB SNR) |
| PMR446 446.0–446.2 MHz | whip (#4) | inside its range |
| 2.4 GHz (Wi-Fi, BLE, 802.15.4) | rubber duck (#5) | the only antenna rated for 2.4 GHz |
| 5 GHz (Wi-Fi) | rubber duck (#5) | rated 5/5.8 GHz |
| noise-only | 50 Ω load | no outside signal at all |

Leave the 20 dB LNA out. All test sources are strong and close, so it would only add overload risk.

## 1 · Where to record

1. **Quiet indoor room ("lab")**, away from the router: for the ESP32 tests. A bigger distance to other Wi-Fi/BLE devices means fewer foreign packets in the channel. If possible, **switch off the home router's 2.4 GHz radio** for the 2.4 GHz sessions, or pick an ESP32 channel the router does not use (Tayf's Scan shows which channels are busy).
2. **Normal environment** (living room, router on, phones around): a second session for the same ESP32 tests. This is the realistic case, and it gives an independent session for testing.
3. **By a window or on a balcony**: for FM, airband and the walkie-talkies. Outdoor-facing positions give stronger broadcast and airband signals.

**Placement:**
- ESP32 at **1–3 m** from the rubber duck, both antennas vertical.
- Do not touch the cables during a recording.
- Write the distance down. Use a second distance (e.g. 5 m or another room) in another session for a lower SNR.

**Source-on / source-off:** every source recording is paired with an identical recording with the source **off**: same frequency, gains, place, within a minute. It proves which energy belongs to the source. It also gives real "Noise" or "background" examples for free.

## 2 · Tayf settings (all sources)

| Setting | Rule |
|---|---|
| Mode | **Live**, then **Record** (raw ci8 SigMF, already built) |
| Offset tuning | on (Tayf default): keeps the DC spike away from the signal |
| DC removal | on for display; recordings stay raw (Tayf default) |
| Gain | run **Receiver Check** at the source's frequency with the source **on**; apply its suggestion; then confirm **clip = 0 %** and **ADC level between −30 and −12 dBFS** while the source transmits. Close sources: start from LNA 24 / VGA 10 (as for the router on 2026-11-12) |
| AGC | **off** during recordings (a gain change in the middle splits the recording and changes the noise level) |
| Amp | off |
| Sample rate | see per-source tables; ≥ 8 MS/s where possible (below 8 MS/s the span edges alias, notebook 02) |
| Duration | 10–20 s per recording (bursty sources: until ≥ 50 bursts) |
| Spurs | avoid putting the signal on a known HackRF spur: 14, 40, 80, 120, 160, 200, 2200 MHz, probably 2440 MHz; at 5 GHz they depend on the LO, so check with the source off |

**Burst capture (key fob, walkie-talkie, BLE):** use Inspector → **Wait for a burst**:
- width = the signal's expected width × 2;
- threshold 10 dB;
- pre-trigger 50 ms;
- post-trigger 300 ms (key fob) or 3 s (voice).

The captured I/Q goes to "This session"; press **☆ Save observation** for the good ones.

## 3 · ESP32-C5 (controlled transmitter)

**Radio modes** (Espressif datasheet):
- 2.4 **and** 5 GHz Wi-Fi 6 (802.11ax), backward compatible with 802.11a/b/g/n/ac;
- Bluetooth LE;
- IEEE 802.15.4 (Thread/Zigbee).

Use **ESP-IDF v5.5.2 or newer** (the first release with official ESP32-C5 support). The firmware is in `firmware/esp32c5/`. **It has not been compiled yet:** ESP-IDF is not installed on the Tayf PC. The first-run checks below confirm it.

### 3.0 ESP-IDF setup (once)
1. Install ESP-IDF with the Windows installer (Espressif "ESP-IDF Tools Installer", v5.5.2 or later). It adds an "ESP-IDF PowerShell" shortcut.
2. Open it, then:
```bash
cd C:\Users\USER\Desktop\Ali\Projects\Tayf\firmware\esp32c5\wifi_tx
idf.py set-target esp32c5
idf.py build flash monitor
```
Find the COM port in Device Manager; add `-p COM5` if needed. Leave the monitor with `Ctrl+]`.

### 3.1 Wi-Fi: `firmware/esp32c5/wifi_tx`
It sends identical frames on one fixed channel, at a fixed rate, length and interval. They are vendor action frames from a made-up local address, so they join no network.

Edit the `#define`s at the top of `main.c`:

| Test | `TAYF_BAND_5GHZ` | `TAYF_CHANNEL` | `TAYF_MODE` | Label | Expected on Tayf |
|---|---|---|---|---|---|
| W1 | 0 | 6 (2437 MHz) | 1 | **OFDM** | flat top, steep edges, **~16.6 MHz** wide; packets ~1.4 ms (1000 bytes at 6 Mb/s) every ~5 ms |
| W2 | 0 | 6 | 0 | *DSSS 802.11b*: **not one of our 12 classes**, a held-out "Unknown" test | rounded hump, main lobe ~22 MHz (11 Mchip/s, no flat top); packets ~8.5 ms at 1 Mb/s. **Set `TAYF_INTERVAL_MS` to 20** (otherwise frames queue up and get refused) |
| W3 | 1 | 36 (5180 MHz) | (1) | **OFDM** | as W1, at 5 GHz; check spurs with the source off first |

Tayf settings:
- **20 MS/s**, LO = channel centre + offset (Tayf does this);
- rubber duck, ESP32 at 1–3 m;
- LNA 24 / VGA 10 as the starting point, then Receiver Check.

**First-run checks (before any labelling):**
- [ ] the monitor prints `rate config OK`. If it prints FAILED, the driver chose its own rate (a known C5 issue), so the spectrum decides the label;
- [ ] the monitor prints `frames sent` growing, `refused` ≈ 0;
- [ ] Tayf shows packets at the expected centre (2437 / 5180 MHz) and **they stop when the ESP32 is unplugged**;
- [ ] the Inspector's OBW, packet length and gap match the table, within ~10 %. W1/W3 should read "noise-like wideband (OFDM-like)".

### 3.2 BLE: `firmware/esp32c5/ble_adv`
Non-connectable advertising, name "TAYF-BLE", on **one** advertising channel. The channel map is 0x01 = ch 37 = **2402 MHz**; 0x02 = 2426 MHz; 0x04 = 2480 MHz. The interval is 20 ms (+0–10 ms random, set by the BLE standard).

| Test | Label | Expected on Tayf |
|---|---|---|
| B1 (ch 37) | **GFSK** (1 Mb/s, BT 0.5, h ≈ 0.5) | ~1–1.5 MHz wide bursts of **~0.3 ms** every 20–30 ms; Inspector: constant envelope, two frequency levels near ±250 kHz (FSK hint likely) |

Tayf settings:
- **10 MS/s**, rubber duck;
- Wait for a burst: width 2 MHz, threshold 10 dB, pre 1 ms, post 5 ms.

Extra check: a phone BLE scanner app shows "TAYF-BLE".

Other BLE devices also advertise on 2402 MHz. Only bursts whose timing follows the 20–30 ms rhythm, and that **stop when the ESP32 is off**, are labelled.

### 3.3 IEEE 802.15.4 (held-out test, not a training class)
Use the ESP-IDF example `examples/ieee802154/ieee802154_cli`:

```bash
cd %IDF_PATH%\examples\ieee802154\ieee802154_cli
idf.py set-target esp32c5
idf.py build flash monitor
```

In its console:
1. Type `help`. Command names differ between ESP-IDF versions.
2. Set channel **26 (2480 MHz)** or 25 (2475 MHz). These sit above Wi-Fi channels 1–11. Channel k is at 2405 + 5 (k − 11) MHz.
3. Send frames repeatedly.

**Label:** `OQPSK-HS` (offset QPSK with half-sine chips, 2 Mchip/s, ~2–3 MHz wide). It is *not* one of the 12 classes. Physically it equals MSK, so the classifier may say GMSK/2FSK. Step 7 uses it to test the **Unknown** threshold and to see where an unseen class lands.

## 4 · Other sources

### 4.1 FM broadcast (WBFM): receive
- Whip by the window, **2 MS/s** (or 10 MS/s to get several stations per recording), LNA 24 / VGA 30, Receiver Check.
- **Stations:** 3–5 strong ones from the list seen so far (97.1, 98.9, 99.9, 101.7, 94.7 MHz…), plus 2 weak ones (SNR 10–20 dB). 20 s each.
- **Label:** WBFM. Note it may also carry stereo/RDS subcarriers; the class stays WBFM.
- **Expected:** OBW 110–200 kHz, continuous, constant envelope, no FSK hint (fixed today).
- **Session 2:** another day, or another place in the house.

### 4.2 Airband (AM): receive
- Whip, 118–137 MHz. **10 MS/s** covers 118–128 or 127–137 in one view. Gains from the Receiver Check (LNA 24–32 found before).
- **Continuous AM:** look for a carrier that is always on, e.g. an ATIS/VOLMET broadcast (Scan 118–137 MHz). Record 20 s.
- **Bursty AM (ATC voice):** Wait for a burst, width 10 kHz, post 3 s; 10–20 transmissions.
- **Label:** AM (8.33/25 kHz channels).
- **Note:** we use these signals only for modulation measurements. Do not keep or share the audio content; aeronautical communications may be private by law.
- **Expected:** carrier fraction ≥ 25 %, AM hint, OBW a few kHz.

### 4.3 Key fob (OOK): receive only, never replay
- Whip, LO 315.4 MHz, 10 MS/s, LNA 32 / VGA 20.
- Wait for a burst: 314.44 MHz, width 400 kHz, threshold 10 dB, pre 50 ms, post 300 ms (the settings that worked on 2026-11-12).
- 20 presses in session 1 (one press per capture), 20 at another distance or place in session 2.
- **Label:** OOK (verified: one carrier, carrier 89 %, pulses 0.77 ms every 1.415 ms).

### 4.4 Walkie-talkies: first identify the type, then decide

| If they are… | Frequencies | Modulation | Transmitting |
|---|---|---|---|
| **PMR446 analog** | 446.00625–446.19375 MHz, 16 channels, 12.5 kHz | **NBFM** (≈ 2.5 kHz deviation), CTCSS tones | licence-free in Europe. **Lebanon: not confirmed.** TRA (tra.gov.lb) requires type approval for radio equipment; check the device is approved / sold legally in Lebanon before transmitting |
| **PMR446 digital (dPMR / DMR tier 1)** | 446.1–446.2 MHz | 4FSK (not a class yet) | same as above; a good "Unknown" test |
| **FRS/GMRS (US models)** | 462/467 MHz | NBFM | not a Lebanese/Region 1 allocation: **receive only, do not transmit** |
| **Dual-band amateur radios (e.g. UV-5R type)** | 136–174 / 400–520 MHz | NBFM | transmitting needs an amateur licence: **do not transmit** |

**If transmitting is allowed (PMR446, type-approved):**
- lowest power;
- the two radios ~2 m apart; record radio A pressing push-to-talk;
- short tests (5–10 s of speech or a whistle), 10–20 key-ups per session;
- channel 1 (446.00625 MHz);
- check the channel is free first: listen for 30 s, and stop if someone else uses it.

Tayf settings:
- whip, LO around 446.1 MHz, **2 MS/s**, Receiver Check;
- Wait for a burst: width 25 kHz, threshold 10 dB, pre 100 ms, post 3 s.

**Label:** NBFM (bursty; this is exactly the case the airtime test in notebook 05 §6b was about). **Expected:** OBW 8–11 kHz, constant envelope, a CTCSS tone line in the inst. frequency, no FSK hint.

**If not allowed or not sure: receive only.** Record PMR446 traffic you happen to hear (§4.2 style), for modulation measurement only.

### 4.5 Noise only
Per band you use (100, 125, 315, 446, 2440, 5180 MHz) and per sample rate:
- [ ] **50 Ω load**, the same gains as the source recordings, 10 s: the receiver's own noise;
- [ ] **antenna on, empty spectrum** (a quiet part of the band, chosen on the Scan), 10 s;
- [ ] the **source-off twins** from §3–4.

**Label:** Noise. The spur lines inside (HackRF carriers) are real-world noise and are kept, flagged in the metadata.

## 5 · How many, and how to split

Reliable labels beat volume.
- **Session:** one day × place × setup. Everything in one session shares conditions, like one synthetic "group".
- **Per class:** at least **3 sessions** (ideally on different days or places), each with **5–10 recordings**, each giving **≤ 50 snippets** (4096 samples at 3–8× the OBW, cut by the Inspector's channelizer). That is ~150–300 snippets per session and ~500–1000 per class.
- **Split by session, never by snippet.** With 3 sessions, use **leave-one-session-out**: train or fit on 2, test on the third, 3 times. For step 7 (no retraining) every real snippet is test data.

| Class | Source | Sessions | Recordings / session |
|---|---|---|---|
| WBFM | FM stations | 3 | 5 (different stations) |
| AM | airband continuous + bursty | 3 | 5 |
| OOK | key fob | 3 | 10 captures (one press each) |
| OFDM | ESP32 W1/W3 (+ own router traffic as an extra) | 3 | 6 (2.4 and 5 GHz, 2 distances) |
| GFSK | ESP32 BLE B1 | 3 | 5 |
| NBFM | walkie-talkie (if allowed) | 2–3 | 10 key-ups |
| Noise | 50 Ω + empty + source-off | every session | 2–4 |
| *held out* | DSSS (W2), OQPSK (802.15.4), dPMR | 1–2 | 5 |

Not available as real signals (synthetic only, as decided in D3): BPSK, QPSK, 16QAM, GMSK, 2FSK.

## 6 · Labels and metadata

### 6.1 SigMF
Tayf recordings already are SigMF: raw ci8 data plus `.sigmf-meta` with frequency, rate, gains and antenna per segment. Each saved observation is also SigMF (cf32 channel I/Q). Labels go in as an **annotation** over the labelled time span. Add a `tayf:` block for the experiment:

```json
"annotations": [{
  "core:sample_start": 0, "core:sample_count": 200000000,
  "core:freq_lower_edge": 2428700000, "core:freq_upper_edge": 2445300000,
  "core:label": "OFDM",
  "tayf:family": "Wi-Fi OFDM",
  "tayf:source_device": "ESP32-C5 #1, firmware wifi_tx W1 (ch 6, 6 Mb/s, 1000 B every 5 ms)",
  "tayf:session": "14-11-2026-lab-duck-desk",
  "tayf:condition": "source on",
  "tayf:twin": "live_20261114_101530_2437000kHz",
  "tayf:distance_m": 2.0,
  "tayf:label_evidence": ["source-off twin empty", "OBW 16.5 MHz (expected 16.6)", "packets 1.41 ms (expected 1.4)"],
  "tayf:quality": "good"
}]
```

A small labelling helper (step 6, after review) will add this from the session sheet, so the JSON is never hand-edited.

### 6.2 Session sheet
One row per recording. Keep it as `data/real/sessions.csv`, or on paper and typed in later:

```
session, recording, class, source, config, frequency_mhz, fs_msps, antenna, distance_m, lna, vga, condition(on/off), twin, notes
14-11-2026-lab-duck-desk, live_20261114_101530_2437000kHz, OFDM, ESP32 W1, ch6 6M 1000B/5ms, 2437, 20, rubber duck, 2.0, 24, 10, on, live_..._101610_..., router 2.4 off
```

### 6.3 Quality checks (a recording is used only if all pass)
- [ ] clipping 0 % (health readout) and no "Possible overload" status during the source;
- [ ] ADC level −30 to −12 dBFS while the source is on;
- [ ] 0 overflows and 0 lost samples (shown when recording stops);
- [ ] source-off twin: the signal is gone (Inspector "no reliable signal" at the same frequency and width);
- [ ] Inspector measurements match the configuration (table in each section);
- [ ] no "other signals share this channel" note (else the snippet is not cut from that span);
- [ ] SNR ≥ 10 dB for the main set; weaker recordings are kept separately as a "low SNR" set.

## 7 · How we will validate (step 7, after this plan is approved)

1. **Look first** (notebook 06, real data opened up): the same views as notebook 04 (I/Q, scatter, spectrum, spectrogram, envelope, inst. frequency) for each real class, next to a synthetic example at the same SNR.
2. **Features, real vs synthetic:** the real feature values overlaid on the synthetic distributions (notebook 05 §2 style). A real value outside the synthetic range points to a generator gap (for example the real ESP32 OFDM PAPR, the real BLE modulation index, or HackRF phase noise). Those gaps are fixed in the **generator**, not by tuning the model on test data.
3. **Unchanged model:** run the synthetic-trained forest **without airtime** (`CLASSIFIER_FEATURES`, as recommended) on all real snippets, then:
   - confusion matrix and per-class accuracy;
   - accuracy per session (is one session much worse?);
   - accuracy vs measured SNR;
   - confidence histogram.
4. **Unknown threshold:** choose it on the **synthetic validation set** (notebook 05: confidence ≥ 0.6 → 98 % of answers right, 25 % Unknown). Then check what it does on the real held-out classes: DSSS, OQPSK and dPMR should mostly become Unknown.
5. **Airtime check on real data:** the same comparison as notebook 05 §6b, on bursty NBFM (walkie-talkie) and continuous OFDM.
6. **Only then** decide whether to retrain: synthetic-only with an improved generator, or synthetic + part of the real data, always split by session.

---
*Sources consulted for radio facts:*
- Espressif ESP32-C5 datasheet (dual-band Wi-Fi 6, BLE, 802.15.4);
- ESP-IDF API notes on `esp_wifi_80211_tx` / `esp_wifi_config_80211_tx`, including a reported C5 SoftAP rate-config issue;
- Lebanon TRA Q&A on type approval.

PMR446 rules for Lebanon could not be confirmed online.
