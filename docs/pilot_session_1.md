# Pilot session 1: checklist

Small and reliable: **50 Ω noise, FM, key fob, ESP32-C5 BLE (+ Wi-Fi for the Inspector only)**. It takes about 1.5–2 hours. One session = one day + one place + one setup. Every recording below gets this session's ID.

**Before you start**
- [ ] Choose the session ID: `dd-mm-yyyy-place-note` (lowercase, words joined by `-`; the note is optional), e.g. `16-11-2026-home-whip-window`. The note says what is special about the setup: antenna and where it stands (`whip-window`, `duck-undertable`, `telescopic-balcony`). Use the same ID for everything recorded in one sitting with one setup; a new place or a changed antenna setup gets a new ID (`16-11-2026-livingroom-whip-floor`). Changing frequency, gain or the source distance does **not** (distance goes in `--distance`).
- [ ] Tayf running (`python -m tayf serve`); the home page shows the **real HackRF** (mode pill "live", **not** "live · simulated").
- [ ] Amp off, AGC off, LNA 20 dB inline amplifier **not** connected.
- [ ] A text file or paper for the recording names (Tayf names them `live_<UTC time>_<kHz>kHz`; the Record button shows the name when you stop).

**How a recording becomes a label** (after each experiment, in the Radioconda prompt, `conda activate tayf`, project folder):
```bash
python -m tayf ml-check data/recordings/<name>.sigmf-meta --f <Hz> --bw <Hz>
```
Read it:
- `signal_found` should be true for a source, false for noise;
- `clip_pct` 0;
- `adc_dbfs` −30…−12;
- `lo_in_channel` false.

Then:
```bash
python -m tayf ml-label data/recordings/<name>.sigmf-meta --label <CLASS> --session 16-11-2026-home-whip-window --f <Hz> --bw <Hz> --source "<what>" --config "<settings>" --twin data/recordings/<off-name>.sigmf-meta --distance 2
```
It prints the quality verdict and the reasons. **check** is fine to keep; the reason says why it is not counted as trusted. The label is written into the `.sigmf-meta` (SigMF annotation with `tayf:session`, source, condition, evidence) and into `data/real/labels.csv`.

**Not hardware-tested yet:**
- the ESP32-C5 firmware (never compiled; ESP-IDF ≥ 5.5.2 needed);
- `ml-label` on a fresh session's recordings (built and tested on existing captures only).

---

## E1 · 50 Ω noise (~15 min) → label `Noise`, condition `50 ohm load`
Antenna off, 50 Ω load on the HackRF's antenna port.

| # | Tayf frequency | Rate | LNA / VGA | Record | Label span (`--f`, `--bw`) |
|---|---|---|---|---|---|
| E1a | 98.0 MHz | 10 MS/s | 24 / 30 (FM setting) | 10 s | 97.0 MHz, 200 kHz |
| E1b | 315.0 MHz | 10 MS/s | 32 / 20 (fob setting) | 10 s | 314.35 MHz, 30 kHz |
| E1c | 2396 MHz | 20 MS/s | 24 / 10 (ESP32 setting) | 10 s | 2402 MHz, 1.5 MHz |
| E1d | 2437 MHz | 20 MS/s | 24 / 10 | 10 s | 2434 MHz, 1.5 MHz |

**Expect:**
- an ADC level well below −30 dBFS (noted, not a failure: noise alone is quiet);
- `signal_found` false.
- The HackRF's own carriers (14, 40, 80, 120, 160, 200, 2200 MHz, maybe 2440) are outside these spans. If one shows up, the Inspector says so and the verdict is `check`.

## E2 · FM broadcast (~20 min) → label `WBFM`
Whip on, near the window. **10 MS/s** (then the LO sits 1 MHz away from the tuned frequency: no DC spike in the station's channel).

1. Tayf frequency **98.0 MHz**, LNA 24 / VGA 30, then **Receiver Check** → Apply. Keep `clip 0 %`.
2. Record **20 s**: name → E2a. Stations in view: 94.7 … 101.7 MHz.
3. Retune to **101.0 MHz**, Receiver Check, record 20 s → E2b.
4. Label 3 strong stations per recording, plus 2 weak ones (Inspector SNR 10–20 dB), each `--bw 200000`. Pick them on the Signals list. **Skip stations within 0.5 MHz of the LO** (99.0 MHz in E2a, 102.0 MHz in E2b): their channel would contain the DC spike, and `ml-label` would say so.

There is no source-off twin for broadcast. The label is proven by the band allocation (87.5–108 MHz is FM broadcast in Region 1) plus the measured OBW (100–200 kHz, continuous, constant envelope).

**Expect** per station: SNR 15–40 dB, OBW 100–200 kHz, continuous, carrier < 10 %, no FSK hint.

## E3 · Key fob (~15 min) → label `OOK`
Whip, Tayf frequency **315.4 MHz**, 10 MS/s, LNA 32 / VGA 20 (the 2026-11-12 settings).

1. **Twin first:** Record 10 s **without pressing** → E3-off.
2. Inspector → **Wait for a burst**:
   - 314.44 MHz, width 400 kHz, threshold 10 dB;
   - pre-trigger 50 ms, post-trigger 300 ms.
3. Press the key **once**, then **☆ Save observation**. Repeat **10 times**, moving the key between presses (0.5 m, 1 m, 2 m from the whip).
4. Label each saved observation (`data/observations/obs_<id>_314440kHz.sigmf-meta`):
   - `--label OOK --f 314351000 --bw 60000 --twin <E3-off> --source "car key fob"`.
   - The observation's centre is 314.44 MHz, so the label goes on the measured 314.35 MHz.

**Expect** (verified before):
- carrier ≈ 89 %, OOK hint;
- pulses ~0.7–0.8 ms every ~1.4 ms;
- SNR 30–40 dB;
- E3-off: no signal.

Never replay or transmit the key's signal.

## E4 · ESP32-C5 BLE (~30 min incl. first build) → label `GFSK`, family "Bluetooth LE"
1. ESP-IDF ≥ 5.5.2 installed. Then:
   ```bash
   cd firmware\esp32c5\ble_adv
   idf.py set-target esp32c5
   idf.py build flash monitor
   ```
   The monitor must print `advertising on map 0x01 every 20 ms: rc=0`.
2. Phone check: a BLE scanner app lists **TAYF-BLE**.
3. Rubber duck on the HackRF. ESP32 at **1 m**, both antennas vertical.
4. Tayf frequency **2396 MHz**, **20 MS/s**. The LO is then 2398 MHz, outside the BLE channel 2401.5–2402.5 MHz plus its 4× margin. LNA 24 / VGA 10, Receiver Check.
5. **Twin:** ESP32 unplugged, record 10 s → E4-off.
6. ESP32 plugged in, record **10 s** → E4a (~400 advertising packets). Move it to **3 m**, record 10 s → E4b.
7. Label: `--label GFSK --f 2402000000 --bw 1500000 --family "Bluetooth LE" --source "ESP32-C5 ble_adv" --config "ch37, 20 ms" --twin <E4-off> --distance 1`.

**Expect:**
- bursts of ~0.3 ms every 20–30 ms;
- OBW ~1.0–1.2 MHz;
- constant envelope;
- two frequency levels near ±250 kHz (FSK hint);
- the twin shows at most other devices' occasional packets. If the twin has many bursts at 2402 MHz, move away from phones and laptops.

## E5 · ESP32-C5 Wi-Fi OFDM (~20 min) → label `OFDM`; for the Inspector, **not** for the classifier yet
A ~16.6 MHz OFDM signal at the HackRF's 20 MS/s gives only ~1.2× oversampling; classifier examples need ≥ 3× (spec). `ml-label` therefore marks it `check` (out of spec). It is still worth recording now: it validates the Inspector (OBW, packet timing), and gives real OFDM for the step-7 decision.

1. Edit `firmware/esp32c5/wifi_tx/main/main.c`:
   - `TAYF_BAND_5GHZ 0`, `TAYF_CHANNEL 6`, `TAYF_MODE 1`;
   - `TAYF_PAYLOAD 1000`, `TAYF_INTERVAL_MS 5`.

   Then build, flash and monitor as in E4. The monitor must print `rate config OK` and a growing `frames sent`.
2. Tayf frequency **2437 MHz**, 20 MS/s, LNA 24 / VGA 10. ESP32 at 2 m.
3. Twin (ESP32 off) 10 s, then source on 10 s.
4. Label: `--label OFDM --f 2437000000 --bw 18000000 --source "ESP32-C5 wifi_tx W1" --config "ch6 OFDM 6M 1000B/5ms"`.

**Expect:**
- OBW ≈ 16.5 MHz;
- "noise-like wideband (OFDM-like)";
- packets ≈ 1.4 ms every ≈ 5–6 ms (duty ~25 %).

If the monitor printed FAILED for the rate, judge the label from the spectrum: OFDM has a flat top with steep edges; DSSS has a rounded hump. In that case write `--notes "rate config failed"`.

---

## After the session (~10 min)
```bash
python -m tayf ml-real-build --out data/ml/real_v1
```
Then in notebook 06 set `REAL = "../data/ml/real_v1"` and **Run All**. Bring back:
- the labels table (§1);
- the real-vs-synthetic gaps (§3);
- the per-recording results (§4).

Nothing is retrained.
