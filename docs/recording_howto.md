# Recording and labelling on your own (quick how-to)

The whole loop: **record → name → check → label → rebuild → notebook 08**. Run every command from the Radioconda prompt in the project folder, after `conda activate tayf`.

---

## 1 · Before you go
- Bring the HackRF, the right antenna (table below) and the laptop.
- Start Tayf: `python -m tayf serve`, then open http://127.0.0.1:8000.
- Click **📁 Recording session** and type the **place** and a **note** (antenna and placement), e.g. place `airport`, note `whip-car`. That gives `18-11-2026-airport-whip-car`. Everything you record now goes into `data/sessions/<that ID>/`. **One folder for the whole sitting**: a new one only when the place or the antenna changes.

## 2 · Recording
1. **Find the signal:** use **Scan** with a preset, or type a frequency range. Turn on **peak hold**, wait, and click the signal → **Open live here**.
2. **Tune off the signal:** the HackRF has a DC spike at its LO. Tayf already puts the LO 10 % of the sample rate away from what you type, so **type the signal's frequency**. For a wide signal, type **2 MHz below** its centre (e.g. 2435 for 2437).
3. **Gain:** click **Receiver Check** with the signal present, then **Apply**. Don't change the gain during the recordings of one comparison.
4. **Sample rate:** **10 MS/s** for most signals; **20 MS/s** only for Wi-Fi/BLE (2.4 GHz).
5. **Record:**
   - **Steady signals** (FM, a beacon, ATIS): set the timer beside **Record** to 10 s and press it. 10 s at 10 MS/s ≈ 200 MB.
   - **Bursty signals** (ATC voice, key fob, walkie-talkie): select the signal, tick **Wait for burst + Keep waiting**, and leave it. Each burst becomes a **capture**. Save the ones you want with **☆ Save observation**.
6. **Make a twin:** record the same span **with the source off** (or a moment with no transmission), with the same settings. That proves the signal is yours.
7. **Fill in the form** that opens after each recording: name, signal, source on or off, distance, remarks. **Same as last** copies everything but the name. If it says **Record this one again**, fix what it names and repeat while the setup still stands.

**Settings per source:**

| Source | Label | Antenna | Rate | Record how |
|---|---|---|---|---|
| FM broadcast | WBFM | whip | 10 MS/s | Record 10 s; several stations in one span; include weak ones (10–20 dB) |
| Airband (ATIS/ATC) 118–137 MHz | AM | whip | 10 MS/s | ATIS: Record; ATC: Keep waiting |
| Key fob 315/433 MHz | OOK (or 2FSK) | whip | 10 MS/s | Keep waiting, press the key; receive only, never replay |
| ESP32 BLE (2402 MHz) | GFSK | duck | 20 MS/s at 2396.1 MHz | Record off / 1 m / 3 m |
| ESP32 Wi-Fi | OFDM / DSSS | duck | 20 MS/s | Validation only (out of spec at 20 MS/s) |
| Marine VHF / amateur 2 m | NBFM | whip | 10 MS/s | Keep waiting |
| Empty band | Noise | the antenna in use | 10 MS/s | Record 10 s where the scan shows nothing |

## 3 · Checking a recording
Find the file in `data/sessions/<session>/recordings/` (or `captures/`), then run:
```
python -m tayf ml-check data/sessions/<session>/recordings/<file>.sigmf-meta --f <signal Hz> --bw <width Hz>
```
- **--f** is the signal's centre in Hz, e.g. `98500000`. Take it from the Inspector or the spectrum.
- **--bw** is a bit wider than the signal. FM `300000` (strong) or `200000`; AM `20000`; key fob `100000`; BLE `1500000`; Wi-Fi `17000000`.

Read the output:

| Field | Want |
|---|---|
| `signal_found` | true (false for Noise) |
| `snr_db` | ≥ 10 |
| `clip_pct` | ≤ 0.01 |
| `lo_in_channel` | **false**; if true, the LO is too close: pick another station or use a recording with the signal further from the tuned frequency |
| `obw_hz` | about the expected width |
| `warnings` | empty |
| `f_center_hz` | use this as `--f` when labelling |

## 4 · Labelling
```
python -m tayf ml-label <file>.sigmf-meta --label <CLASS> --f <f_center_hz> --bw <width Hz> --twin <off-file>.sigmf-meta --notes "<anything special>"
```
The source, distance and condition come from the form; add `--source`, `--distance` or `--condition` only to say something else.
- **Classes:** `Noise AM WBFM NBFM OOK 2FSK GFSK GMSK BPSK QPSK 16QAM OFDM`. Held out (they test "Unknown"): `DSSS OQPSK-HS 4FSK-dPMR`.
- **Noise:** use `--label Noise --condition "empty band"` (or `"source off"`).
- **A source you don't control** (airport, broadcaster, marine): it's fine, it's a known service. Add `--unverified` only if you're **not sure** what it is.
- **Several signals in one recording** (e.g. 4 FM stations): run `ml-label` once per signal with its own `--f`.
- **Only part of a file:** add `--t0 <s> --t1 <s>`.
- The session comes from the folder, and `labels.csv` in the session folder updates by itself.

The command prints **quality good** or **check**, with the reasons. "Check" spans are kept, but scored separately. To redo a label, run the same command again: same start and frequency replaces it.

Example (FM station, its own twin not needed):
```
python -m tayf ml-label data/sessions/18-11-2026-roof-whip/recordings/2026-11-18_21-05-10_98.000MHz.sigmf-meta --label WBFM --f 99900000 --bw 300000 --source "FM broadcast 99.9 MHz" --notes "rooftop, clear view"
```

## 5 · Rebuild and compare
```
python -m tayf ml-real-build --out data/ml/real_v1
```
This takes ~8 min. Then open `notebooks/08_ml_journey.ipynb` → **Run All**. A new row goes into the journey log, and the plots in section 9 show how the results moved.

## 6 · Common mistakes
- **Changed the gain between off and on:** the twin no longer compares. Keep the settings fixed.
- **Signal right at the tuned frequency:** `lo_in_channel` is true. Type the frequency so the signal sits ≥ 2× its width away from the LO (Tayf's LO = typed + 10 % of the rate).
- **Clipping** (`clip_pct` > 0.01): the source is too close or the gain too high. Lower the VGA 4–6 dB, or step back.
- **Recording with no session chosen:** the files go to `data/unsorted/`. Choose the session first.
- **Pressed Later in the form:** the library marks the file "not named yet". Use **Edit** while you still remember the distance.
