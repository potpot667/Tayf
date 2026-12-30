# Recording session 2: what the Inspector still needs

Seven short parts, about **1 hour** in all, about **5 GB** of files. Each part stands alone: stop after any of them. The order is by usefulness.

| Part | Signal | Antenna | Type in Tayf | Rate | Length |
|---|---|---|---|---|---|
| A | BLE alone (ESP32) | rubber duck | 2396.1 MHz | 20 MS/s | 10 s on, 10 s off |
| B | Key fob, uncut | whip (5 dBi) | 315.4 MHz | 10 MS/s | 20 s near, 20 s far |
| C | GSM carrier | magnetic 700–2700 MHz | the carrier itself | 10 MS/s | 10 s |
| D | Airband AM voice | whip | 124 MHz (or where the scan shows voice) | 10 MS/s | until 3 transmissions |
| E | FM, another day | whip | 98 MHz | 10 MS/s | 10 s |
| F | Nothing: 50 Ω load | the load | see part F | 10 / 20 MS/s | 10 s each |
| G | Live check | whip | 98 MHz | 10 MS/s | nothing to record |

Tayf puts the radio's own centre (the LO) 10 % of the sample rate **above** what you type. The numbers above already keep each signal away from it.

---

## Every time: the same six steps

1. **Start Tayf** (`Tayf.bat`, or `python -m tayf serve`) and open http://127.0.0.1:8000. The radio must read **HackRF One**, not "Simulated HackRF".
2. **Choose the data folder.** Click the folder button at the top. Place `home`, note = the setup (e.g. `whip window`), pick the antenna, **Use this folder**. **One folder per antenna and position, not per frequency or signal.** Parts B, D and E with the whip in one place share one folder; Tayf offers it again by itself.
3. **Start Live**, then set the antenna, sample rate and frequency from the table. **Offset tuning on, Amp off, Auto gain off.**
4. **Set the gain** with the wanted signal on the air: **Receiver Check → Apply**. For signals that come and go, use the gain written in the part.
   - The ADC level should be about −15 to −25 dBFS while a strong signal is on.
   - **Clipping must stay at 0 %.** If not, lower VGA by 4–6 dB.
5. Set the **timer** beside Record, press **Record**. Don't touch frequency or gain while recording.
6. **Fill in the form** that opens: name (the part's letter helps, e.g. `A ble on 1 m`), signal, on or off, distance. If it says **Record this one again**, do.

---

## A · BLE alone (~20 min)

*Settles: are short packets found, counted and timed correctly when nobody else is on the channel?*

1. Flash `firmware/arduino/tayf_ble_adv` on the ESP32 (as on 17 November).
2. **Make the air quiet:** Bluetooth off on phones, laptop, watch and earbuds. Router off if you can (at least its 2.4 GHz network). Work far from the neighbours' wall.
3. Folder note `duck`. Live, **20 MS/s**, type **2396.1**. LNA 40, VGA 22 (the setting that worked last time).
4. ESP32 at **1 m**. Short spikes appear at 2402 MHz. Check that clipping is 0 %.
5. Record **10 s**.
6. **Unplug the ESP32**, change nothing else, record **10 s** again ("Same setup, source switched off").

Good if the second recording shows almost nothing at 2402 MHz.

## B · Key fob, uncut (~10 min)

*Settles: separate presses with real silence between them. The files so far were cut around each press.*

1. Folder note `whip window`. Live, **10 MS/s**, type **315.4**. LNA 32, VGA 20.
2. Stand **1 m** away. Use **Record**, *not* Wait for burst.
3. Record **20 s**: wait 2 s, then **five short presses with about 3 s of silence** between them.
4. Go as far as the presses still show clearly on the waterfall (another room). Record the same again. Keep the gain.

Receive only. The key's code is never sent again.

## C · GSM carrier (~10 min)

*Settles: bandwidth and touching neighbours on a signal whose shape and spacing (200 kHz) are fixed by a standard.*

1. Folder note `magnetic`. **Scan**, preset **GSM / UMTS / LTE 900 downlink**, peak hold on.
2. Find a **narrow hump about 200 kHz wide that never goes away**, best between 925 and 938 MHz. Wide flat blocks (5–10 MHz) are LTE or UMTS: not those.
3. Click it → **Open live here**. Set **10 MS/s** and type the carrier's frequency, rounded to 0.2 MHz.
4. **Receiver Check → Apply**, then record **10 s**.
5. The file name keeps the frequency. One more carrier with a neighbour right beside it is a bonus.

Only the shape and timing of the signal are measured. Nothing is decoded.

## D · Airband AM voice (~20 min, mostly waiting)

*Settles: real AM. We have none.*

1. Same folder as part B if the whip stays where it is. The whip by a window or on the balcony; daytime has more traffic.
2. **Scan**, preset **Airband (AM voice)**, peak hold on, for 2–3 minutes. Write down the frequencies where short humps appear. **Ignore 120.000 MHz**: the HackRF makes it.
3. Live, **10 MS/s**:
   - type **124** → you see 120–130 MHz;
   - type **120** → you see 116–126 MHz (use this if the voice was below 120).

   The voice must be more than 0.3 MHz away from the centre (125 or 121 MHz).
4. LNA 32, VGA 24. No clipping.
5. Record without the timer until you have seen **at least three transmissions**. Nothing for 2 minutes? Stop, delete, try later.
6. Write which frequencies carried voice in the form's remarks.

## E · FM on another day (~5 min)

*Settles: do the results repeat, especially stations beside a stronger one?*

1. Same folder as part B. Same place for the whip as on 16 November (by the window) if possible.
2. Live, **10 MS/s**, type **98**. **Receiver Check → Apply**.
3. Record **10 s**.

## F · 50 Ω load (~15 min)

*Settles: false alarms on the receiver's own noise, and which steady lines the HackRF makes itself.*

1. **Remove the antenna, screw the load on the HackRF.** One folder for all rows: note `load`.
2. Choose **50 Ω load (no antenna)** in the antenna list. The form then fills in "50 Ω load" and "Noise only" by itself.
3. Record each row:

| # | Type | Rate | LNA / VGA | Length | Why |
|---|---|---|---|---|---|
| F1 | 100 MHz | 10 MS/s | 32 / 24 | 10 s | noise |
| F2 | 433.92 MHz | 10 MS/s | 32 / 24 | 10 s | noise |
| F3 | 868 MHz | 10 MS/s | 32 / 24 | 10 s | noise |
| F4 | 2450 MHz | 10 MS/s | 32 / 24 | 10 s | noise |
| F5 | 317 MHz | 10 MS/s | 32 / 24 | 10 s | line at 320.000 MHz? |
| F6 | 321 MHz | 10 MS/s | 32 / 24 | 10 s | the same line, other LO |
| F7 | 2396.1 MHz | 20 MS/s | 40 / 22 | 10 s | line at 2400.000 MHz? |
| F8 | 2403 MHz | 20 MS/s | 40 / 22 | 10 s | the same line, other LO |

A line that stays at the same frequency in both recordings of a pair, with no antenna, is made by the HackRF.

## G · Live check (~5 min)

*Settles: the new Inspector on the live radio. So far it has only been tested on files.*

1. The whip back on. Live, 10 MS/s, 98 MHz, **Receiver Check → Apply**.
2. Click a strong FM station, width **200 kHz**, **Inspect**. Expect: continuous, about 100–180 kHz wide, no symbol rate.
3. Same station, width **20 kHz**, **Inspect**. Expect a warning that you see only part of a wider signal.
4. Tune to 315.4 MHz, click 314.35, width 200 kHz, **Wait for burst**, press the key. Expect one press with evenly spaced pulses.

Take a screenshot of anything that looks wrong.

---

## Not in this session

- **ESP32 Wi-Fi alone on 5 GHz:** the sketch only sends on 2.4 GHz. It needs a small firmware change first.
- **Walkie-talkie or 433 MHz sensor,** if you get one: whip, 10 MS/s, 60 s with several transmissions. Type the signal's own frequency.

## When you are done

Say so, and add anything odd that is not in a form. The names, details and quality checks are in the files; the labelling is done from there.
