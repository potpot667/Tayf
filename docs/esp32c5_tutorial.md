# ESP32-C5 session: install, flash, test, record

A step-by-step guide for one sitting. Plan about **2–3 hours** the first time (installing ESP-IDF is most of it).

**Goal:** real, verified recordings of
- **BLE** advertising (GFSK, 2402 MHz);
- **Wi-Fi OFDM** (2.4 GHz, channel 6);

each with a source-off twin.

**Order:** install → test the board → flash and check **BLE** → record BLE → flash and check **Wi-Fi** → record Wi-Fi → tell Claude.

> **Not tested yet:** both firmwares (`firmware/esp32c5/ble_adv`, `firmware/esp32c5/wifi_tx`) have never been compiled. Their API calls were checked against the ESP-IDF v5.5 / master source. If a build fails, copy the error lines to Claude; that is expected on a first build, not a problem with your setup.

---

## Arduino route (use this if you have the Arduino IDE; it replaces Parts 1, 2, 3 and 5)

The sketches are in `firmware/arduino/`:
- `tayf_ble_adv/tayf_ble_adv.ino`
- `tayf_wifi_tx/tayf_wifi_tx.ino`

They do the same as the ESP-IDF firmware. One difference: BLE advertises on all three advertising channels, because the Arduino BLE library has no channel setting. Tayf only looks at 2402 MHz, so this changes nothing for the recordings.

1. **Tools → Board → Boards Manager**, search **esp32** ("by Espressif Systems"). The version must be **3.3.0 or newer**, the first with ESP32-C5. Update it if older.
2. Plug in the board. **Tools → Board → esp32 → ESP32C5 Dev Module**, and **Tools → Port →** the new COM port.
3. Test: **File → Examples → 01.Basics → Blink**, or any simple sketch with `Serial.println`, then **Upload**. If the upload fails with "Failed to connect": hold **BOOT**, tap **RESET**, release BOOT, upload again.
4. If the Serial Monitor shows nothing on the board's USB port: **Tools → USB CDC On Boot → Enabled**, then upload again.
5. **BLE:**
   - open `firmware/arduino/tayf_ble_adv/tayf_ble_adv.ino`, **Upload**, Serial Monitor at **115200**;
   - expect `TAYF-BLE: advertising every 20 ms …`; your phone (nRF Connect) lists **TAYF-BLE**;
   - then continue with **Part 3 step 4** (Tayf check) and **Part 4** (record BLE).
6. **Wi-Fi:**
   - open `firmware/arduino/tayf_wifi_tx/tayf_wifi_tx.ino`, **Upload**;
   - expect `TAYF-WIFI: rate config OK (ESP_OK)`, then `1000 frames sent, 0 refused` every few seconds;
   - then continue with **Part 5 step 4** and **Part 6**;
   - for DSSS: set `TAYF_MODE 0` and `TAYF_INTERVAL_MS 20` at the top of the sketch and upload again.

Compile errors on the first try are possible (never compiled here): copy the `error:` lines to Claude.

---

## What you need

- [ ] ESP32-C5 dev board and a **data** USB cable. Some cables only charge: if no COM port appears, try another cable.
- [ ] HackRF + **rubber duck antenna** (2.4/5 GHz), Tayf.
- [ ] A phone with a BLE scanner app (e.g. "nRF Connect", free) for one quick check.
- [ ] A tape measure, plus paper or a text file for the distances.
- [ ] Internet for the ESP-IDF install (a few GB).

---

## Part 1 · Install ESP-IDF (once, ~30–60 min)

ESP-IDF is Espressif's official toolkit to build and flash ESP32 firmware. The ESP32-C5 needs **v5.5.2 or newer**.

1. Download Espressif's Windows installer from **espressif.com → Software → ESP-IDF**. It is called the "ESP-IDF Installation Manager" or, older, the "ESP-IDF Tools Installer"; either works.
2. Run it and choose:
   - ESP-IDF **v5.5.2 or newer** (the latest v5.5.x release is fine);
   - the default install folder (avoid spaces and non-English characters in the path);
   - **include the drivers** if it asks (USB-serial drivers for the boards).
3. It creates a Start-menu shortcut such as **"ESP-IDF 5.5 PowerShell"** or **"ESP-IDF 5.5 CMD"**. **Always use that shortcut** for the commands below: it sets up the tools. A normal terminal will say `idf.py` is not found.
4. Check it:
   ```bash
   idf.py --version
   ```
   Expected: `ESP-IDF v5.5.2` (or newer).

---

## Part 2 · First contact with the board (~10 min)

1. Plug the ESP32-C5 into the PC.
   - Some boards have two USB ports (often labelled **USB** and **UART**/COM); use the **UART** one first.
2. Open **Device Manager → Ports (COM & LPT)**. A new entry appears, e.g. `USB-Enhanced-SERIAL CH343 (COM5)`, `Silicon Labs CP210x (COM5)` or `USB Serial Device (COM5)`. **Note the COM number.**
   - No new port? Try the other USB port, then another cable. A device with a yellow "!" means its driver is missing: install the CH34x or CP210x driver named in the board's documentation.
3. Flash Espressif's test program (replace `COM5` with yours):
   ```bash
   cd %IDF_PATH%\examples\get-started\hello_world
   idf.py set-target esp32c5
   idf.py -p COM5 flash monitor
   ```
   In PowerShell, use `cd $env:IDF_PATH\examples\get-started\hello_world`.
4. **Expected:** after a short build, `Hello world!`, then a line like `This is esp32c5 chip with 1 CPU core(s), WiFi/BLE/802.15.4, …`, then a countdown and a restart.
5. Leave the monitor with **Ctrl + ]**.

| Problem | Fix |
|---|---|
| `Failed to connect` / `Wrong boot mode` | hold the **BOOT** button, tap **RESET** (EN/RST), release BOOT, run the flash command again |
| `Access denied` / `port busy` | close other programs using the COM port (Arduino IDE, another monitor) |
| `idf.py not recognized` | you are not in the ESP-IDF shortcut terminal |
| chip says esp32c5 **rev v0.x** and errors about the revision | tell Claude the exact line: early samples need a different ESP-IDF setting |

✅ When Hello world works, the PC, cable, driver and ESP-IDF are all fine.

---

## Part 3 · BLE firmware: build, flash, check (~15 min)

The firmware sends BLE advertising packets named **TAYF-BLE** on **channel 37 only (2402 MHz)**, every 20 ms (BLE adds 0–10 ms of random delay).

1. Build and flash:
   ```bash
   cd C:\Users\USER\Desktop\Ali\Projects\Tayf\firmware\esp32c5\ble_adv
   idf.py set-target esp32c5
   idf.py -p COM5 flash monitor
   ```
   The first build takes several minutes. If it fails, copy the **first** error lines (lines with `error:`) to Claude.
2. **Expected in the monitor:** `tayf_ble: advertising on map 0x01 every 20 ms: rc=0`. Then **Ctrl + ]**; it keeps advertising.
   - `rc=` other than 0 → tell Claude the number.
3. **Phone check:** in nRF Connect, **Scan**. **TAYF-BLE** appears in the list. This proves the board really transmits BLE.
4. **Tayf check** (nothing recorded yet):
   - rubber duck on the HackRF;
   - Live, **20 MS/s**, frequency **2396 MHz** (the radio's LO sits at 2398 MHz, safely outside the BLE channel);
   - LNA 24 / VGA 10, ESP32 at **1 m**.

   **Expect:** short spikes at **2402 MHz** (~1–1.5 MHz wide) appearing several times a second. Unplug the ESP32 and they stop, apart from occasional packets from phones or laptops.

Change the channel only if 2402 MHz is very busy around you. In `main/main.c`:
- `TAYF_CHANNEL_MAP 0x02` = 2426 MHz;
- `0x04` = 2480 MHz.

Rebuild and flash after any edit. Tell Claude which channel you used.

---

## Part 4 · Record BLE (~20 min)

1. **Set the recording session** first. Click **📁** (top right of Tayf):
   - Place `home`, Note `duck desk` (or wherever the antenna stands);
   - Antenna: the rubber duck;
   - **Start this session**.

   The button now shows something like `18-11-2026-home-duck-desk`.
2. **Gain:** ESP32 at 1 m, transmitting.
   - Run **Receiver Check** → **Apply**.
   - Then make sure **clip = 0 %** while packets come. If it clips, lower the VGA.
3. Record, at frequency **2396 MHz** and 20 MS/s:

   | # | ESP32 | Distance | Record | Note down |
   |---|---|---|---|---|
   | B0 | **unplugged** (source-off twin) | – | 10 s | file name |
   | B1 | on | 1 m | 10 s | file name + "1 m" |
   | B2 | on | 3 m | 10 s | file name + "3 m" |
   | B3 | on | other room / 6 m+ | 10 s | file name + distance |

   Keep the **same gain** for B0–B3: no Receiver Check in between, Auto gain off.
4. Optional: click on a 2402 MHz spike with width **2 MHz** → **Inspect**, and look at the result.
   - **Expect:** OBW ~1.0–1.2 MHz, bursts ~0.3 ms every 20–30 ms, constant envelope, likely an **FSK** hint with two levels near ±250 kHz. Save it with ☆ if it looks right.

Use **Record**, not Keep waiting, for BLE: packets come every 20–30 ms, so Keep waiting would produce dozens of captures per second.

---

## Part 5 · Wi-Fi firmware: build, flash, check (~15 min)

The firmware sends identical Wi-Fi frames on **channel 6 (2437 MHz)**: 1000-byte OFDM frames at 6 Mb/s, one every 5 ms. They are harmless broadcast "action" frames from a made-up address; no network is joined.

1. Open `firmware\esp32c5\wifi_tx\main\main.c` and check the settings at the top:
   ```c
   #define TAYF_BAND_5GHZ   0
   #define TAYF_CHANNEL     6
   #define TAYF_MODE        1      /* OFDM */
   #define TAYF_PAYLOAD     1000
   #define TAYF_INTERVAL_MS 5
   ```
2. Build and flash:
   ```bash
   cd C:\Users\USER\Desktop\Ali\Projects\Tayf\firmware\esp32c5\wifi_tx
   idf.py set-target esp32c5
   idf.py -p COM5 flash monitor
   ```
3. **Expected:**
   - `tayf_wifi: rate config OK (ESP_OK)`;
   - `TX: band 2.4 GHz, channel 6, OFDM 6 Mb/s, 1000-byte payload every 5 ms`;
   - every few seconds, `1000 frames sent, 0 refused`.
   - **`rate config FAILED`** → the chip chose its own rate. Continue, but tell Claude; the spectrum will show which modulation it really sends.
4. **Tayf check:** Live, **20 MS/s**, frequency **2437 MHz**, LNA 24 / VGA 10, ESP32 at 1 m.

   **Expect:** blocks ~**16–17 MHz wide** around 2437 MHz, flat-topped with steep sides, appearing in quick bursts. Unplug the ESP32 and they stop (your router may be on another channel; Scan 2400–2500 MHz first if unsure).

---

## Part 6 · Record Wi-Fi (~15 min)

Same session as BLE: same place and antenna, so the 📁 session stays.

| # | ESP32 | Distance | Tayf frequency | Record |
|---|---|---|---|---|
| W0 | **unplugged** (twin) | – | 2437 MHz | 10 s |
| W1 | OFDM ch 6 | 1 m | 2437 MHz | 10 s |
| W2 | OFDM ch 6 | 3 m | 2437 MHz | 10 s |

Settings: 20 MS/s, Receiver Check once with the ESP32 on at 1 m, then keep that gain for W0–W2. Check that clip stays at 0 %.

Optional, also only if time allows:
- **Inspect** one burst at **2437 MHz, width 20 MHz**. Expect OBW ≈ 16.5 MHz, "noise-like wideband (OFDM-like)", packets ~1.4 ms every ~5–6 ms.
- **DSSS (802.11b), as an "Unknown" test:**
  1. Set `TAYF_MODE 0` and `TAYF_INTERVAL_MS 20`, then rebuild and flash.
  2. Record 10 s at 1 m (W3).
  3. Expect a rounded hump about 22 MHz wide (no flat top), with packets ~8.5 ms long.

Real Wi-Fi is wider than the 3× oversampling the classifier's examples need at 20 MS/s. It is labelled and kept, but not scored yet; the Inspector measurements are its main use for now.

---

## Part 7 · When you are done: send Claude this

Example message:
```
Session: 18-11-2026-home-duck-desk
B0 (off): <file name>   B1 1 m: <file>   B2 3 m: <file>   B3 6 m: <file>
W0 (off): <file>   W1 1 m: <file>   W2 3 m: <file>
BLE channel 37 (2402 MHz). Wi-Fi monitor said: rate config OK / FAILED
Anything odd: …
```
File names are shown when you stop recording. They are also in `data/sessions/<session>/recordings/`, named by time, so writing the times down is enough.

Claude then checks each recording and labels it:
- **GFSK** for BLE;
- **OFDM** for Wi-Fi, out of spec for now;
- **Noise** for the twins;
- **DSSS** (held-out) for W3.

After that come building the real dataset and testing the models.

---

## Expected values (quick reference)

| Signal | Frequency | Width (OBW) | Timing | Look |
|---|---|---|---|---|
| BLE adv (GFSK) | 2402 MHz | ~1.0–1.2 MHz | ~0.3 ms every 20–30 ms | constant envelope, two frequency levels ±250 kHz |
| Wi-Fi OFDM 6 Mb/s | 2437 MHz | ~16.5 MHz | ~1.4 ms every ~5–6 ms | flat top, steep edges, noise-like |
| Wi-Fi DSSS 1 Mb/s | 2437 MHz | ~22 MHz main lobe | ~8.5 ms every ~20 ms | rounded hump |

**Legal / safety:** 2.4 GHz is a licence-free band. The firmware uses low power (10 dBm), a standard channel and frames that no device acts on. Never change it to send deauthentication or other management frames that affect other networks.
