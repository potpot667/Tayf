# Live demodulation: the full picture

Research and plan, 29 December 2026. **Stage 1 (live sound) is built;** section 9 lists the stages. The four recommendations there were accepted.

## 1 · Goal

Today Tayf answers *"what is this signal?"*. The next step is *"what is it saying?"*.

> Click one signal, press a button, and see or hear its content live, with a proof that the content was received correctly.

Three rules keep it realistic:

1. **One signal at a time.** The rest of the band is only displayed, as now.
2. **The panel fits the signal.** Sound for FM, bits for a key fob, a constellation for QPSK. Not one table for everything.
3. **Proof before content.** Decoded data is shown as correct only when its own error check passes. Otherwise the panel says so.

## 2 · What your own recordings already show

Quick trials on existing recordings, not finished features (`scripts/exp15/20_live_feasibility.py`, `21_fob_bits.py`).

| Signal | Trial | Result |
|---|---|---|
| FM broadcast | Read station names (RDS) in 4 s of the 98 MHz recording | **Works.** 8 stations with 99-100 % correct blocks, 5 more with 15-87 %. Names read: "Voice of", "FAME FM", "Nidaa FM", "STRIKE" |
| Key fob | Pulse and gap lengths in 9 presses | **Clean.** Everything is 0.7 or 1.4 ms: Manchester coding, about 700 bit/s. One far press is noisy |
| LTE, 813.5 MHz | Search for the primary sync signal | **Found**, 10 x above the background. It gives one third of the cell ID |
| GSM, 935-937 MHz | Search for the frequency-correction tone | **Found** on at least 6 carriers, in the exact 10-10-10-10-11 frame rhythm of the standard |
| Bluetooth LE | Decoded since November | **Works** after a capture, error check included |
| Wi-Fi | Only recognised so far | Not tried: the largest unknown |

**Two lessons on station names**
- Several stations use the 8 letters as moving text ("CALL US", phone numbers), although the standard says not to. So the panel shows the text as it changes and identifies the station by its fixed number (PI code).
- Noise passes the block check about 2 % of the time. A name is only shown after several correct blocks in a row.

**Cost on this PC**, unoptimised, for cutting out one signal and measuring its frequency:

| Sample rate | FM channel | 4 MHz channel |
|---|---|---|
| 2 MS/s | 8 % of one core | - |
| 10 MS/s | 35 % | 70 % |
| 20 MS/s | 70 % | 105 % (too slow as it is) |

One narrow signal is affordable. **10 MS/s is the recommended setting**: 20 leaves little room, and at 2 the HackRF's filter lets neighbours fold in (its makers advise at least 8).

## 3 · Possible features

| Feature | What you get | Value | Effort | Suggestion |
|---|---|---|---|---|
| Listen: FM | Live sound | High | Low | Stage 1 |
| Listen: walkie-talkie | Voice, silent between calls (squelch) | High | Low | Stage 1 |
| Listen: AM | Airband voice | Medium | Low | Stage 1, simulated tests only |
| Station name and radio text | Name in the list, song or slogan | High | Low | Stage 2 |
| Key fob bits | Coding, bits, which part changes per press | High | Low | Stage 3 |
| Bluetooth live | Devices, names, packets per second | High | Medium | Stage 4 |
| Constellation panel | Live symbols, signal quality (EVM), bits | High | Medium | Stage 5 |
| 802.15.4 from the ESP32 | First real QPSK-type signal with known data | High | Medium | Stage 5 |
| LTE cell card | Cell ID, bandwidth, antenna ports | Medium | Medium to high | Stage 6 |
| GSM cell card | Cell colour code, then network and cell ID | Medium | High | Stage 7 |
| Wi-Fi packets | Constellation per packet, network name | High | High | Stage 7 |
| Stereo sound | Left and right | Low | Medium | Later |
| Eye diagram | Classic teaching view of symbol timing | Medium | Low | With stage 5 |
| Record audio, transcribe speech | - | Low | - | Leave out: the I/Q can be replayed |
| Decrypt calls or traffic | - | - | - | **Never** (section 7) |

## 4 · What it looks like

**Starting it.** One button in the Inspector and in the Selected-frequency panel. Its label follows the signal: *Listen* for FM, narrow FM and AM; *Decode* for the rest. A small menu next to it lets you choose the mode yourself, because the app may say Unknown.

**While it runs**, a bar at the bottom stays visible:

`Stop | 98.9 MHz · WBFM | volume | FAME FM | signal good`

**The panel** opens above it and changes with the signal:

| Signal | Main view | Beside it |
|---|---|---|
| FM, AM, narrow FM | Audio level and audio spectrum | Name, radio text, signal quality |
| Key fob | Pulses with 0 and 1 written under them | Table of presses, changing bits highlighted |
| Bluetooth | Packet list, newest first | Device, name, error check, strength |
| QPSK, QAM, 802.15.4 | Constellation (the "quadrature table") | Symbol, I, Q, bits, EVM |
| LTE, GSM | Cell card | Sync quality over time |
| Wi-Fi | Constellation of the last packet | Packet list: rate, length, error check |

**Four honest states:** *searching*, *locked*, *locked, content encrypted*, *too weak*. A constellation is only drawn when locked, because an unlocked one always looks like a cloud and means nothing.

It works on live signals and on recordings. If you tune so far that the signal leaves the received range, it stops and says why.

## 5 · How each one works

**Broadcast FM.** Cut out 200 kHz, take the change of phase from sample to sample (that is the audio), keep up to 15 kHz, undo the 50 µs treble boost used in Region 1, resample to 48 kHz.

**Narrow FM.** The same with about 12.5 to 25 kHz. Squelch mutes the hiss when nobody transmits.

**AM.** The strength of the signal is the audio. Remove the constant part, level the volume.

**Station names (RDS).** A small data signal at 57 kHz, three times the stereo pilot, inside the demodulated FM. 1187.5 bit/s, sent in blocks of 26 bits: 16 data and 10 check bits. The name takes 4 groups; the standard expects 1 to 2 s, and 4 s or more in poor reception.

**Key fob.** Strength over time gives pulses; the histogram of their lengths reveals the coding (one or two lengths of pulse and gap); then pulses become bits. The method follows the pulse analyser of rtl_433, a well-known decoder of such devices. Comparing presses shows which bits stay and which change.

**Bluetooth LE.** The existing decoder, fed continuously. Only the three advertising channels: a connection hops over 37 channels and cannot be followed this way.

**Constellation signals.** Four steps, each with its own lock indicator:
1. matched filter,
2. symbol timing: find the right instant to sample,
3. carrier recovery: stop the constellation from rotating (a Costas loop),
4. decide the symbol; the distance to the ideal point is the EVM.

SDRangel's channel analyser offers the same tools, but the user sets them by hand. Tayf already estimates the type and symbol rate, so it can set them itself. That is what would make this panel its own.

**802.15.4.** About 2 MHz wide, O-QPSK. Each 4 bits are sent as one of 16 known patterns of 32 chips, so it survives noise well. It ends with an error check.

**LTE.** The cell's identity sits in the middle 1.08 MHz, so a 1.92 MS/s channel is enough, however wide the signal is. Steps: primary sync (already found), secondary sync, then the small broadcast block with the bandwidth, protected by an error check. The operator's name comes later in the signal and needs the full width: not planned.

**GSM.** Frequency-correction tone (already found), then the sync burst with the cell colour code and frame number, then the broadcast channel with network and cell ID.

**Wi-Fi.** The packet starts with a known pattern: use it to find the packet, correct the frequency, and measure the channel; then draw the 48 data carriers as a constellation. The published open receiver (Bloessl, 2013) does this in real time with a better radio. At that time it handled BPSK and QPSK but not 16QAM, because 16QAM needs better channel measurement. So 6 and 12 Mb/s come first. The channel fills the HackRF's whole 20 MHz, so packets are decoded from short snapshots, not without gaps.

## 6 · How it fits into Tayf

```
HackRF or recording
      |
  0.5 s ring buffer (exists) ----> spectrum, detector, recording   (unchanged)
      |
  one-signal stream (NEW): cut out one channel, no gaps, own thread
      |
  demodulator (NEW, one per type): FM · AM · pulses · BLE · PSK · LTE ...
      |
      +--> sound 48 kHz --> browser
      +--> text, bits, packets, constellation points --> panel
```

- **The one-signal stream is the shared base.** It remembers its state between blocks, so there are no clicks at the joints. Every demodulator uses it, so each new type is a small addition.
- **Its own thread**, reading the buffer at its own position. If the PC falls behind, it skips ahead and counts the gap; display and recording are not slowed.
- **Sound** goes over its own connection as plain 16-bit audio, about 0.8 Mbit/s. The browser holds a small reserve (about 0.2 s) against stutter. The HackRF's clock and the sound card's are never equal, so playback speed is adjusted very slightly. This is the main risk of stage 1: it shows only after minutes.
- **Untouched:** detector, Inspector measurements, classifier and thresholds.

**Own code or an existing toolbox?**

| Option | For | Against |
|---|---|---|
| **Own code in Python (recommended)** | You understand every step; one program; fits the live path | We write the decoders |
| GNU Radio with ready blocks | Mature Wi-Fi, GSM and 802.15.4 receivers | A second heavy environment; the GSM one is tested on Linux only and the others say nothing about Windows; harder to explain |
| Calling finished programs (rtl_433, redsea) | Quick | Black boxes; they compete for the HackRF |

The existing projects are useful to **check our results against** and to read. Most are GPL, so no code is copied.

## 7 · Limits

- **Encryption.** Calls, messages and internet traffic are encrypted. Tayf shows that a packet arrived correctly (the check code is calculated over the encrypted data in Bluetooth and Wi-Fi) and stops there. No attempt at breaking it.
- **Law.** Lebanon's Law 140/1999 protects the secrecy of communications, wired and wireless. I found no text about radio reception as such, and this is not legal advice. The plan stays with public broadcasts, open network announcements and your own devices. Listen to walkie-talkies of your own or with the speakers' consent. Worth one question to your supervisor before the demo.
- **Key fob.** Receive only, never replay. Presses are not saved automatically.
- **Other people's Bluetooth devices.** Addresses and names are personal data. For the report, use the ESP32 and hide the rest.
- **Hardware.** 8 bits, 20 MHz at most, one frequency at a time. 40 and 80 MHz Wi-Fi do not fit.

## 8 · How we know it is right

The ESP32-C5 is the reference: you choose what it sends.

| Test | How | Measured |
|---|---|---|
| Bluetooth | Counter in the message (the sketch exists, the counter is new) | Packets lost, at 1, 3 and 10 m |
| 802.15.4 | Known bytes, power can be set | Wrong symbols and lost packets against strength |
| Wi-Fi 6 and 12 Mb/s | Known frames (24 Mb/s = 16QAM as an extra) | EVM and lost packets |
| Walkie-talkie | Your radio, 1 kHz tone from a phone | Tone in the audio at 1 kHz, distortion |
| Station names | Compare with a car or phone radio | Same name |
| LTE, GSM | Error check, and the phone's service menu where it exists | Same cell ID |
| Key fob | Press ten times | Fixed bits always equal |

Every demodulator also gets simulated signals with known content first, as before. Packets lost against signal strength is a ready figure for the report.

New ESP32 sketches needed: 802.15.4 (the maker's library sends raw frames on channels 11-26 and lists the C5) and faster Wi-Fi rates (to be confirmed when compiled).

## 9 · Stages

Each ends in something you can show. We stop after any of them if the report needs the time.

| Stage | Content | Done when |
|---|---|---|
| 1 (built) | One-signal stream, sound, FM, narrow FM, AM | 10 minutes of a station without dropouts, live and from a recording; your walkie-talkie is heard |
| 2 | Station name and radio text | Names match a normal radio; no false name in noise |
| 3 | Key fob bits | Ten presses decoded with equal fixed bits |
| 4 | Bluetooth live | ESP32 counter without wrong values; losses measured |
| 5 | Constellation panel, 802.15.4 | ESP32 bytes read back; the constellation locks and says when it does not |
| - | **Report and demo point** | Stages 1 to 5 make a complete story |
| 6 | LTE cell card | Broadcast block passes its error check |
| 7 | Wi-Fi packets, then GSM | ESP32 frames pass their check; GSM sync burst passes its own |

**Main risks**

| Risk | Answer |
|---|---|
| Sound stutters after minutes | Test for 10 minutes in stage 1, before anything is built on it |
| The PC cannot keep up at 20 MS/s | Use 10; make the cut-out cheaper; the panel shows skipped time |
| QPSK does not lock on real signals | Start with 802.15.4 at 1 m, known data |
| Wi-Fi takes too long | It is last, and the project is complete without it |

**Your decisions**

1. Own code in Python, with other tools only for comparison? *Recommended: yes.*
2. Mono sound first, stereo later? *Recommended: yes.*
3. Report after stage 5, with LTE, Wi-Fi and GSM as extras? *Recommended: yes.*
4. Save decoded data with an observation? *Recommended: station name and text yes; key fob bits and other people's device addresses only when you press Save.*

## 10 · The panel, and features for afterwards (agreed 2026-12-30)

**Built on 2026-12-30** (panel and stage 2, station names; details in `CLAUDE.md`): a panel under the waterfall that folds down to a slim bar.

- A marker on the spectrum shows what is being heard. Dragging it, or clicking another signal, moves the sound there without stopping; ◀ ▶ go to the previous / next signal.
- While scrolling the sound follows; a lock keeps one station.
- Type: Auto (classifier and checks) or chosen by hand; the choice by hand always wins.
- The content fits the signal. Built: sound, FM station names and texts, list of transmissions. Later: pulses and bits, packets, constellation, cell card.

**Afterwards, when the panel works** (nothing here is built yet, unless it says so):

| Feature | What it does | Notes |
|---|---|---|
| Filter width | Drag the edges of the marker | |
| Squelch level | A slider for how strong a signal must be to be heard | An automatic squelch exists already ("mute noise"): opens at 6 dB, closes at 3 dB |
| Record the sound | One button, WAV file | `data/sessions/<session>/audio/` (or `data/unsorted/audio/`), same naming as recordings |
| **Watch mode** (scanner) | Waits for rare signals. At the PC: tunes to the signal and plays it. Away: records it, and shows a list of what was caught, with time, frequency, length, strength and play | See below |
| Satellite images | Meteor-M weather satellites near 137 MHz, one pass at a time | Needs a suitable antenna; check first which satellites still transmit |
| GPS | Which satellites are overhead, later the position | Needs an active GPS antenna. The codes are public and built in: nothing to type |
| Decode log | List of everything decoded, with times; can be exported | |
| "How was this decoded?" | The steps from radio wave to text, with a plot for each | For learning and the demo |

**Watch mode, first ideas**

- Up to 20 MHz is received at once, so a band that fits is watched completely, without hopping; wider ranges need hopping and can miss short calls.
- Presets: airband 118-137 MHz (AM), 2 m amateur 144-146, VHF radios and ships 156-162, UHF radios 430-450 MHz, or a range chosen by hand.
- The last second is kept in memory, so the start of a call is not lost.
- Always-on signals and the HackRF's own lines (120, 160 MHz) are ignored; favourite and ignored frequencies can be set.
- Limits so the disk does not fill: sound only by default, raw samples as an option, longest length per catch, total size.
- Other people's conversations: what may be listened to or stored is a legal question (Law 140/1999, see section 7); recording stays off until switched on.

## 11 · Sources

- RDS: [ITU-R BS.643-4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.643-4-202212-I!!PDF-E.pdf) (57 kHz, 1187.5 bit/s, repetition rates), [gr-rds source](https://sources.debian.org/src/gr-rds/3.10-2/lib/constants.h) (check words)
- FM sound: [ITU-R BS.450-4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.450-4-201910-I!!PDF-E.pdf)
- Pulses to bits: [rtl_433 operation](https://github.com/merbanan/rtl_433/blob/master/docs/OPERATION.md)
- Constellation tools: [SDRangel channel analyser](https://github.com/f4exb/sdrangel/blob/master/plugins/channelrx/chanalyzer/readme.md)
- Wi-Fi receiver: [Bloessl et al. 2013](https://nsm.inf.tu-dresden.de/bib/bloessl2013ofdmreceiver/bloessl2013ofdmreceiver.pdf), [gr-ieee802-11](https://github.com/bastibl/gr-ieee802-11)
- 802.15.4: [gr-ieee802-15-4](https://github.com/bastibl/gr-ieee802-15-4), [ESP32 radio functions](https://github.com/espressif/esp-idf/blob/master/components/ieee802154/include/esp_ieee802154.h), [test example](https://github.com/espressif/esp-idf/tree/master/examples/ieee802154/ieee802154_cli)
- LTE: [MathWorks cell search](https://www.mathworks.com/help/lte/ug/cell-search-mib-and-sib1-recovery.html), [broadcast block](https://www.sharetechnote.com/html/Handbook_LTE_MIB.html), [LTE-Cell-Scanner](https://github.com/JiaoXianjun/LTE-Cell-Scanner)
- GSM: [gr-gsm](https://github.com/ptrkrysik/gr-gsm), [GSM radio interface](https://en.wikipedia.org/wiki/Um_interface)
- HackRF: [specifications](https://hackrf.readthedocs.io/en/latest/hackrf_one.html), [sampling rate advice](https://hackrf.readthedocs.io/en/latest/sampling_rate.html)
- Sound in the browser: [Chrome audio worklet pattern](https://developer.chrome.com/blog/audio-worklet-design-pattern)
- Law 140/1999: [Privacy International, Lebanon](https://privacyinternational.org/state-privacy/1081/state-privacy-lebanon)

**From general knowledge, not checked in a source here:** the chip patterns of 802.15.4, the coverage of the error checks over encrypted data, and the Wi-Fi carrier layout. To be verified in the standard, or against the ESP32, before each stage is built.
