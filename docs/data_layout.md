# How Tayf stores data

Everything lives in the project's `data/` folder, whatever folder you start Tayf from. It is not in git.

```
data/
  sessions/
    16-11-2026-home-whip-window/        one folder per recording session
      session.json                      date, place, note, antenna, remarks
      labels.csv                        every label of this session (open in Excel)
      recordings/                       Record button: the full span, raw from the HackRF
        2026-11-16_23-36-12_98.000MHz_fm-band.sigmf-meta
        2026-11-16_23-36-12_98.000MHz_fm-band.sigmf-data
      captures/                         saved Inspector / Wait-for-burst captures (the signal's channel only)
        2026-11-17_00-03-43_314.352MHz_obs053_key-fob-0-5m.sigmf-meta
        2026-11-17_00-03-43_314.352MHz_obs053_key-fob-0-5m.sigmf-data
        raw/                            the untouched full-span samples of each live capture (since 2026-12-26)
  unsorted/          recordings and captures made while no session was set
  test-signals/      synthetic recordings from the "Test signals" buttons
  receiver/          profile.json (the HackRF's fingerprint) + history/ (older profiles)
  ml/                datasets built from the sessions (synthetic_v1, real_v1, ...)
  backups/           database backups
  tmp/               unsaved inspections of the running session (cleared on start)
  current_session.json
  tayf.db            the index: observations, history, recordings list (points at the files above)
```

## Sessions

A session is one sitting with one setup. Its ID is **`dd-mm-yyyy-place-note`**:
- lowercase, words joined by `-`;
- the note is optional and describes the setup (antenna and where it stands).

Examples:
- `16-11-2026-home-whip-window`
- `17-11-2026-livingroom-duck-undertable`
- `18-11-2026-balcony`

Set the session in the dashboard: click the **📁 chip** in the top bar, type the place and a note, then press **Start this session**. You can also continue an earlier session from there. Until you set one, new files go into `unsorted/`.

**One sitting = one folder.** Start a new one when the place, the antenna or its position changes, or on another day. Frequency, gain and distance do not need one: they are saved with each file. This matters for the results: training treats every folder as an independent test, so one sitting split over six folders would look like six confirmations. Tayf warns you when today already has a folder for the same place and antenna, and when you press Record with a folder from another day.

## Naming a recording

When a recording stops (Stop, the timer, or leaving Live) a form opens:
- **quality check**: good, or record it again, with the reasons (length, clipping, gain, lost samples);
- **name**: what you recorded, e.g. `key fob 1 m`; it is added after the time and frequency;
- **signal, on the air, source, distance, remarks**: saved inside the file as `tayf:details`, and used as defaults when you label it.

**Later** keeps the automatic name; the library marks it "not named yet". In **Recording library**, **Edit** changes all of this and moves a file to another folder, and **Delete** sends it to the Recycle Bin. Labels, source-off twins, `labels.csv`, the history and the observations follow a renamed or moved file by themselves. A file renamed in Explorer is recognised by its permanent ID (observations stay linked), but the twin names in labels are only updated here.

## File names

- `yyyy-mm-dd_hh-mm-ss`: the start time, in **local** time (as on your clock), so files sort in order.
- Then the frequency, with its unit:
  - for a recording, the frequency you tuned to;
  - for a capture, the signal's measured centre.
- `_obsNNN` on a capture: its observation number in the database (also shown in the dashboard).
- Last, **your own name** for it, in lower case with `-` between the words.

## What is inside each file

The `.sigmf-meta` file is plain JSON (SigMF format), so any text editor can open it.

**`global`** describes the file:
- `tayf:kind`: recording or capture;
- `tayf:session`, `tayf:place`, `tayf:note`;
- antenna (or the 50 Ω load), LNA/VGA/amp, sample rate, tuned frequency;
- `tayf:details`: what you wrote in the form;
- `tayf:check`: the quality check and its measurements;
- `tayf:previous_names`, after a rename.

Captures also store:
- `tayf:how`: inspect, or wait for burst together with the trigger settings;
- `tayf:measured`: frequency, OBW, SNR, carrier share, bursts and hints;
- `tayf:raw`: the untouched samples it was cut from (`captures/raw/`), for a live capture; or `tayf:parent`: the recording and the place in it. Use these to look at the signal with another width: the capture itself holds a filtered channel whose faded edges read as too little noise. The 26 captures made before 2026-12-26 have neither, and say so (`tayf:source`: none).

**`annotations`** are the labels. Each one has:
- `core:label` (e.g. OOK), the frequency edges and the time span;
- `tayf:condition`, `tayf:source_device`, `tayf:distance_m`, the source-off twin;
- `tayf:evidence`: what the Inspector measured;
- `tayf:quality`: good or check, with the reasons.

`labels.csv` is regenerated from these annotations after every label. The files are the truth; the table is a readable copy. Its last columns give the recording ID, segment ID, first sample, one past the last sample, and the frequency edges.

**Labels and predictions are kept apart.** A label is what a person states about the source (`verified` yes or no) and is always an annotation. What the model says is `tayf:prediction` in a capture and `predicted_*` in the database; it never becomes an annotation and never enters `labels.csv`.

## Permanent IDs and the raw samples behind an observation

- `tayf:recording_id`: every file's own ID, made once. Names and folders change, this does not.
- `tayf:segment_id` on every capture segment (`<recording ID>.s0`, `.s1`, ...): a new one starts at each retune or gain change. An inspection never measures across two segments.
- `tayf:settling` (true) on a short segment right after a change: the radio needs 10 to 50 ms to follow, so those 60 ms may have either setting. Nothing is measured there.
- `tayf:discontinuities`: where samples were lost. `lost` is the exact number, or `null` after a radio overflow (the HackRF does not say how much). `lost_s` is the missing time; with `estimated` it comes from the arrival times. Times later in the file include it. Files without `lost_s` read as before.
- `core:sha512`: checksum of all samples.
- `tayf:source` in a saved capture, and `raw_*` in the database: recording ID, segment ID, `sample_start`, `sample_end` (one past the last), and a SHA-256 of exactly those samples. They are the whole stretch that was inspected, silences included. The checksum is tested at every read: changed samples are reported, never served.
- `in_recording` (in `tayf:source`; database: `in_recording_id`, `in_recording_start`): a live observation made **while recording** also knows where its samples are in that recording. In code: `tayf.store.source.open_recording`; in the API: `full_recording`.
- An observation made from a saved capture is linked to the raw samples that capture was cut from. If those were not kept, it has no raw link and says why. A filtered channel is never called raw.
- `f_lo_hz` / `f_hi_hz` (database: `freq_lower_hz` / `freq_upper_hz`): the edges of the 99 % bandwidth, beside centre and width. The centre is the power's centre of mass, so it is not always in the middle.
- The antenna is only what was chosen in Live or in the naming form. When none was chosen the file says so. The 50 Ω load together with "signal on the air" is refused.

## Commands

| Command | Does |
|---|---|
| `python -m tayf observations` | every saved observation: its frequency edges and raw samples, checked against the checksum |
| `python scripts/backup_metadata.py <name>` | back up all headers, tables and the database, with checksums of the samples |
| `python -m tayf ml-check <file>.sigmf-meta --f <Hz> --bw <Hz>` | measure a span before labelling |
| `python -m tayf ml-label <file>.sigmf-meta --label <CLASS> --f <Hz> --bw <Hz> [--distance m] [--twin <off>.sigmf-meta]` | label it (the session comes from the folder) |
| `python -m tayf ml-real-build --out data/ml/real_v1` | cut every labelled span into dataset examples |
| `python -m tayf data-organize [--apply]` | move files from the old flat layout (one-off; dry run without `--apply`) |

## FM stations heard

`data/stations.json`: what FM stations say about themselves (name, text, phone numbers, programme type, last heard), saved while listening to real signals. Deleting the file only makes Tayf forget the names.
