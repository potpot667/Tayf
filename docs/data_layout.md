# How Tayf stores data

Everything lives in the project's `data/` folder, whatever folder you start Tayf from. It is not in git.

```
data/
  sessions/
    16-11-2026-home-whip-window/        one folder per recording session
      session.json                      date, place, note, antenna, remarks
      labels.csv                        every label of this session (open in Excel)
      recordings/                       Record button: the full span, raw from the HackRF
        2026-11-16_23-36-12_98.000MHz.sigmf-meta
        2026-11-16_23-36-12_98.000MHz.sigmf-data
      captures/                         saved Inspector / Wait-for-burst captures (the signal's channel only)
        2026-11-17_00-03-43_314.352MHz_obs053.sigmf-meta
        2026-11-17_00-03-43_314.352MHz_obs053.sigmf-data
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

Start a new session when the place or the antenna setup changes. Frequency, gain and the distance to the source don't need a new session; the distance is recorded with each label.

## File names

- `yyyy-mm-dd_hh-mm-ss`: the start time, in **local** time (as on your clock), so files sort in order.
- Then the frequency, with its unit:
  - for a recording, the frequency you tuned to;
  - for a capture, the signal's measured centre.
- `_obsNNN` on a capture: its observation number in the database (also shown in the dashboard).

## What is inside each file

The `.sigmf-meta` file is plain JSON (SigMF format), so any text editor can open it.

**`global`** describes the file:
- `tayf:kind`: recording or capture;
- `tayf:session`, `tayf:place`, `tayf:note`;
- antenna, LNA/VGA/amp, sample rate, tuned frequency.

Captures also store:
- `tayf:how`: inspect, or wait for burst together with the trigger settings;
- `tayf:measured`: frequency, OBW, SNR, carrier share, bursts and hints.

**`annotations`** are the labels. Each one has:
- `core:label` (e.g. OOK), the frequency edges and the time span;
- `tayf:condition`, `tayf:source_device`, `tayf:distance_m`, the source-off twin;
- `tayf:evidence`: what the Inspector measured;
- `tayf:quality`: good or check, with the reasons.

`labels.csv` is regenerated from these annotations after every label. The files are the truth; the table is a readable copy.

## Commands

| Command | Does |
|---|---|
| `python -m tayf ml-check <file>.sigmf-meta --f <Hz> --bw <Hz>` | measure a span before labelling |
| `python -m tayf ml-label <file>.sigmf-meta --label <CLASS> --f <Hz> --bw <Hz> [--distance m] [--twin <off>.sigmf-meta]` | label it (the session comes from the folder) |
| `python -m tayf ml-real-build --out data/ml/real_v1` | cut every labelled span into dataset examples |
| `python -m tayf data-organize [--apply]` | move files from the old flat layout (one-off; dry run without `--apply`) |
