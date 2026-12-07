# Nuemec Acquisition

Desktop app (macOS and Windows) for the Intan RHS headstage read by a Raspberry Pi Pico 2:
live view of 16 channels at 20 kHz, per-channel signal-quality monitor, and recording to
standard Intan `.rhs` files (format 3.4) that open in Intan RHX, `rhs_io.py` and `rhs_viewer.py`.

```
RHS headstage -> Omnetics cable -> Intan LVDS adapter -> Pico 2 (intan_record firmware) -> USB -> this app
```

## Using it
1. **Power in this order:** ±7 V on (VSTIM), *then* plug in the Pico. Unplug the Pico first when finishing.
2. Open **Nuemec Acquisition**, pick `Pico 2 – <port>` and press **Connect**.
   `Simulator (no hardware)` gives synthetic data for trying the app without a headstage.
3. **Record** asks where to save the `.rhs` file (it starts in the last folder used) and writes it plus a
   `.json` with the recording details (duration, link errors, any gaps) next to it.
   **Save: raw** (default) records the amplifier signal as received. **Save: filtered** records it through
   the display filter on the right, exactly as on screen (causal); the filter used is written to the `.json`.

Display settings (time window, channel spacing, and the numbers in the analysis and Data Processing tabs)
take any value: type it, scroll over the box, or click and drag up/down on it (150 px = ×10). Scrolling over
the traces changes the time window; Shift + scroll changes the channel spacing.

Status bar: data rate, link errors (RHS2116 chip-ID check in every sample), packets dropped on the
Pico, and gaps (lost USB packets, filled with baseline in the file).

Signal quality, per channel, over the last second:

| state | meaning |
|---|---|
| FLAT | wideband < 1 µV rms: amplifier off, broken lead or shorted input |
| SATURATED | > 0.1 % of samples at the ADC rails (±6.4 mV) |
| MAINS | 50 Hz > 100 µV rms: grounding/reference problem or floating input |
| NOISY | 300–5000 Hz (mains removed) > 10 µV rms |
| OK | none of the above |

## Analysis tabs (like Intan RHX)
Pick the **Analysis channel** (or click a row in the Quality table); each tab has **Export…** to MATLAB
(.mat), CSV or PNG.
- **Spike Scope**: spikes detected on every channel continuously (300–6000 Hz, 2nd-order band-pass);
  threshold auto (−k·σ, σ = median|x|/0.6745) or manual µV per channel, polarity, artefact rejection
  level, dead time (1.5 ms default); overlay of the last N waveforms with their mean.
- **ISI**: inter-spike-interval histogram, mean rate, median ISI, % of ISIs < 2 ms.
- **PSTH**: raster + histogram aligned to TTL in 1 / TTL in 2 rising edges or to manual marks (M key).
- **Spectrum**: Welch spectrum (last 2 s) and a scrolling spectrogram (2/5/10 s).

## Data Processing (Neural GUI pipeline + lab notebook methods, online and offline)
The **Data Processing…** button opens a separate window. It runs the lab's Neural GUI pipeline
(K. Borz 2026, github.com/kyrill-borz/neural-processing-gui) and the methods of the lab notebook
`Neural_check&analysis_Oct2026.ipynb`, in two modes (**0 Source**):
- **Online (live stream):** the signal of the main window is processed as it arrives; recordings stay raw.
  *History kept* (default 30 s) is how much filtered / referenced signal the notebook tabs can see.
- **Offline (recording file):** *Open recording…* (an `.rhs` from this app or Intan RHX), set *Start* and
  *Duration*, press *Run*. The window is processed as a whole, like the Neural GUI (the threshold σ is that of the
  whole window; *Zero-phase filter* filters forwards and backwards, which is not possible in real time).
  The **Playhead** slider is the right edge of every tab: the trace views end there, and the summaries (waveforms,
  clustering, ISI, firing rate, propagation index) use only the spikes before it, i.e. what you would have seen live
  at that moment (at the far right this is the whole recording). Tick **Summaries: whole recording** to make the
  summaries use the whole recording again; those plots are then titled "whole recording". The electrode-gap plot of
  Cross-correlation depends only on the electrode spacing and is titled so.
  **Propagation** is one entry in the Analysis list; its **Method** box switches between the Neural GUI's rolling
  propagation index (|R − L| / (R + L)) and the notebook's (cell 88: peak vs zero lag). While no complete PI window
  fits before the playhead, both draw one provisional window (from the start, or the first spike for the notebook,
  to the playhead) as hollow points titled "partial window: … not comparable": a shorter window gives a different,
  biased PI, so it is not part of the exported results; it disappears once a complete window exists.
  Changing any setting re-runs the window. Memory: about 5 MB per second of signal at 32 channels and 20 kHz.
  **Export all plots (PDF)…** saves every tab as one vector PDF (A4 landscape, one page per tab, a summary page
  first; text and curves stay vector, heat maps are bitmaps). You choose where to save it, and whether the per-channel
  tabs are for the current channel or get one page for each channel.

1. **Filter**: low-pass, high-pass, Butterworth band-pass, automatic (band and mains notches from each channel's
   PSD; press *Learn* online, designed on the whole window offline), notch (mains and harmonics) and the
   notebook's binomial smoothing FIR. Causal online; zero-phase optional offline.
2. **Referencing**: none, mean, median, Laplacian, bipolar, tripolar, the notebook's weighted Laplacian (inverse
   electrode distance) and a single reference electrode, in electrode-map order. Load a map with *Electrode map…*
   (a CSV like the Neural GUI's `map_linear.csv`) and choose channels. The electrode span sets the distances.
3. **Spike detection** (v0.9.18: names without the source in brackets): **Threshold detector**, the Neural GUI's
   `find_peaks` (threshold and maximum in σ, prominence, width, distance), or **Compound action potential
   detector**, the notebook's CAP detector (z-score above 0.5 σ, 1 ms apart, samples beyond 300 µV ignored); on
   large buffers (Offline, long files) both search the channels in worker processes, with the same spikes; or one of four
   multi-electrode methods that look for activity travelling along the cuff (electrodes in map order, equally
   spaced over the electrode span; each detection becomes one spike per electrode, so every tab works):
   - **Propagation coherence** (`pcd.py`; no σ needed): semblance of the delay-and-sum for every travel time; threshold
     0.48, 2 ms window, slowest speed 0.6 m/s by default (the online setting of the semi-synthetic report; before
     v0.9.14: 0.6, 1 ms, 1 m/s). The next detection comes at least one window and 2 ms later.
   - **Cross-correlation map, GCC-PHAT map and Beamforming map** (the velocity report's methods; `mapdet.py`, v0.9.14; GCC-PHAT switched to the corrected file in v0.9.15): the time × slowness
     maps of the lab's velocity and directionality report (same arithmetic as its code; maps equal to 1e-12 and the
     same detections on a semi-synthetic test), rescaled to a robust z in pieces of 5 s and read with the report's
     peak finder. Settings: window (cross-correlation 10 ms, GCC-PHAT 20 ms) or bins and smoothing (beamforming
     0.5 / 0.5 ms), threshold in z (6.75, 7.01, 27.1: the report's online setting; GCC-PHAT as the report's corrected file
     gcc_phat_corrected.py, 300-5000 Hz kept after the phase transform), GCC-PHAT zero-lag taper
     (0.15 ms), at most one detection per 4 ms, piece length (5 s), slowest speed (shared with propagation coherence).
     Each piece is computed in the background once the 0.2 s after it have arrived, so online the detections come
     one piece later (v0.9.16: in 4-6 worker processes, one piece each, instead of threads in the app's process;
     changing a setting or quitting stops them at once; GCC-PHAT maps block by block, so 32 electrodes no longer
     need ~2 GB per piece; same maps and detections as v0.9.15. v0.9.17: each piece is also split into one part per
     worker process (beamforming by slowness rows, GCC-PHAT by windows, cross-correlation by electrode pairs), so one
     piece uses all the workers; GCC-PHAT and beamforming maps bit for bit the same, cross-correlation to 2e-15 of the
     map, same detections; propagation coherence is computed in the worker processes too (workers.py), with the same
     events. v0.9.18: cross-correlation computes each window with the FFT, split by windows like GCC-PHAT, 1e-13 of
     the map from v0.9.15 and the same detections; 32 electrodes 2.4× real time instead of 0.3×); online, offline and Long recording give the same spikes. Offline, Run returns at once and the
     detection (also propagation coherence) finishes in the background; the status bar shows the progress. In Long
     recording mode the file is read only as fast as the pieces are computed (cross-correlation about 6×,
     GCC-PHAT 17×, beamforming 20× real time on 8 channels; memory stays constant).
   The default thresholds were set for 8 electrodes over 4.5 mm, 300–3000 Hz and the median reference; another
   window, electrode count or front end needs its own threshold.

Tabs (Neural GUI pipeline, as before): Signal, **Spectrogram** (time-frequency view of the processed signal of the
analysis channel with the PSD of the same window; window, maximum frequency and segment length are set on the tab),
Spike Detection (the threshold is typed in σ on the left: *height*, *maximum*, *min distance*), Clustering (one entry:
its Method box picks the Neural GUI's K-means on peak-to-peak and energy, or the notebook page with its own Algorithm
box), ISI Heatmap, Spike Raster (in
Offline mode its right edge is the playhead, not "now"), Spatial Correlation, Propagation (rolling propagation index,
directionality).

Tabs from the lab notebook (work in both modes; the calculations are in `methods.py` and `neural_check.py`, each
function names its notebook cell and was tested against the notebook's own code):
- **Neural Check**: the noise checker v3 (non-spike, minute by minute: neural / uncertain / artefact / quiet),
  channel quality as in the notebook (MAD, RMS, P99-P1, extreme and flat fractions: plot relative to the median
  channel, and the table), the notebook's four minute-level plots (cell 46: neurality per minute, RMS power and
  peak, structural features, minute-level interpretation; chosen in **Lower plot**, each one more page in the
  PDF), and the bipolar on / off pair check. **Thresholds…** opens every threshold of the checker
  (defaults = the notebook's values, 30/07/2026) for editing; values can be reset, saved to and loaded from a JSON file.
- **Firing Rate**: rate vs time with a linear fit and piecewise fits between breakpoints, signal PSD, ISI Poisson test.
- **Clustering (notebook)**: K-means on raw features, Gaussian mixture, HDBSCAN; PCA (or UMAP if `umap-learn` is
  installed) view; silhouette / Davies-Bouldin / Calinski-Harabasz; firing rate per cluster; reconstruction of the
  kept clusters.
- **Multichannel Events**: events on the referenced signal, snippets on all channels, Gaussian-mixture clusters
  (PCA, best k by BIC) and their spatial footprint (adjacency vs chance, spatial focus, roughness).
- **Cross-correlation**: rolling cross-correlation of two electrodes (heat map), snapshot with its lead / lag
  asymmetry, velocity from the delay and the detectable velocity range of the electrode spacing.
- **Propagation (notebook)**: the notebook's propagation index (peak vs zero lag), lead / lag directionality per
  period, delay histogram and the jitter control.

Not included from the notebook: self-correlation of all channels (the notebook marks it "very slow, not used"),
the interactive plotly / ipywidgets sliders (the tabs have their own controls), downsampling and the topographic
plot. Where the notebook plots a quantity without defining it (the cluster spatial roughness and adjacency) the
definition is written in `methods.footprint_metrics`.

Each tab has Export… (MATLAB, CSV or PNG).

Tests (the reports are local: the lab's code is confidential; they need pandas, and polars for the GUI part, so run
them with a separate environment, not the app's):
- `tests/compare_with_notebook.py` runs the notebook's own functions (taken from the .ipynb) and, with
  `--gui <folder with Neurogram.py>`, the Neural GUI backend against the ports on the same data and writes
  `tests/report_*.md` (`tests/report_to_pdf.py` makes a PDF).
- Multi-electrode detectors (app environment): `tests/test_pcd.py REC [start] [dur]` and `tests/test_mapdet.py REC
  [start] [dur] [long_s]` check that online (random chunks) and Long recording give the same spikes as Offline, that
  the older detectors are unchanged, and that every tab and the PDF work with each method.
- Plots on a real recording: `tests/run_notebook_plots.py REC.rhs OUT` executes the notebook's plotting cells on it,
  `tests/render_app_tabs.py REC.rhs OUT2` renders the app's tabs (offline), `tests/compare_real_numbers.py` compares
  the numbers behind them and `tests/build_side_by_side.py` puts the figures side by side in a PDF.

TTL inputs: Pico **GP2** = TTL in 1, **GP3** = TTL in 2 (3.3 V logic, pulled down). They are sampled at
the same instant as the amplifiers, shown under the channels and saved as DIGITAL-IN-01/02 in the .rhs.
Data come over USB losslessly compressed (CRC-checked): 32 ch @ 20 kHz fits when the inputs are connected
(µV-level signals); with open inputs use 15 kHz.

## Wi-Fi (ESP32-C5 bridge)
With a Seeed XIAO ESP32-C5 wired to the Pico (see `../c5_bridge/README.md`), you can record without a USB
cable to the Pico:
1. Join the **Nuemec-C5** Wi-Fi network (password `nuemec-test`).
2. Choose **Wi-Fi bridge** as the device.

Tested at 32 ch @ 20 kHz with no loss: missing datagrams are fetched again from the bridge's 6 s buffer.

**Without the Pico:** flash `firmware/c5_direct_xiao_esp32c5.bin` to the XIAO and wire it straight to the LVDS
adapter (see `../c5_direct/README.md`). The app is used the same way: choose **Wi-Fi**. Or plug the XIAO in
by USB and choose **ESP32-C5 direct, USB**. With 32 channels, USB keeps up to 15 kHz; use Wi-Fi for 20 kHz.

## Pico firmware
`firmware/intan_record.uf2`: hold BOOTSEL while plugging in the Pico 2, then drag the file onto the
`RP2350` drive. Source: `../pico_intan/intan_record` + `../pico_intan/IntanPIO`.

## Installing the built app
- **macOS:** unzip `NuemecAcquisition-macOS.zip`, move the app to Applications. It is not notarised,
  so the first time: right-click → **Open** → **Open** (or System Settings → Privacy & Security → Open Anyway).
- **Windows 10/11:** unzip `NuemecAcquisition-Windows.zip` and run `NuemecAcquisition\NuemecAcquisition.exe`.
  The Pico uses the built-in USB serial driver. SmartScreen may warn about an unknown publisher: More info → Run anyway.

## Building
PyInstaller cannot cross-compile, so each platform is built on that platform:
- macOS: `./build_mac.sh` → `dist/Nuemec Acquisition.app`, `dist/NuemecAcquisition-macOS.zip`
- Windows: `build_windows.bat` → `dist\NuemecAcquisition\NuemecAcquisition.exe`, `dist\NuemecAcquisition-Windows.zip`
- Both at once: push this folder to GitHub and run the `build` workflow (Actions tab); the zips appear as artifacts.

Run from source: `python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python run.py`

## Code
- `nuemec_acq/sources.py` – Pico USB stream (packets `ISTR`, 64 samples × 16 ch) and the simulator
- `nuemec_acq/quality.py` – signal-quality checks
- `nuemec_acq/rhs.py` – incremental `.rhs` writer
- `nuemec_acq/app.py` – the window
