"""Assemble the side-by-side report: the notebook's own figures (left) against the app's offline tabs (right), with the
numbers that were compared. Needs PySide6 (the app environment).

    python tests/build_side_by_side.py NOTEBOOK_DIR APP_DIR OUT.pdf
(NOTEBOOK_DIR from run_notebook_plots.py + compare_real_numbers.py, APP_DIR from render_app_tabs.py)
The report shows the lab's notebook output: keep it local.
"""
import json
import os
import sys

from PySide6 import QtCore, QtGui

app = QtGui.QGuiApplication([])
nbdir, appdir, out = sys.argv[1:4]
numbers = json.load(open(os.path.join(nbdir, 'numbers.json')))
status = json.load(open(os.path.join(nbdir, 'status.json')))
W, H = 1123, 794                                   # A4 landscape at 96 dpi
M = 30


def img(path):
    im = QtGui.QImage(path)
    return None if im.isNull() else im


def fit(p, im, box, label=None):
    """Draw im inside box (QRectF), keeping the aspect ratio, on white."""
    p.fillRect(box, QtGui.QColor('white'))
    p.setPen(QtGui.QPen(QtGui.QColor('#bbbbbb'), 0.6))
    p.drawRect(box)
    if im is None:
        p.setPen(QtGui.QColor('#999999'))
        p.drawText(box, QtCore.Qt.AlignCenter, 'not available')
        return
    s = min((box.width() - 6) / im.width(), (box.height() - 6) / im.height())
    w, h = im.width() * s, im.height() * s
    target = QtCore.QRectF(box.x() + (box.width() - w) / 2, box.y() + (box.height() - h) / 2, w, h)
    p.drawImage(target, im)


def text(p, rect, s, size=9, bold=False, colour='#222222', flags=QtCore.Qt.TextWordWrap | QtCore.Qt.AlignTop):
    f = QtGui.QFont('Helvetica', size)
    f.setBold(bold)
    p.setFont(f)
    p.setPen(QtGui.QColor(colour))
    p.drawText(rect, int(flags), s)


writer = QtGui.QPdfWriter(out)
writer.setResolution(96)
writer.setPageSize(QtGui.QPageSize(QtCore.QSizeF(W / 96 * 25.4, H / 96 * 25.4), QtGui.QPageSize.Millimeter))
writer.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0))
writer.setTitle('Notebook figures vs Nuemec Acquisition (offline)')
p = QtGui.QPainter(writer)
first = True
COL = {'PASS': '#2e7d32', 'NOTE': '#b26a00', 'DIFF': '#c62828'}


def page():
    global first
    if not first:
        writer.newPage()
    first = False


# ------------------------------------------------------------------ page 1: summary
page()
text(p, QtCore.QRectF(M, 22, W - 2 * M, 30), 'Lab notebook figures against the app, on one recording', 18, True)
rows = numbers['rows']
n_ok = sum(r['status'] == 'PASS' for r in rows)
intro = (f"Recording: rec_251110_143951.rhs, Port A (electrodes {', '.join(str(c) for c in numbers['channels'])}), "
         f"{numbers['n_samples'] / numbers['fs']:.0f} s at {numbers['fs']} Hz. "
         "Left: figures drawn by the notebook's own cells (Neural_check&analysis_Oct2026.ipynb, executed with its code on this "
         "recording: Butterworth band-pass 300-5000 Hz, median reference, as in cells 26-42). Right: the same analysis in the "
         "app's Data Processing window, Offline mode, same filter, same reference, same detector settings. "
         "Matplotlib and pyqtgraph draw differently, so the pictures are not identical pixel by pixel; what is compared is "
         "the numbers behind them, in the table below, and the shape of the figures on the following pages.")
text(p, QtCore.QRectF(M, 56, W - 2 * M, 90), intro, 10)
y = 150
text(p, QtCore.QRectF(M, y, W - 2 * M, 18), f'Numbers behind the figures: {n_ok} of {len(rows)} identical, rest explained', 11, True)
y += 24
for r in rows:
    h = 34 if len(r['note']) < 180 else 52
    p.fillRect(QtCore.QRectF(M, y, 56, h - 3), QtGui.QColor(COL[r['status']]))
    text(p, QtCore.QRectF(M, y + (h - 3) / 2 - 8, 56, 16), r['status'], 9, True, '#ffffff', QtCore.Qt.AlignCenter)
    text(p, QtCore.QRectF(M + 64, y - 1, W - 2 * M - 64, 14), r['name'], 8.5, True)
    text(p, QtCore.QRectF(M + 64, y + 12, W - 2 * M - 64, h - 12), r['note'], 7.5, False, '#555555')
    y += h
text(p, QtCore.QRectF(M, H - 40, W - 2 * M, 30),
     'PASS = identical within float rounding.  NOTE = a known difference with its reason.  DIFF = unexplained.  '
     'Notebook cells 71, 105, 114 and others contain their own quirks (unit mix-ups, hard-coded channels); where they matter they are named.',
     8, False, '#777777')

# ------------------------------------------------------------------ comparison pages
PAIRS = [
    dict(title='Noise checker v3: minute-level plots (notebook cell 46) and the app\'s Neural Check tab',
         nb=['cell046_01', 'cell046_02', 'cell046_03', 'cell046_04'], ap=['app_neural_check'], tag='PASS',
         verdict='Numbers: identical. All 21 short-window columns and all 35 minute columns of the notebook tables equal the app\'s '
                 '(table on page 1). Picture: different representation. The notebook draws minute-level quantities in four figures '
                 '(neurality, RMS power and peak, structural features, interpretation); this recording is one minute long, so each shows '
                 'one point. The app plots the neurality of every short window and lists the minute values in the table below the plot. '
                 'The four minute-level figures themselves are not drawn by the app.'),
    dict(title='Channel quality (notebook cells 46 and 78) and the Neural Check tab',
         nb=['cell046_05', 'cell078_01'], ap=['app_neural_check'], tag='PASS',
         verdict='Numbers: identical (channel QC table: MAD, RMS, P99-P1, extreme fraction, flat fraction, all 8 channels). Picture: same '
                 'quantities, same relative-to-median scale, one outlier (channel 27, extreme-tail fraction) dominates both. '
                 'Cell 78 also plots the "saturation proxy" (flat fraction) and the extreme fraction; the app plots all five curves, '
                 'its table has all columns.'),
    dict(title='Bipolar on-nerve / off-nerve pair (notebook cell 95) and the Neural Check tab, bipolar mode',
         nb=['cell095_01'], ap=['app_neural_check_bipolar'], tag='PASS',
         verdict='Numbers: identical (bipolar checker minutes and short windows, on/off comparison labels and q95 activity scores). '
                 'Pairs: on = channels 23-26, off = channels 28-30 in the notebook; electrodes 2-5 and 7-8 in the app. The notebook plots '
                 'one point per minute and pair, the app one point per short window.'),
    dict(title='CAP spike detection, all channels (notebook cell 71) and the Signal / Spike Detection tabs',
         nb=['cell071_01', 'cell071_02'], ap=['app_signal', 'app_spike_detection'], tag='PASS',
         verdict='Numbers: identical. 306 322 spikes in the notebook against 306 270 in the app overall; inside the common range '
                 '(from 100 ms to 5 ms before the end) the spike times are the same on every channel, apart from 2 spikes of 305 779 that sit '
                 'within float32 rounding of the threshold. The notebook zero-state filter and the app\'s steady-state start differ only '
                 'in the first 100 ms. Both show a dense band of detections: with a 0.5 SD threshold the notebook detects noise peaks too.'),
    dict(title='Spatial spike correlation (notebook cell 77) and the Spatial Correlation tab',
         nb=['cell077_01'], ap=['app_spatial_correlation'], tag='NOTE',
         verdict='Different by design, and the notebook is the odd one. Cell 77 bins sample indices as if they were milliseconds, so it uses '
                 'only the first 3 s of the recording (about 2 000 of 39 584 spikes per channel) in 1-sample bins: max correlation 0.097, '
                 'fit slope -0.003. The app (like the Neural GUI) bins spike times in ms over the whole recording: slope -0.007, '
                 'correlation falling with distance. Running the notebook code on sample indices reproduces its numbers exactly, '
                 'so the difference is understood. Worth telling the lab.'),
    dict(title='Directionality and propagation index (notebook cells 82-89) and the Propagation tabs',
         nb=['cell083_01', 'cell089_01'], ap=['app_propagation', 'app_propagation_notebook'], tag='PASS',
         verdict='Numbers: lead/lag counts per electrode distance are identical (7 distances, 9 559 481 spike pairs). The notebook\'s rolling PI '
                 'needs whole-minute windows and a 60 s recording has no complete window: its plot is empty, and so is the app\'s '
                 '("no complete window"). The PI code itself is identical to the notebook\'s on a 3-minute synthetic test (page 1 of the '
                 'differential report). The left Propagation tab is the Neural GUI\'s index (R-L)/(R+L), the other the notebook\'s '
                 '(peak vs zero lag).'),
    dict(title='Single channel: average spike waveform and ISI (notebook cell 105) and the Spike Detection tab',
         nb=['cell105_01', 'cell105_02'], ap=['app_spike_detection'], tag='NOTE',
         verdict='Same method (CAP detection, waveform window, ISI histogram) on the first channel. Not compared number by number on this '
                 'recording; the detector is identical (page 1) and the ISI of detected spikes follows from it. The notebook cuts 6 ms '
                 '(+/-3 ms) around each spike and draws a +/- standard deviation band; the app\'s waveform window is 2 ms by default '
                 '(left panel, "Waveform window").'),
    dict(title='Clustering of spike waveforms (notebook cells 114-116) and the Clustering (notebook) tab',
         nb=['cell114_01', 'cell114_02', 'cell116_01'], ap=['app_clustering_gmm'], tag='NOTE',
         verdict='Same method: Gaussian mixture, standardised peak-to-peak / duration / energy, 10 clusters. The functions give identical labels '
                 'on test data (differential report). On this recording the two sides cut different waveform windows (notebook: 6 ms around '
                 'the peak, app: 2 ms by default) and the app shows the latest 2 000 spikes, so the clusters are not expected to coincide '
                 'and were not compared one by one. With 40 000 noise detections per channel there is no cluster structure to find in either.'),
    dict(title='Firing rate and fits (notebook cell 123) and the Firing Rate tab',
         nb=['cell123_01'], ap=['app_firing_rate'], tag='NOTE',
         verdict='Same quantities (rate per bin with a linear fit, ISI statistics). The notebook cell builds on the clusters of cell 114 '
                 '(last two lines of the cell are unfinished and were dropped to run it); the app plots the rate of the analysis channel. '
                 'Not compared number by number on this recording; the rate series and fits agree with the notebook formulas in the differential tests.'),
    dict(title='Multichannel events, footprints (notebook cells 129-136) and the Multichannel Events tab',
         nb=['cell134_01', 'cell136_01', 'cell136_02'], ap=['app_events'], tag='NOTE',
         verdict='Same pipeline: events on the median-referenced signal (1 z), 2.5 ms snippets on all channels, realigned, Gaussian-mixture '
                 'clusters (PCA 90 %, best k by BIC) and their spatial footprint. Every function agrees with the notebook\'s on test data '
                 '(differential report); the number of clusters and their footprints on this recording were not compared one by one. '
                 'In the notebook, cell 136\'s last call passes 8 channel positions for 7 bipolar channels and fails; it was run with 7 '
                 'positions. Cell 138 uses cluster_adj_df, which no cell defines, so it cannot run.'),
    dict(title='Rolling cross-correlation of two electrodes (notebook cells 142-145) and the Cross-correlation tab',
         nb=['cell145_01', 'cell145_02'], ap=['app_cross_correlation'], tag='PASS',
         verdict='Numbers: see the cross-correlation row on page 1 (every lag and window of the +/-5 ms matrix). The notebook draws its heat map '
                 'with plotly (interactive, not exported here); cell 145 draws snapshot correlograms at chosen times, the app shows the '
                 'heat map, one snapshot and the velocity-vs-lag diagram.'),
]
for pr in PAIRS:
    page()
    text(p, QtCore.QRectF(M, 14, W - 2 * M - 70, 38), pr['title'], 13, True)
    p.fillRect(QtCore.QRectF(W - M - 62, 18, 62, 20), QtGui.QColor(COL[pr['tag']]))
    text(p, QtCore.QRectF(W - M - 62, 20, 62, 16), pr['tag'], 9, True, '#ffffff', QtCore.Qt.AlignCenter)
    top, bottom = 56, H - 150
    left = QtCore.QRectF(M, top, (W - 2 * M - 12) / 2, bottom - top)
    right = QtCore.QRectF(M + left.width() + 12, top, left.width(), bottom - top)
    text(p, QtCore.QRectF(left.x(), top - 14, 300, 12), 'Notebook (matplotlib)', 8, True, '#555555')
    text(p, QtCore.QRectF(right.x(), top - 14, 300, 12), 'App, Data Processing, Offline (pyqtgraph)', 8, True, '#555555')

    def grid(items, box):
        n = len(items)
        if n == 1:
            cells = [box]
        elif n == 2:
            cells = [QtCore.QRectF(box.x(), box.y(), box.width(), box.height() / 2 - 3),
                     QtCore.QRectF(box.x(), box.y() + box.height() / 2 + 3, box.width(), box.height() / 2 - 3)]
        else:
            cw, ch = box.width() / 2 - 3, box.height() / 2 - 3
            cells = [QtCore.QRectF(box.x() + (k % 2) * (cw + 6), box.y() + (k // 2) * (ch + 6), cw, ch) for k in range(n)]
        for nm, c in zip(items, cells):
            base = appdir if nm.startswith('app_') else nbdir
            fit(p, img(os.path.join(base, nm + '.png')), c)
    grid(pr['nb'], left)
    grid(pr['ap'], right)
    text(p, QtCore.QRectF(M, bottom + 8, W - 2 * M, 140), pr['verdict'], 9.5)

# ------------------------------------------------------------------ last page: what could not be compared
page()
text(p, QtCore.QRectF(M, 22, W - 2 * M, 28), 'What was not compared, and the notebook\'s own problems', 16, True)
lines = ['Notebook cells that run on this recording and draw figures: ' +
         ', '.join(k for k, v in sorted(status.items(), key=lambda kv: int(kv[0])) if v[0] == 'ok' and v[1] > 0) + '.',
         'Cells that failed in the notebook\'s own code: ' + (
             '; '.join(f'cell {k}: {v[3]}' for k, v in sorted(status.items(), key=lambda kv: int(kv[0])) if v[0] != 'ok') or 'none') + '.',
         'Cell 138 (cluster adjacency summary) uses cluster_adj_df, which is defined nowhere in the notebook, so its figures cannot be reproduced.',
         'Interactive plotly figures (cells 118, 142, 147: spike rate over time, cross-correlation heat map, lead-lag explorer) are not rendered as images '
         'here; their numbers are checked (cross-correlation row on page 1).',
         'The notebook\'s rolling propagation index only accepts whole-minute windows (range() fails on a fraction), so a recording shorter than '
         'two minutes gives an empty plot. The comparison of the PI code is on synthetic spikes in the differential report.',
         'Figures the notebook draws that the app does not: the four minute-level noise-checker plots of cell 46 (neurality per minute, RMS power '
         'and peak per minute, structural features per minute, interpretation panel) and the label-count bar chart. The app shows the same numbers '
         'in its minute table and as per-window scores.',
         'Notebook quirks found while running it: cell 77 mixes sample indices and milliseconds (page "Spatial spike correlation"); '
         'cells 71/77/95/142/145 hard-code channel numbers and times of the lab\'s own device and had to be pointed at this recording\'s '
         'channels (22-30 of Port A) and 60 s; cell 136 passes the wrong number of positions for the bipolar footprint.',
         'Data: one 60 s recording, Port A. The noise checker labels the minute "neural_possible"; at a 0.5 SD threshold the detector returns about '
         '40 000 detections per channel, mostly noise peaks, so the cluster, firing-rate and footprint figures show what the code does with '
         'such detections, not typical neural data. A longer recording with clear spikes would be the better test for those pages.']
y = 62
for ln in lines:
    r = QtCore.QRectF(M + 14, y, W - 2 * M - 14, 70)
    br = p.boundingRect(r, int(QtCore.Qt.TextWordWrap), ln)
    p.setBrush(QtGui.QColor('#444444'))
    p.drawEllipse(QtCore.QPointF(M + 4, y + 7), 2.5, 2.5)
    text(p, r, ln, 10)
    y += int(max(br.height(), 16)) + 10
p.end()
print(out)
