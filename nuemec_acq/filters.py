"""User-configurable software filter (like Intan RHX's): high-pass, low-pass, notch with harmonics.

One FilterSpec drives the display traces, spike detection (Spike Scope, ISI, PSTH) and the spectra, so
every view shows the same signal. Filters are causal IIR (as in RHX) applied as second-order sections;
recordings are always saved unfiltered.
"""
from dataclasses import dataclass, replace

import numpy as np
from PySide6 import QtCore, QtWidgets
from scipy import signal

TYPES = ['Butterworth', 'Bessel', 'Chebyshev I (0.5 dB)']


@dataclass
class FilterSpec:
    hp_hz: float = 0.0      # 0 = off
    hp_order: int = 2
    lp_hz: float = 0.0      # 0 = off
    lp_order: int = 4
    kind: str = 'Butterworth'
    notch_hz: float = 0.0   # 0 = off, else 50 or 60
    notch_harmonics: int = 3
    notch_q: float = 30.0

    def problem(self, fs=20000):
        """Why part of this filter is ignored, or '' if it is all used."""
        if self.lp_hz and self.hp_hz and self.lp_hz <= self.hp_hz:
            return 'low-pass ignored: it must be above the high-pass'
        if self.lp_hz and self.lp_hz >= 0.49 * fs:
            return f'low-pass ignored: must be below {0.49 * fs:.0f} Hz at {fs / 1000:g} kHz sampling'
        if self.hp_hz and self.hp_hz >= 0.45 * fs:
            return f'high-pass ignored: must be below {0.45 * fs:.0f} Hz'
        return ''

    def describe(self):
        parts = []
        if self.hp_hz:
            parts.append(f'HP {self.hp_hz:g} Hz (order {self.hp_order})')
        if self.lp_hz and not (self.hp_hz and self.lp_hz <= self.hp_hz):
            parts.append(f'LP {self.lp_hz:g} Hz (order {self.lp_order})')
        if self.notch_hz:
            parts.append(f'notch {self.notch_hz:g} Hz ×{self.notch_harmonics}')
        return (', '.join(parts) + f', {self.kind.split()[0]}') if parts else 'wideband (no filter)'

    def sos(self, fs):
        """Second-order sections for this filter at sample rate fs, or None for no filtering."""
        nyq = fs / 2
        out = []

        def design(order, wn, btype):
            if self.kind.startswith('Bessel'):
                return signal.bessel(order, wn, btype, fs=fs, output='sos', norm='phase')
            if self.kind.startswith('Chebyshev'):
                return signal.cheby1(order, 0.5, wn, btype, fs=fs, output='sos')
            return signal.butter(order, wn, btype, fs=fs, output='sos')

        if self.hp_hz and 0 < self.hp_hz < 0.45 * fs:
            out.append(design(self.hp_order, self.hp_hz, 'highpass'))
        if self.lp_hz and self.lp_hz < 0.49 * fs and (not self.hp_hz or self.lp_hz > self.hp_hz):
            out.append(design(self.lp_order, self.lp_hz, 'lowpass'))
        if self.notch_hz:
            for k in range(1, self.notch_harmonics + 1):
                f0 = k * self.notch_hz
                if f0 < 0.95 * nyq:
                    out.append(signal.tf2sos(*signal.iirnotch(f0, self.notch_q, fs)))
        return np.concatenate(out) if out else None


PRESETS = {
    'Wideband': FilterSpec(),
    'LFP (1–300 Hz)': FilterSpec(hp_hz=1, hp_order=2, lp_hz=300, lp_order=4),
    'Spikes (300–6000 Hz)': FilterSpec(hp_hz=300, hp_order=2, lp_hz=6000, lp_order=2),
    'Spikes, Bessel (no ringing)': FilterSpec(hp_hz=250, hp_order=2, lp_hz=7500, lp_order=4, kind='Bessel'),
    'EMG / ENG (100–3000 Hz)': FilterSpec(hp_hz=100, hp_order=2, lp_hz=3000, lp_order=4),
}


class FilterBox(QtWidgets.QGroupBox):
    """Preset + custom controls; emits changed(FilterSpec)."""
    changed = QtCore.Signal(object)

    def __init__(self):
        super().__init__('Filter (display + analysis; also recordings when Save: filtered)')
        g = QtWidgets.QGridLayout(self)
        g.setContentsMargins(6, 4, 6, 4)
        self.preset = QtWidgets.QComboBox()
        self.preset.addItems(list(PRESETS) + ['Custom'])
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(TYPES)

        def spin(lo, hi, val, step, suffix, dec=0):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setSingleStep(step)
            s.setValue(val)
            s.setSuffix(suffix)
            s.setSpecialValueText('off')  # shown at the minimum (0)
            return s

        def ispin(lo, hi, val):
            s = QtWidgets.QSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            return s

        self.hp = spin(0, 10000, 0, 10, ' Hz', 1)
        self.hp_order = ispin(1, 8, 2)
        self.lp = spin(0, 15000, 0, 100, ' Hz')
        self.lp_order = ispin(1, 8, 4)
        self.notch = QtWidgets.QComboBox()
        self.notch.addItems(['off', '50 Hz', '60 Hz'])
        self.harm = ispin(1, 20, 3)
        self.q = spin(1, 200, 30, 5, '')
        self.q.setSpecialValueText('')
        rows = [('Preset', self.preset, 'Type', self.kind),
                ('High-pass', self.hp, 'order', self.hp_order),
                ('Low-pass', self.lp, 'order', self.lp_order),
                ('Notch', self.notch, 'harmonics', self.harm)]
        for r, (a, wa, b, wb) in enumerate(rows):
            g.addWidget(QtWidgets.QLabel(a), r, 0)
            g.addWidget(wa, r, 1)
            g.addWidget(QtWidgets.QLabel(b), r, 2)
            g.addWidget(wb, r, 3)
        g.addWidget(QtWidgets.QLabel('notch Q'), 4, 2)
        g.addWidget(self.q, 4, 3)
        self.desc = QtWidgets.QLabel()
        self.desc.setStyleSheet('color: gray')
        self.desc.setWordWrap(True)     # a one-line label would set the minimum width of the whole panel
        g.addWidget(self.desc, 4, 0, 1, 2)
        self.preset.currentTextChanged.connect(self._preset)
        for w in (self.kind, self.notch):
            w.currentIndexChanged.connect(self._edited)
        for w in (self.hp, self.hp_order, self.lp, self.lp_order, self.harm, self.q):
            w.valueChanged.connect(self._edited)
        self._loading = False
        self.preset.setCurrentText('Spikes (300–6000 Hz)')
        self._preset(self.preset.currentText())

    def spec(self):
        return FilterSpec(hp_hz=self.hp.value(), hp_order=self.hp_order.value(), lp_hz=self.lp.value(),
                          lp_order=self.lp_order.value(), kind=self.kind.currentText(),
                          notch_hz=[0, 50, 60][self.notch.currentIndex()], notch_harmonics=self.harm.value(),
                          notch_q=self.q.value())

    def _preset(self, name):
        if name not in PRESETS:
            return
        notch = self.notch.currentIndex()  # keep the user's notch choice across presets
        p = replace(PRESETS[name], notch_hz=[0, 50, 60][notch], notch_harmonics=self.harm.value(),
                    notch_q=self.q.value())
        self._loading = True
        self.hp.setValue(p.hp_hz)
        self.hp_order.setValue(p.hp_order)
        self.lp.setValue(p.lp_hz)
        self.lp_order.setValue(p.lp_order)
        self.kind.setCurrentText(p.kind)
        self._loading = False
        self._emit()

    def _edited(self, *_):
        if self._loading:
            return
        s = self.spec()
        match = [n for n, p in PRESETS.items()
                 if (p.hp_hz, p.hp_order, p.lp_hz, p.lp_order, p.kind) == (s.hp_hz, s.hp_order, s.lp_hz, s.lp_order, s.kind)]
        self.preset.blockSignals(True)
        self.preset.setCurrentText(match[0] if match else 'Custom')
        self.preset.blockSignals(False)
        self._emit()

    def set_fs(self, fs):
        self.fs = fs
        self._emit()

    def _emit(self):
        s = self.spec()
        bad = s.problem(getattr(self, 'fs', 20000))
        self.desc.setText(f'⚠ {bad}' if bad else s.describe())
        self.desc.setStyleSheet('color: #e53935' if bad else 'color: gray')
        self.changed.emit(s)
