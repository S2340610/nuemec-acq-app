"""Per-channel signal-quality checks on the last second of data.

States, in order of severity:
  FLAT       wideband rms below 1 µV: amplifier off, broken lead or shorted input
  SATURATED  over 0.1% of samples at the ADC rails (±6.39 mV)
  MAINS      50 Hz component above 100 µV rms: poor grounding/reference or floating input
  NOISY      300-5000 Hz rms (mains removed) above 10 µV
  OK
"""
import numpy as np
from scipy import signal

UV = 0.195
FLAT_UV, MAINS_UV, NOISY_UV = 1.0, 100.0, 10.0


class Quality:
    def __init__(self, fs):
        self.fs = fs
        self.sos = signal.butter(4, [300, min(5000, 0.45 * fs)], 'bandpass', fs=fs, output='sos')  # < Nyquist
        notch = [signal.tf2sos(*signal.iirnotch(f, 30, fs)) for f in (50, 100, 150, 200, 250)]
        self.notch = np.concatenate(notch)

    def assess(self, raw):
        """raw: (n, nch) uint16, ideally 1 s. Returns a list of dicts, one per channel."""
        x = (raw.astype(np.float64) - 32768) * UV
        x -= x.mean(0)
        wide = np.sqrt((x ** 2).mean(0))
        n = len(x)
        t = np.arange(n) / self.fs
        mains = np.abs(2 / n * (x * np.exp(-2j * np.pi * 50 * t)[:, None]).sum(0)) / np.sqrt(2)
        y = signal.sosfiltfilt(self.sos, signal.sosfiltfilt(self.notch, x, axis=0), axis=0)
        trim = min(n // 10, int(0.02 * self.fs))
        spike = np.sqrt((y[trim:n - trim] ** 2).mean(0))
        sat = ((raw < 30) | (raw > 65505)).mean(0)
        out = []
        for c in range(x.shape[1]):
            if wide[c] < FLAT_UV:
                state = 'FLAT'
            elif sat[c] > 0.001:
                state = 'SATURATED'
            elif mains[c] > MAINS_UV:
                state = 'MAINS'
            elif spike[c] > NOISY_UV:
                state = 'NOISY'
            else:
                state = 'OK'
            out.append(dict(wide=wide[c], spike=spike[c], mains=mains[c], sat=sat[c], state=state))
        return out
