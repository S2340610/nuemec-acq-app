"""Write Intan .rhs files (format 3.4, the layout Intan RHX writes) incrementally while recording.

Port A with n amplifier channels (16 or 32, named A-000...; several boards: all their channels, one board after
the other) and a Digital In group with DIGITAL-IN-01/02 (the board's TTL inputs; several boards: 01/02 board 1,
03/04 board 2, ...); no DC-amplifier, ADC or DAC data. Data are written in 128-sample blocks:
int32 timestamps, uint16 amplifier samples per channel, uint16 stimulation words per channel (all zero),
then one uint16 word per sample with the digital inputs (bit 0 = DIGITAL-IN-01, bit 1 = DIGITAL-IN-02).
A partial block at the end is dropped.
"""
import struct

import numpy as np

BLOCK = 128


def _qstring(s):
    b = s.encode('utf-16-le')
    return struct.pack('<I', len(b)) + b


def header(fs, nch, note, upper=7500.0, ndin=2):
    dsp = fs * np.log(1 / (1 - 2.0 ** -10)) / (2 * np.pi)  # DSP offset removal, index 10
    h = struct.pack('<Ihhf', 0xd69127ac, 3, 4, fs)
    h += struct.pack('<hffffffff', 1, dsp, 5.0, 1000.0, upper, dsp, 5.0, 1000.0, upper)
    h += struct.pack('<hff', 0, 1000.0, 1000.0)  # notch off, impedance test frequency
    h += struct.pack('<hh', 0, 0)                # amp settle mode, charge recovery mode
    h += struct.pack('<fff', 1e-6, 1e-9, 0.0)    # stim step, recovery current limit, target
    h += _qstring(note) + _qstring('') + _qstring('')
    h += struct.pack('<hh', 0, 14)               # DC amplifier data not saved, board mode
    h += _qstring('n/a')
    h += struct.pack('<h', 2)
    h += _qstring('Port A') + _qstring('A') + struct.pack('<hhh', 1, nch, nch)
    for c in range(nch):
        h += _qstring(f'A-{c:03d}') + _qstring(f'A-{c:03d}')
        h += struct.pack('<hhhhhhh', c, c, 0, 1, c % 16, c // 16, c // 16)  # chip 2 = stream 1
        h += struct.pack('<hhhh', 1, -70, 0, 0)
        h += struct.pack('<ff', 0.0, 0.0)
    h += _qstring('Digital In Ports') + _qstring('DIGITAL-IN') + struct.pack('<hhh', 1, ndin, 0)
    for c in range(ndin):
        h += _qstring(f'DIGITAL-IN-{c + 1:02d}') + _qstring(f'DIGITAL-IN-{c + 1:02d}')
        h += struct.pack('<hhhhhhh', c, c, 5, 1, 0, 0, 0)  # signal type 5 = board digital input
        h += struct.pack('<hhhh', 0, 0, 0, 0)
        h += struct.pack('<ff', 0.0, 0.0)
    return h


class RhsWriter:
    def __init__(self, path, fs, nch, note='', upper=7500.0, ndin=2):
        self.path, self.nch = path, nch
        self.f = open(path, 'wb')
        self.f.write(header(fs, nch, note, upper, ndin))
        self.pending = np.empty((0, nch), np.uint16)
        self.pending_din = np.empty(0, np.uint16)
        self.samples = 0
        self.dtype = np.dtype([('t', '<i4', BLOCK), ('amp', '<u2', (nch, BLOCK)), ('stim', '<u2', (nch, BLOCK)),
                               ('din', '<u2', BLOCK)])

    def write(self, x, din=None):
        """x: (n, nch) uint16 raw ADC values; din: (n,) digital-input bits (zeros if None)."""
        self.pending = np.concatenate([self.pending, x])
        self.pending_din = np.concatenate([self.pending_din, np.zeros(len(x), np.uint16) if din is None
                                           else np.asarray(din, np.uint16)])
        nb = len(self.pending) // BLOCK
        if not nb:
            return
        d = np.zeros(nb, self.dtype)
        d['t'] = (self.samples + np.arange(nb * BLOCK, dtype=np.int64)).reshape(nb, BLOCK)
        d['amp'] = self.pending[:nb * BLOCK].reshape(nb, BLOCK, self.nch).transpose(0, 2, 1)
        d['din'] = self.pending_din[:nb * BLOCK].reshape(nb, BLOCK)
        self.f.write(d.tobytes())
        self.samples += nb * BLOCK
        self.pending = self.pending[nb * BLOCK:]
        self.pending_din = self.pending_din[nb * BLOCK:]

    def close(self):
        self.f.close()
        return self.samples
