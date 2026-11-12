"""Read Intan .rhs files (traditional single-file format) a time window at a time (memory-mapped), for the
offline Data Processing. Works for the files this app writes and for Intan RHX / RHS recordings: amplifier
channels only (µV), the digital inputs and the stimulation channels are skipped."""
import os
import struct

import numpy as np

AMP, ADC, DAC, DIN, DOUT = 0, 3, 4, 5, 6
SPB = 128  # samples per data block


def _read_header(f):
    r = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))

    def qs():
        n, = r('I')
        return '' if n == 0xFFFFFFFF else f.read(n).decode('utf-16-le')

    magic, = r('I')
    if magic != 0xd69127ac:
        raise ValueError('not an Intan RHS file')
    r('hh')
    fs, = r('f')
    r('hffffffff')
    r('hff')
    r('hh')
    r('fff')
    [qs() for _ in range(3)]
    dc_saved, _ = r('hh')
    qs()
    ngroups, = r('h')
    chans = []
    for _ in range(ngroups):
        qs()
        qs()
        g_en, nch, _ = r('hhh')
        if g_en and nch:
            for _ in range(nch):
                native, custom = qs(), qs()
                native_order, _, stype, en, *_ = r('hhhhhhh')
                r('hhhh')
                r('ff')
                if en:
                    chans.append(dict(type=stype, name=custom or native, order=native_order))
    return dict(fs=fs, dc_saved=bool(dc_saved), chans=chans, size=f.tell())


class RhsFile:
    """fs, names (amplifier channels), n_samples, duration; read(start_s, dur_s) -> (n, channels) float32 µV."""

    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            h = _read_header(f)
        self.fs = float(h['fs'])
        by = lambda t: [c for c in h['chans'] if c['type'] == t]
        amp_c, adc_c, dac_c, din_c, dout_c = by(AMP), by(ADC), by(DAC), by(DIN), by(DOUT)
        self.names = [c['name'] for c in amp_c]
        na = len(amp_c)
        if not na:
            raise ValueError('the file has no amplifier channels')
        fields = [('t', '<i4', SPB), ('amp', '<u2', (na, SPB))]
        if h['dc_saved']:
            fields.append(('dc', '<u2', (na, SPB)))
        fields.append(('stim', '<u2', (na, SPB)))
        if adc_c:
            fields.append(('adc', '<u2', (len(adc_c), SPB)))
        if dac_c:
            fields.append(('dac', '<u2', (len(dac_c), SPB)))
        if din_c:
            fields.append(('din', '<u2', SPB))
        if dout_c:
            fields.append(('dout', '<u2', SPB))
        self.block = np.dtype(fields)
        nblocks = (os.path.getsize(path) - h['size']) // self.block.itemsize
        if nblocks == 0:
            raise ValueError('the file has no data blocks (one-file-per-signal-type recordings are not supported)')
        self.d = np.memmap(path, dtype=self.block, mode='r', offset=h['size'], shape=(nblocks,))
        self.n_samples = nblocks * SPB

    @property
    def duration(self):
        return self.n_samples / self.fs

    def read(self, start_s=0.0, dur_s=None):
        a = int(max(0.0, start_s) * self.fs)
        b = self.n_samples if not dur_s else min(self.n_samples, a + int(dur_s * self.fs))
        return self.read_samples(a, b)

    def read_samples(self, a, b):
        """Samples a .. b-1 (absolute sample indices) as (n, ch) float32 µV: the long-recording mode reads the
        file in consecutive chunks this way, so no sample is skipped or read twice."""
        a, b = max(0, int(a)), min(self.n_samples, int(b))
        if b <= a:
            return np.zeros((0, len(self.names)), np.float32)
        b0, b1 = a // SPB, -(-b // SPB)
        amp = np.asarray(self.d['amp'][b0:b1])                       # (blocks, ch, SPB) uint16
        x = amp.transpose(0, 2, 1).reshape(-1, amp.shape[1])         # (samples, ch)
        x = x[a - b0 * SPB:b - b0 * SPB].astype(np.float32)
        x -= 32768
        x *= 0.195
        return x


class ParquetFile:
    """One port of a recording saved as parquet (the VN epilepsy data): shaped like RhsFile, so the Data
    Processing window opens it the same way. Columns ch_24 ... ch_31 hold µV (float32) at a fixed rate, plus
    'seconds' and 'time'; the port is not in the columns, so it is read from the file name ("... Port B.parquet").
    The file is read one row group (about 52 s) at a time, so a long recording never has to fit in memory."""

    def __init__(self, path):
        import re
        import pyarrow.parquet as pq                     # imported here: only needed for parquet files
        self.path = path
        self.pf = pq.ParquetFile(path)
        cols = [c for c in self.pf.schema_arrow.names if c.startswith('ch_')]
        if not cols:
            raise ValueError("no 'ch_' columns: this does not look like a recording")
        m = re.search(r'Port ([A-Z])', os.path.basename(path))
        self.cols = cols
        self.names = [f'{m.group(1)}-{int(c[3:]):03d}' if m else c for c in cols]      # ch_24 -> B-024
        t = self.pf.read_row_group(0, columns=['seconds']).column(0).to_numpy()[:2]
        self.fs = float(round(1.0 / (t[1] - t[0])))                                    # sample step of 'seconds'
        sizes = [self.pf.metadata.row_group(i).num_rows for i in range(self.pf.num_row_groups)]
        self.starts = np.concatenate([[0], np.cumsum(sizes)])
        self.n_samples = int(self.starts[-1])
        self._g = (-1, None)                                                           # last row group read

    @property
    def duration(self):
        return self.n_samples / self.fs

    def _group(self, i):
        if self._g[0] != i:
            tb = self.pf.read_row_group(i, columns=self.cols)
            self._g = (i, np.column_stack([tb.column(c).to_numpy() for c in self.cols]).astype(np.float32))
        return self._g[1]

    def read(self, start_s=0.0, dur_s=None):
        a = int(max(0.0, start_s) * self.fs)
        b = self.n_samples if not dur_s else min(self.n_samples, a + int(dur_s * self.fs))
        return self.read_samples(a, b)

    def read_samples(self, a, b):
        """Samples a .. b-1 as (n, ch) float32 µV."""
        a, b = max(0, int(a)), min(self.n_samples, int(b))
        if b <= a:
            return np.zeros((0, len(self.names)), np.float32)
        out = []
        for i in range(int(np.searchsorted(self.starts, a, 'right')) - 1, int(np.searchsorted(self.starts, b, 'left'))):
            g0 = int(self.starts[i])
            out.append(self._group(i)[max(a, g0) - g0:min(b, int(self.starts[i + 1])) - g0])
        return out[0] if len(out) == 1 else np.concatenate(out)
