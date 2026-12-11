"""Data sources: the Pico 2 running intan_record firmware over USB, over an FTDI UM232H (USB 2.0 high-speed,
FIFO build of the firmware), or through the ESP32-C5 Wi-Fi bridge (c5_bridge), or a simulator; or several Pico + UM232H boards at once
(MultiSource: their channels side by side).

Both run a background thread and hand over chunks of (raw, din) through a queue: raw (n, channels) uint16
ADC values (µV = 0.195 x (value - 32768)) and din (n,) uint8 digital inputs (bit 0 = TTL in 1,
bit 1 = TTL in 2), plus a dict of link statistics. The channel count
(16 for one RHS2116, 32 for two) and the sample rate come from the device: `nch` and `fs` are None
until the first packet arrives.
"""
import os
import queue
import socket
import struct
import sys
import threading
import time

import numpy as np
import serial
from serial.tools import list_ports

from . import codec

PICO_VID = 0x2E8A
FTDI_VID, FT232H_PID = 0x0403, 0x6014  # UM232H in 245 FIFO mode, wired to the Pico's GP0-12
FIFO = 'ftdi:'  # device list entry: 'ftdi:<serial number>'
MULTI = 'multi:'  # device list entry: 'multi:<serial>,<serial>,...' = every UM232H board together
ESPRESSIF_VID = 0x303A  # XIAO ESP32-C5 with c5_direct: over USB it speaks the Pico's protocol
PKT_S = 64
PKT_HDR = struct.Struct('<4IHH')  # magic, first sample index, link errors, packets dropped, channels, fs
MAGIC = struct.pack('<I', 0x52545349)  # "ISTR"
SIM16, SIM32 = 'Simulator 16 ch (no hardware)', 'Simulator 32 ch (no hardware)'
WIFI = 'wifi'
BRIDGE = ('192.168.4.1', 5001)  # c5_bridge access point "Nuemec-C5"


def find_devices():
    """Pico ports, ESP32-C5 (c5_direct) ports, the Wi-Fi bridge, then the simulators.
    Each entry: (label, port or source name)."""
    found = list_ports.comports()
    sns = find_um232h()
    ports = [(f'Pico 2 via UM232H, USB 2.0 high-speed (32 ch @ 20 kHz) – {sn}', FIFO + sn) for sn in sns]
    if len(sns) > 1:  # all boards together: board 1 first (A-000...), the next board's channels follow
        ports.append((f'{len(sns)} boards together, Pico 2 via UM232H (up to {32 * len(sns)} ch) – '
                      + ' + '.join(sns), MULTI + ','.join(sns)))
    ports += [(f'Pico 2 – {p.device}', p.device) for p in found if p.vid == PICO_VID]
    ports += [(f'ESP32-C5 direct, USB (32 ch: max 15 kHz) – {p.device}', p.device) for p in found if p.vid == ESPRESSIF_VID]
    return ports + [('Wi-Fi (ESP32-C5 bridge or direct) – join "Nuemec-C5" first', WIFI), (SIM16, SIM16), (SIM32, SIM32)]


def _libusb():
    """pyftdi talks to the FT232H through libusb (the Mac's own FTDI serial driver stalls at these rates). Load
    libusb from the packaged app (next to the executable) or Homebrew; pyusb keeps it for pyftdi."""
    import usb.backend.libusb1
    for d in (getattr(sys, '_MEIPASS', ''), '/opt/homebrew/lib', '/usr/local/lib'):
        for name in ('libusb-1.0.0.dylib', 'libusb-1.0.dylib'):
            path = os.path.join(d, name)
            if d and os.path.exists(path) and usb.backend.libusb1.get_backend(find_library=lambda _, p=path: p):
                break
        else:
            continue
        break
    from pyftdi.ftdi import Ftdi
    return Ftdi


def find_um232h():
    """Serial numbers of the FT232H modules attached (none if pyftdi or libusb is missing)."""
    try:
        Ftdi = _libusb()
        from pyftdi.usbtools import UsbTools
        return sorted(d.sn or '' for d, _ in UsbTools.find_all([(FTDI_VID, FT232H_PID)]))
    except Exception:
        return []


def upper_cutoff(fs):
    """Amplifier upper cutoff the firmware programs for this sample rate (Hz)."""
    return 7500.0 if fs >= 20000 else 5000.0 if fs >= 15000 else 3000.0


class Source:
    def __init__(self):
        self.q = queue.Queue()
        self.stats = dict(link_errors=0, dropped=0, gaps=0, mbps=0.0, ratio=1.0, crc_fail=0, message='')
        self.nch = self.fs = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def read(self):
        """All queued data as (raw (n, channels) uint16, din (n,) uint8)."""
        chunks = []
        while True:
            try:
                chunks.append(self.q.get_nowait())
            except queue.Empty:
                break
        if not chunks:
            return np.empty((0, self.nch or 0), np.uint16), np.empty(0, np.uint8)
        n = chunks[-1][0].shape[1]
        keep = [c for c in chunks if c[0].shape[1] == n]
        return np.concatenate([c[0] for c in keep]), np.concatenate([c[1] for c in keep])

    @property
    def alive(self):
        return self._thread is not None and self._thread.is_alive()


class PicoSource(Source):
    """The Pico over USB serial. Subclasses replace the transport (_open/_write/_read/_flush_input/_close)."""
    go = None  # MultiSource: a barrier, so every board gets "streamz" at the same moment

    def __init__(self, port, fs=None):
        super().__init__()
        self.port, self.want_fs = port, fs

    # ----- transport: USB serial -----
    # A serial port has little buffering in the OS, unlike a UDP socket. If nothing reads it for a few tens of
    # ms (the decoder busy, or the GUI holding the GIL), USB stalls and the device falls behind. So a thread
    # does nothing but drain the port into a queue.
    def _open(self):
        try:
            self.s = serial.Serial(self.port, 115200, timeout=0.2)
        except serial.SerialException as e:
            self.stats['message'] = f'cannot open {self.port}: {e}'
            return False
        self.rxq = queue.Queue()
        self._pump_stop = threading.Event()
        self._pump = threading.Thread(target=self._drain, daemon=True)
        self._pump.start()
        return True

    def _drain(self):
        while not self._pump_stop.is_set():
            try:
                d = self.s.read(self.s.in_waiting or 1)
            except (serial.SerialException, OSError, TypeError):
                break
            if d:
                self.rxq.put(d)

    def _write(self, b):
        self.s.write(b)

    def _read(self):
        try:
            out = [self.rxq.get(timeout=0.2)]
        except queue.Empty:
            return b''
        try:
            while True:
                out.append(self.rxq.get_nowait())
        except queue.Empty:
            pass
        return b''.join(out)

    def _flush_input(self):
        time.sleep(0.05)
        try:
            while True:
                self.rxq.get_nowait()
        except queue.Empty:
            pass

    def _close(self):
        self._pump_stop.set()
        try:
            self.s.write(b'x')  # any byte ends the firmware's stream mode
            self._pump.join(timeout=1)
            self.s.close()
        except serial.SerialException:
            pass

    def _run(self):
        if not self._open():
            return
        # Stop any stream still running from an earlier session, then set the rate and wait for the
        # firmware to confirm it before streaming
        self._write(b'x\n')
        time.sleep(0.4)
        self._flush_input()
        if self.want_fs:
            self._write(f'fs {int(self.want_fs)}\n'.encode())  # firmware reprograms the chips and restarts
            reply, t0 = b'', time.perf_counter()
            while b' Hz' not in reply and time.perf_counter() - t0 < 4:
                reply += self._read()
            self._text(reply)
            if f'@ {int(self.want_fs)} Hz'.encode() not in reply:
                self.stats['message'] = f'the device did not confirm {int(self.want_fs)} Hz: {reply[-120:]!r}'
        self._flush_input()
        if self.go is not None:
            try:
                self.go.wait(10)
            except threading.BrokenBarrierError:
                pass
        self._write(b'streamz\n')  # losslessly compressed; every block is CRC-checked after decoding
        buf = bytearray()
        expected = None
        t_rate, n_rate = time.perf_counter(), 0
        wire = raw = 0
        last_data = time.perf_counter()
        try:
            while not self._stop.is_set():
                chunk = self._read()
                if chunk:
                    buf += chunk
                    n_rate += len(chunk)
                now = time.perf_counter()
                if now - t_rate >= 1:
                    self.stats['mbps'] = n_rate * 8 / (now - t_rate) / 1e6
                    t_rate, n_rate = now, 0
                if now - last_data > 3:
                    self.stats['message'] = ('no data from the device – is the firmware flashed, '
                                             '±7 V on and the headstage connected?')
                while len(buf) >= codec.HDR.size:
                    i = buf.find(codec.MAGIC)
                    if i < 0:
                        self._text(bytes(buf[:-3]))
                        del buf[:-3]
                        break
                    if i:
                        self._text(bytes(buf[:i]))
                        del buf[:i]
                        continue
                    r = codec.parse(buf)
                    if r is None:
                        break  # need more bytes
                    size, h, data = r
                    del buf[:size]
                    if isinstance(data, str):
                        continue  # not a real header
                    nch, fs, sidx = h['nch'], h['fs'], h['sidx']
                    wire += size
                    raw += h['raw_bytes']
                    self.stats['ratio'] = raw / wire
                    self.stats.update(link_errors=h['link_errors'], dropped=h['dropped'])
                    if data is None:  # CRC mismatch: never pass on wrong samples; becomes a gap
                        self.stats['crc_fail'] += 1
                        continue
                    if (nch, fs) != (self.nch, self.fs):
                        # with other boards, blocks lost at the very start must also become a gap (sample counts
                        # are matched across boards); a large first index is a packet of an old stream, not a loss
                        first = self.go is not None and self.nch is None and sidx < fs
                        self.nch, self.fs, expected = nch, fs, 0 if first else None
                    if expected is not None and sidx > expected:  # lost blocks: fill with baseline
                        gap = sidx - expected
                        self.stats['gaps'] += gap // PKT_S
                        self.q.put((np.full((gap, nch), 32768, np.uint16), np.zeros(gap, np.uint8)))
                    if expected is None or sidx >= expected:
                        self.q.put(data)  # (samples, din)
                        expected = sidx + PKT_S
                    last_data = now
                    if self.stats['message'].startswith('no data'):
                        self.stats['message'] = ''
        finally:
            self._close()

    def _text(self, b):
        """Keep the firmware's last text line (e.g. start-up report or NO CHIP warning)."""
        lines = [ln.strip() for ln in b.decode('ascii', errors='ignore').splitlines()
                 if len(ln.strip()) > 3 and ln.strip().isprintable()]
        if lines:
            self.stats['message'] = lines[-1][:160]


class FifoSource(PicoSource):
    """The Pico (FIFO build of intan_record) through an FTDI UM232H: the same commands and stream as over the
    Pico's USB, carried by USB 2.0 high-speed, so 32 ch @ 20 kHz fits with room to spare (the FIFO runs at
    ~2.8 MB/s). A thread drains the chip into a queue, as for USB serial."""

    def __init__(self, serial_number, fs=None):
        super().__init__(f'UM232H {serial_number}', fs)
        self.sn = serial_number

    def _open(self):
        try:
            Ftdi = _libusb()
            self.f = Ftdi()
            self.f.open(FTDI_VID, FT232H_PID, serial=self.sn or None)
            self.f.set_bitmode(0, Ftdi.BitMode.RESET)  # the mode the EEPROM sets: 245 FIFO
            self.f.set_latency_timer(2)                # short replies arrive within 2 ms
            self.f.read_data_set_chunksize(1 << 17)
            self.f.purge_buffers()
        except Exception as e:
            self.stats['message'] = f'cannot open the UM232H {self.sn}: {e}'
            return False
        self.rxq = queue.Queue()
        self._pump_stop = threading.Event()
        self._pump = threading.Thread(target=self._drain, daemon=True)
        self._pump.start()
        return True

    def _drain(self):
        while not self._pump_stop.is_set():
            try:
                d = self.f.read_data(1 << 17)
            except Exception as e:
                self.stats['message'] = f'UM232H read failed (unplugged?): {e}'
                break
            if d:
                self.rxq.put(bytes(d))

    def _write(self, b):
        try:
            self.f.write_data(b)
        except Exception as e:  # the chip's receive buffer full: the Pico is not reading commands
            self.stats['message'] = f'UM232H write failed: {e}'

    def _close(self):
        self._write(b'x\n')  # ends the firmware's stream mode; keep draining so it sees it
        time.sleep(0.3)
        self._pump_stop.set()
        self._pump.join(timeout=2)
        try:
            self.f.close()
        except Exception:
            pass


class WifiSource(PicoSource):
    """Wi-Fi: the Pico through the ESP32-C5 bridge (c5_bridge), or the ESP32-C5 reading the headstage itself
    (c5_direct). Both speak the same protocol. The same commands and stream as over USB,
    carried in numbered UDP datagrams. Missing datagrams are requested again from the bridge's 5.9 MB
    PSRAM ring; a datagram still missing after `give_up` seconds is skipped (the decoder then sees a gap)."""
    give_up = 3.0  # the bridge keeps ~6 s of datagrams

    def __init__(self, fs=None, addr=BRIDGE):
        super().__init__('Wi-Fi bridge', fs)
        self.addr = addr

    def _open(self):
        self.u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.u.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        self.u.settimeout(0.02)
        self.next = None        # next datagram number to deliver
        self.pend = {}          # out-of-order datagrams waiting for a missing one
        self.asked = {}         # missing datagram -> when it was last requested
        self.missing_since = None
        self.last_hello = 0.0
        self.last_rx = self.last_out = None
        self.stats.update(resent=0, lost=0, bridge='', stalls=0, longest_stall=0.0, longest_silence=0.0,
                          stall_log=[])
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 3:
            self._hello()
            try:
                d = self.u.recv(2048)
            except (socket.timeout, OSError):
                time.sleep(0.2)
                continue
            self._take(d)
            return True
        self.stats['message'] = ('no answer from the Wi-Fi bridge: join the "Nuemec-C5" Wi-Fi network '
                                 '(password nuemec-test) and check the XIAO is powered')
        return False

    def _hello(self):
        try:
            self.u.sendto(b'H', self.addr)
        except OSError:
            pass
        self.last_hello = time.perf_counter()

    def _write(self, b):
        self.u.sendto(b'C' + b, self.addr)

    def _flush_input(self):
        self.pend.clear()
        self.asked.clear()
        self.next = None
        self.missing_since = None
        try:
            while True:
                self.u.recv(2048)
        except (socket.timeout, OSError):
            pass

    def _close(self):
        try:
            self.u.sendto(b'Cx\n', self.addr)
            self.u.close()
        except OSError:
            pass

    def _take(self, d):
        now = time.perf_counter()
        if self.last_rx is not None:  # longest time with nothing at all from the bridge (radio outage)
            self.stats['longest_silence'] = max(self.stats['longest_silence'], now - self.last_rx)
        self.last_rx = now
        if d[:1] == b'S':
            self.stats['bridge'] = d[8:].decode(errors='ignore').strip()
        elif d[:1] == b'D' and len(d) >= 8:
            n, seq = struct.unpack_from('<HI', d, 2)
            if self.next is None:
                self.next = seq
            if seq >= self.next:
                self.pend[seq] = d[8:8 + n]

    def _note_stall(self, now):
        """Called when data flows again: log a pause of more than 0.2 s in the delivered stream."""
        if self.last_out is not None and self.fs is not None:  # streaming
            gap = now - self.last_out
            if gap > 0.2:
                st = self.stats
                st['stalls'] += 1
                st['longest_stall'] = max(st['longest_stall'], gap)
                st['stall_log'] = (st['stall_log'] + [(round(time.time() - gap, 2), round(gap, 3))])[-200:]
        self.last_out = now

    def _read(self):
        """Bytes of the stream in order, as far as they are complete (waits up to ~0.1 s)."""
        out = bytearray()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.1:
            try:
                self._take(self.u.recv(2048))
                self.u.setblocking(False)  # then take everything already queued without waiting
                try:
                    for _ in range(2000):
                        self._take(self.u.recv(2048))
                except (BlockingIOError, OSError):
                    pass
                self.u.settimeout(0.02)
            except (socket.timeout, OSError):
                pass
            n0 = len(out)
            while self.next is not None and self.next in self.pend:
                out += self.pend.pop(self.next)
                self.asked.pop(self.next, None)
                self.next += 1
            now = time.perf_counter()
            if len(out) > n0:
                self._note_stall(now)
            if now - self.last_hello > 1.0:
                self._hello()
            if self.pend:  # something after a hole: ask for each missing datagram, then give up
                if self.missing_since is None:
                    self.missing_since = now
                if now - self.missing_since > self.give_up:
                    skip_to = min(self.pend)
                    self.stats['lost'] += skip_to - self.next
                    for q in range(self.next, skip_to):
                        self.asked.pop(q, None)
                    self.next, self.missing_since = skip_to, None
                else:
                    # every hole at once (oldest first), but each one again only after 0.1 s, so repeats
                    # still in flight aren't asked for twice
                    hole = [q for q in range(self.next, max(self.pend))
                            if q not in self.pend and now - self.asked.get(q, -1.0) > 0.1][:350]
                    if hole:
                        self.u.sendto(b'R' + struct.pack(f'<{len(hole)}I', *hole), self.addr)
                        self.stats['resent'] += len(hole)
                        for q in hole:
                            self.asked[q] = now
            else:
                self.missing_since = None
            if len(out) > 32768:
                break
        return bytes(out)


class MultiSource(Source):
    """Several boards at once (each a Pico + UM232H): their channels side by side in the order given (board 1
    first: A-000..., the next board's channels follow), the TTL inputs of board k (0, 1, ...) on bits 2k and 2k+1.
    All boards get "streamz" at the same moment and samples are matched by count from there (lost blocks are
    filled with baseline on each board, so counts stay matched). The boards are NOT sample-synchronous: each Pico
    runs on its own crystal, so they start a few ms apart and drift by tens of ppm (~0.1 s per hour). Timing
    across boards needs a TTL pulse wired to every board (saved per board) to realign it."""

    def __init__(self, parts):
        super().__init__()
        self.parts = parts
        self.names = [getattr(p, 'sn', f'board {i + 1}') for i, p in enumerate(parts)]
        self.go = threading.Barrier(len(parts))
        for p in parts:
            p.go = self.go
        self.ndin = 2 * len(parts)  # TTL inputs saved: 2 per board
        self.ports = None           # channels of each board, once all are streaming

    def start(self):
        for p in self.parts:
            p.start()
        super().start()

    def stop(self):
        self.go.abort()
        for p in self.parts:
            p._stop.set()  # all boards at once, then wait at most as long as for one board
        super().stop()
        end = time.perf_counter() + 2
        for p in self.parts:
            if p._thread:
                p._thread.join(timeout=max(0.0, end - time.perf_counter()))

    def _run(self):
        held = [(np.empty((0, 0), np.uint16), np.empty(0, np.uint8)) for _ in self.parts]
        dt = np.uint8 if len(self.parts) <= 4 else np.uint16
        st = self.stats
        while not self._stop.wait(0.01):
            for i, p in enumerate(self.parts):
                raw, din = p.read()
                if len(raw):
                    r0, d0 = held[i]
                    held[i] = ((np.concatenate([r0, raw]), np.concatenate([d0, din])) if r0.shape[1] == raw.shape[1]
                               else (raw, din))  # first data, or the board changed its channels: start again
            ps = [p.stats for p in self.parts]
            for k in ('link_errors', 'dropped', 'gaps', 'crc_fail', 'mbps'):
                st[k] = sum(s[k] for s in ps)
            st['ratio'] = sum(s['ratio'] for s in ps) / len(ps)
            st['message'] = '  |  '.join(f'{n}: {s["message"]}' for n, s in zip(self.names, ps) if s['message'])
            if not all(p.alive for p in self.parts):
                break  # a board stopped (cannot open, unplugged): its message says why
            if any(p.nch is None for p in self.parts):
                continue
            if len({p.fs for p in self.parts}) > 1:
                st['message'] = 'the boards report different sample rates: ' + st['message']
                continue
            n = min(len(h[0]) for h in held)
            if not n:
                continue
            raw = np.concatenate([h[0][:n] for h in held], axis=1)
            din = np.zeros(n, dt)
            for i, h in enumerate(held):
                din |= h[1][:n].astype(dt) << dt(2 * i)
            self.ports = [h[0].shape[1] for h in held]
            self.fs = self.parts[0].fs
            self.nch = raw.shape[1]  # last: the window reconfigures once nch is set
            self.q.put((raw, din))
            held = [(h[0][n:], h[1][n:]) for h in held]


class SimSource(Source):
    """Synthetic headstage: mains pickup, amplifier noise, spikes on a few channels, one dead channel."""

    def __init__(self, nch=16, fs=None):
        super().__init__()
        self.sim_nch, self.sim_fs = nch, int(fs or (20000 if nch == 16 else 15000))

    def _run(self):
        nch, fs = self.sim_nch, self.sim_fs
        rng = np.random.default_rng()
        t0, n = time.perf_counter(), 0
        spike = -80 * np.exp(-((np.arange(40) - 10) / 4.0) ** 2) + 30 * np.exp(-((np.arange(40) - 22) / 8.0) ** 2)
        mains = rng.uniform(5, 60, nch)
        mains[3] = 2000  # one noisy channel
        self.nch, self.fs = nch, fs
        period, width = fs // 2, int(0.01 * fs)  # TTL in 1: a 10 ms pulse every 0.5 s ("stimulus")
        while not self._stop.is_set():
            target = int((time.perf_counter() - t0) * fs)
            k = target - n
            if k < 256:
                time.sleep(0.005)
                continue
            idx = n + np.arange(k)
            t = idx / fs
            x = rng.normal(0, 2.5, (k, nch)) + mains * np.sin(2 * np.pi * 50 * t)[:, None]
            since = idx % period  # samples since the last trigger
            din = (since < width).astype(np.uint8)
            rate = 15 + 120 * ((since > 0.02 * fs) & (since < 0.06 * fs))  # spikes/s: evoked 20-60 ms
            for c in range(1, nch, 5):
                for p in np.flatnonzero(rng.random(k) < rate / fs):
                    w = spike[:min(40, k - p)]
                    x[p:p + len(w), c] += w * (1 + c / 12)
            x[:, 14] = 0  # flat: disconnected / powered-down amplifier
            raw = np.clip(np.round(x / 0.195 + 32768), 0, 65535).astype(np.uint16)
            self.q.put((raw, din))
            n += k
            self.stats['mbps'] = fs * nch * 16 / 1e6
            self.stats['message'] = 'simulated data'
