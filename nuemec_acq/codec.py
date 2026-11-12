"""Decoder for the firmware's lossless "ISTD" packets (see intan_record.ino, `streamz`).

Packet: 28-byte header <magic "ISTD", first sample index, link errors, packets dropped,
channels | fs << 16, payload bytes, CRC32 of the raw block>, then per channel one byte
(order << 5 | bits), `order` raw uint16 warm-up samples and 64 - order fixed-predictor residuals
(order 0: x - 32768, 1: x[n] - x[n-1], 2: x[n] - 2x[n-1] + x[n-2]), `bits`-bit two's complement,
MSB first, padded to a byte; then 64 bytes of digital inputs (bit 0 = TTL in 1, bit 1 = TTL in 2), one per
sample. The CRC32 covers the raw samples followed by those 64 bytes and is checked after decoding, so a
decoded block is either exactly what the chips and inputs produced or rejected.
"""
import struct
import zlib

import numpy as np

HDR = struct.Struct('<7I')
MAGIC = struct.pack('<I', 0x44545349)  # "ISTD": compressed samples + 64 bytes of digital inputs
BLOCK = 64


def decode_block(payload, nch):
    out = np.empty((BLOCK, nch), np.int64)
    pos = 0
    for c in range(nch):
        hb = payload[pos]
        pos += 1
        k, b = hb >> 5, hb & 31
        warm = np.frombuffer(payload, '<u2', k, pos).astype(np.int64)
        pos += 2 * k
        m = BLOCK - k
        if b:
            nbytes = (m * b + 7) // 8
            bits = np.unpackbits(np.frombuffer(payload, np.uint8, nbytes, pos))[:m * b].reshape(m, b)
            pos += nbytes
            r = bits.astype(np.int64) @ (1 << np.arange(b - 1, -1, -1, dtype=np.int64))
            r -= (r >= 1 << (b - 1)) << b
        else:
            r = np.zeros(m, np.int64)
        if k == 0:
            x = r + 32768
        elif k == 1:
            x = np.concatenate([warm, warm[0] + np.cumsum(r)])
        else:
            d = (warm[1] - warm[0]) + np.cumsum(r)
            x = np.concatenate([warm, warm[1] + np.cumsum(d)])
        out[:, c] = x
    return out.astype(np.uint16), pos


def parse(buf):
    """Try to decode one packet at the start of buf (a bytearray beginning with the magic).
    Returns None if more bytes are needed, else (packet_bytes, header dict, (samples, din) or None if the
    CRC failed). samples: (64, channels) uint16; din: (64,) uint8."""
    if len(buf) < HDR.size:
        return None
    _, sidx, errs, dropped, nchfs, plen, crc = HDR.unpack_from(buf)
    nch, fs = nchfs & 0xFFFF, nchfs >> 16
    hdr = dict(sidx=sidx, link_errors=errs, dropped=dropped, nch=nch, fs=fs, raw_bytes=BLOCK * nch * 2)
    if nch not in (16, 32) or not 1000 <= fs <= 30000 or plen > 32 * 200:
        return 4, hdr, 'bad'  # magic inside other data: skip it
    size = HDR.size + plen + BLOCK
    if len(buf) < size:
        return None
    payload = bytes(buf[HDR.size:HDR.size + plen])
    din = np.frombuffer(bytes(buf[HDR.size + plen:size]), np.uint8).copy()
    try:
        x, used = decode_block(payload, nch)
    except (ValueError, IndexError):
        return size, hdr, None
    ok = used == plen and zlib.crc32(din.tobytes(), zlib.crc32(x.tobytes())) == crc
    return size, hdr, (x, din) if ok else None
