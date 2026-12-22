"""Block levels and side-information packing (CritStep spec 6.1, 6.2)."""
import math
import zlib

import numpy as np

THRESHOLDS = (0.25, 0.50, 0.75)


def block_levels(W, padded_shape, block=64, K=4, pool_mix=0.7, thresholds=THRESHOLDS) -> np.ndarray:
    """W (H x W in [0,1]) zero-padded to padded_shape; one level in {0..K-1} per block."""
    if block not in (16, 32, 64):
        raise ValueError("block must be 16, 32 or 64")
    Hp, Wp = padded_shape
    if Hp % block or Wp % block:
        raise ValueError("padded shape must be a multiple of the block size")
    Wpad = np.zeros((Hp, Wp), np.float32)
    h, w = min(W.shape[0], Hp), min(W.shape[1], Wp)
    Wpad[:h, :w] = W[:h, :w]
    blocks = Wpad.reshape(Hp // block, block, Wp // block, block)
    value = pool_mix * blocks.max(axis=(1, 3)) + (1 - pool_mix) * blocks.mean(axis=(1, 3))
    if K == 4:
        th = thresholds
    else:
        th = tuple((i + 1) / K for i in range(K - 1))
    return np.digitize(value, th).astype(np.uint8)


def bits_per_level(K):
    return max(1, math.ceil(math.log2(K)))


def pack_levels(levels: np.ndarray, K=4) -> bytes:
    lv = np.asarray(levels, np.uint8).ravel()
    if not lv.any():
        return b""
    nb = bits_per_level(K)
    bits = np.unpackbits(lv[:, None], axis=1)[:, 8 - nb:].ravel()        # MSB first, row-major
    raw = np.packbits(bits).tobytes()
    z = zlib.compress(raw, 9)
    return (b"\x01" + z) if len(z) < len(raw) else (b"\x00" + raw)


def unpack_levels(payload: bytes, shape, K=4) -> np.ndarray:
    if len(payload) == 0:
        return np.zeros(shape, np.uint8)
    raw = zlib.decompress(payload[1:]) if payload[0] == 1 else payload[1:]
    nb = bits_per_level(K)
    n = int(np.prod(shape))
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))[: n * nb].reshape(n, nb)
    lv = np.zeros(n, np.uint8)
    for i in range(nb):
        lv = (lv << 1) | bits[:, i]
    return lv.reshape(shape)
