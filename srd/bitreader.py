"""The bits of one frame as a single integer, so that a field is read with a shift and a mask instead of one
Python operation per bit. Behaves like the array of bits it replaces where the decoders index it or take its
length."""
import numpy as np


class Bits:
    __slots__ = ('big', 'n', 'raw')

    def __init__(self, bits):
        a = np.asarray(bits).astype(np.uint8) & 1; self.raw = a; self.n = len(a)
        pad = (-self.n) % 8
        self.big = int.from_bytes(np.packbits(a).tobytes(), 'big') >> pad if self.n else 0

    def __len__(self): return self.n
    def __getitem__(self, i): return self.raw[i]
    def __array__(self, dtype=None, copy=None): return self.raw if dtype is None else self.raw.astype(dtype)

    def take(self, p, n):
        """the n bits from position p, as an integer; the frame must hold them all"""
        return (self.big >> (self.n - p - n)) & ((1 << n) - 1)


def wrap(bits):
    return bits if isinstance(bits, Bits) else Bits(bits)
