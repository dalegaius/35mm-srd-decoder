"""The frames file (.srd): the audio frames of a print once read and corrected, without any picture.

It is what the tools write next to the WAV files, and what srd_decode.py reads back to decode the sound
again without the images. Inside, it is a compressed NumPy archive (the same layout as a .npz file):

    K        audio block number of each frame, increasing
    B        the 3,440 audio bits of each frame, one byte per bit (int8, 0 or 1)
    version  revision of each frame (9 or 11)
    mode     mode word of each frame (0x8000, 0x4000 or 0x0000)
    reel     reel number

The name is ours. Other tools may use the same extension for another layout.
"""
import numpy as np

EXT = '.srd'


def save(path, K, B, version, mode, reel):
    """writes <path> (the extension is added if it is not there) -> the path written"""
    if not path.lower().endswith(EXT): path += EXT
    with open(path, 'wb') as f:
        np.savez_compressed(f, K=np.asarray(K), B=np.asarray(B, np.int8), version=np.asarray(version), mode=np.asarray(mode), reel=int(reel))
    return path


def load(path):
    """-> list of dict(audio_block, bits, version, mode, reel) (also reads the _trames.npz files of earlier versions)"""
    z = np.load(path); reel = int(z['reel'])
    return [dict(audio_block=int(k), bits=np.asarray(b, np.int8), version=int(v), mode=int(m), reel=reel, recovered=False)
            for k, b, v, m in zip(z['K'], z['B'], z['version'], z['mode'])]
