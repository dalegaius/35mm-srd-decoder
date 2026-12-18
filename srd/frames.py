"""The frames file (.srd): the audio frames of a print once read and corrected, without any picture.

It is what the tools write next to the WAV files, and what srd_decode.py reads back to decode the sound
again without the images. Inside, it is a compressed NumPy archive (the same layout as a .npz file):

    K        audio block number of each frame, increasing
    B        the 3,440 audio bits of each frame, one byte per bit (int8, 0 or 1)
    version  revision of each frame (9 or 11)
    mode     mode word of each frame (0x8000, 0x4000 or 0x0000)
    reel     reel number: one for the whole file, or one per frame when the scan holds several film elements
"""
import numpy as np

EXT = '.srd'


def save(path, K, B, version, mode, reel):
    """writes <path> (the extension is added if it is not there) -> the path written"""
    if not path.lower().endswith(EXT): path += EXT
    with open(path, 'wb') as f:
        np.savez_compressed(f, K=np.asarray(K), B=np.asarray(B, np.int8), version=np.asarray(version), mode=np.asarray(mode), reel=np.asarray(reel) if np.ndim(reel) and len(set(np.asarray(reel).tolist())) > 1 else int(np.ravel(reel)[0]))
    return path


def load(path):
    """-> list of dict(audio_block, bits, version, mode, reel) (also reads the _trames.npz files of earlier versions)"""
    z = np.load(path); reel = np.broadcast_to(z['reel'], z['K'].shape)
    return [dict(audio_block=int(k), bits=np.asarray(b, np.int8), version=int(v), mode=int(m), reel=int(r), recovered=False)
            for k, b, v, m, r in zip(z['K'], z['B'], z['version'], z['mode'], reel)]
