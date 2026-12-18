#!/usr/bin/env python3
"""Decode Dolby SR-D (EC11 and EC9) audio from images of the blocks, or from block grids.

Inputs (any mix): folders of images, image files (JPEG, PNG, TIFF, or camera RAW such as DNG),
722-byte grid files (19 x 38, row-major, e.g. output.bin from davidferguson/dolby-srd srd-recognize),
or .npy arrays (n, 19, 38). Blocks seen in several overlapping photos are merged automatically.
Output: <out>_5.1.wav (L R C LFE Ls Rs), <out>_stereo.wav, <out>_centre.wav, 48 kHz 16-bit.
"""
import os as _os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): _os.environ.setdefault(_v, '1')      # one thread per process: the processes are the parallelism

import argparse, os, sys, wave, numpy as np
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from srd import blocks, decoder

def _read_image(path):
    import cv2
    cv2.setNumThreads(1)        # one thread per worker process, or the workers fight each other for the cores
    from srd import images
    try: return path, images.grids_from_image(path), None
    except Exception as e: return path, [], str(e)

VIDEO_EXT = {'.mp4', '.mkv', '.mov', '.webm', '.avi', '.m4v', '.mpg', '.mpeg', '.mxf', '.ts'}


def load_grids(paths, workers=None, log=print):
    """-> list of (grid 19x38, confidence 19x38 or None)"""
    from srd import images
    files, grids = [], []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if os.path.splitext(f)[1].lower() in images.IMG_EXT)
        elif os.path.splitext(p)[1].lower() in images.IMG_EXT: files.append(p)
        elif p.endswith('.npz'):                       # srd_extract_video.py output: grids + confidence maps
            z = np.load(p); grids += list(zip(z['grids'].astype(np.uint8), z['conf']))
        elif p.endswith('.npy'): grids += [(g, None) for g in np.load(p).astype(np.uint8).reshape(-1, 19, 38)]
        else: grids += [(g, None) for g in np.frombuffer(open(p, 'rb').read(), np.uint8).reshape(-1, 19, 38)]
    if files:
        log(f'reading {len(files)} image(s) on {workers or os.cpu_count()} core(s)...')
        done = 0; nblk = 0
        import multiprocessing as mp
        from srd import rsfast; rsfast.compiled()      # compile the error correction once, before the worker processes need it
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as ex:
            futs = [ex.submit(_read_image, f) for f in files]
            for fu in as_completed(futs):
                path, gr, err = fu.result(); done += 1; nblk += len(gr)
                grids += gr
                if err: log(f'  {os.path.basename(path)}: {err}')
                if done % 10 == 0 or done == len(files): log(f'  {done}/{len(files)} images, {nblk} blocks read')
    if not grids: raise SystemExit('nothing to decode')
    return grids

def level(audio, st, mode='loud'):
    """-> function applying the output gain. 'peak': highest sample at 0.89 (at most +24 dB), as before.
    'loud': average level of the stereo mix at -20 dBFS, the few peaks above 0.7 being rounded off smoothly.
    With 'peak' one isolated loud sample sets the level of the whole file, so exports differ a lot in loudness."""
    if mode == 'peak':
        peak = max(np.max(np.abs(audio)), np.max(np.abs(st))) or 1.0; gain = min(0.89 / peak, 16.0)
        return (lambda x: x * gain), gain
    rms = float(np.sqrt(np.mean(st ** 2))) or 1.0; gain = min(0.1 / rms, 64.0)
    def f(x):
        y = x * gain; a = np.abs(y)
        return np.where(a > 0.7, np.sign(y) * (0.7 + 0.29 * np.tanh((a - 0.7) / 0.29)), y)
    return f, gain

BITS = 24      # sample size of the WAV files written (16 or 24)

def write_wav(path, x, bits=None):
    x = np.atleast_2d(x)
    with wave.open(path, 'wb') as w:
        w.setnchannels(x.shape[0]); w.setsampwidth(3 if (bits or BITS) == 24 else 2); w.setframerate(48000)
        if (bits or BITS) == 24:
            v = np.ascontiguousarray(np.round(np.clip(x, -1, 1).T * 8388607).astype('<i4'))
            w.writeframes(v.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        else:
            w.writeframes((np.clip(x, -1, 1).T * 32767).astype('<i2').tobytes())

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+'); ap.add_argument('-o', '--out', default='srd')
    ap.add_argument('--no-ser', action='store_true', help='disable noise reconstruction of quantization error')
    ap.add_argument('--bits', type=int, choices=[16, 24], default=24, help='sample size of the WAV files (default 24)')
    ap.add_argument('--workers', type=int, default=None, help='parallel processes for image reading')
    ap.add_argument('--fast', action='store_true', help='videos: one reading instead of two (about twice as fast, a few blocks in a thousand fewer)')
    ap.add_argument('--max-gap', type=int, default=8, help='missing blocks concealed by repetition up to this gap')
    ap.add_argument('--level', choices=['loud', 'peak'], default='loud',
                    help="output level: 'loud' = average level at -20 dBFS (default), 'peak' = highest sample at 0.89")
    ap.add_argument('--conceal', choices=['auto', 'repeat', 'time'], default='auto',
                    help="missing blocks: 'repeat' the previous frame's spectrum, or 'time' = rebuild the waveform "
                         "from the audio before and after the gap (better when many blocks are missing, e.g. video "
                         "scans; experimental, usually worse). 'auto' = 'repeat'")
    ap.add_argument('--surround-delay', type=int, default=0, metavar='N',
                    help='delay the surround channels by N samples. Off by default: on film all channels are '
                         'aligned. 952 reproduces the surround delay found on the DTS disc of one reel')
    ap.add_argument('--restore', action='store_true', help='optional restoration of codec artifacts (see srd/restore.py)')
    a = ap.parse_args()
    globals()['BITS'] = a.bits
    run(a.inputs, a.out, ser=not a.no_ser, workers=a.workers, max_gap=a.max_gap, restore=a.restore,
        surround_delay=a.surround_delay, conceal=a.conceal, level_mode=a.level, fast=a.fast)

def _spectra_part(items, noise, reel):
    """in a worker process or not: (block number, bits, revision) -> {block number: spectra, or None for a frame
    whose codes the local codebooks do not hold}"""
    from srd import decoder, ec9
    out = {}
    for n, bits, version in items:
        rng = np.random.default_rng((int(reel) << 20) + int(n)) if noise else None
        if version == 9: out[n] = ec9.spectra(bits, rng, noise)
        else:
            try: out[n] = decoder.spectra(bits, rng, noise)
            except LookupError: out[n] = None
    return out


def run(inputs, out, ser=True, workers=None, log=print, max_gap=8, restore=False, surround_delay=0, conceal='auto', level_mode='loud', fast=False):
    decoder.SHRINK = 0.25 if restore else 0.0
    if restore: ser = False                          # restoration replaces the uniform noise fill
    class A: pass
    a = A(); a.out, a.no_ser = out, not ser
    from srd import frames
    inputs = [inputs] if isinstance(inputs, str) else list(inputs)
    ready = [p for p in inputs if os.path.isfile(p) and (p.lower().endswith(frames.EXT) or p.lower().endswith('_trames.npz'))]      # frames files: no image to read
    inputs = [p for p in inputs if p not in ready]
    videos = [p for p in inputs if os.path.isfile(p) and os.path.splitext(p)[1].lower() in VIDEO_EXT]
    if videos:
        # A video scan is read twice, by the two block readers of this repository: they do not miss the same
        # blocks, and together they leave about half as many holes as either alone.
        import subprocess, tempfile
        here = os.path.dirname(os.path.abspath(__file__)); tmp = tempfile.mkdtemp(prefix='srd_decode_')
        import atexit, shutil; atexit.register(shutil.rmtree, tmp, True)
        def follow(pr, show=True):
            for line in pr.stdout:
                line = line.rstrip()
                if show and line and 'Warning' not in line and 'Device creation failed' not in line and not line.startswith('['): log('  ' + line)
            return pr.wait()
        popen = lambda cmd: subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
        for i, v in enumerate(videos):
            inputs.remove(v); name = os.path.basename(v); srd = os.path.join(tmp, f'b{i}.srd')
            # 1. the player's reader. It also finds where the SR-D track is in the frame.
            log(f'{name}: ' + ('reading' if fast else 'first reading') + ' (the player\'s reader)...')
            code = follow(popen([sys.executable, '-u', os.path.join(here, 'srd_player.py'), v, '--export', '--no-browser', '--frames-only', srd] + (['--workers', str(workers)] if workers else [])))
            if os.path.exists(srd): ready.append(srd)
            else: log(f'  this reading gave nothing (exit code {code})')
            if fast: continue                 # the second reading doubles the time for a few blocks in a thousand
            # 2. the full search, on the same part of the frame, the video cut into pieces read side by side
            where = []; nf = 0
            if os.path.exists(srd + '.json'):
                import json
                j = json.load(open(srd + '.json')); where = ['--x0', str(j['x0']), '--x1', str(j['x1'])]; nf = int(j['nframes'])
            elif not os.path.exists(srd):
                log(f'{name}: no SR-D track found in this video, second reading skipped'); continue
            ncpu = workers or max(1, (os.cpu_count() or 2) - 2); n = max(1, min(ncpu, nf // 48)); step = -(-nf // n) if nf else 0
            log(f'{name}: second reading (full search on every frame, {n} part(s) side by side)...')
            base = [sys.executable, '-u', os.path.join(here, 'srd_extract_video.py'), v] + where
            parts = [(os.path.join(tmp, f'a{i}_{k}.npz'), popen(base + ['-o', os.path.join(tmp, f'a{i}_{k}.npz')] + (['--start', str(k * step), '--count', str(step + 1)] if n > 1 else []))) for k in range(n)]
            import threading
            th = [threading.Thread(target=follow, args=(pr, k == 0)) for k, (_, pr) in enumerate(parts)]      # one part shown, all drained
            for t in th: t.start()
            for t in th: t.join()
            got = [p for p, _ in parts if os.path.exists(p)]; inputs += got
            if not got: log('  this reading gave nothing')
    grids = load_grids(inputs, workers, log) if inputs else []
    found, skipped, recovered = {}, 0, 0
    for p in ready:
        fr = frames.load(p); log(f'{os.path.basename(p)}: {len(fr)} frames' if not videos else f'first reading: {len(fr)} frames' if not fast else f'{len(fr)} frames read')
        for b in fr: found.setdefault((b['reel'], b['audio_block']), b)
    n_second = len(found)
    for g, conf in grids:
        b = blocks.audio_bits(g.copy(), conf)
        if b is None: skipped += 1; continue
        key = (b['reel'], b['audio_block'])
        if key in found and not found[key]['recovered']: continue      # prefer a clean copy
        found[key] = b; recovered += b['recovered']
    if not found: raise SystemExit('no decodable EC11 or EC9 audio block found')
    if videos and not fast: log(f'the two readings together: {len(found)} frames ({len(found) - n_second} more than the first reading alone)')
    reel = Counter(r for r, _ in found).most_common(1)[0][0]
    allnums = sorted(n for r, n in found if r == reel)
    runs, s = [], [allnums[0]]                       # split into continuous runs (block counter wraps at 2^18)
    for n in allnums[1:]:
        if n - s[-1] > 64: runs.append(s); s = [n]
        else: s.append(n)
    runs.append(s); nums = max(runs, key=len)
    log(f'{len(grids)} blocks read, {len(found)} audio frames ({recovered} recovered with erasures), {skipped} non-audio/uncorrectable; reel {reel}; '
          f'{len(runs)} run(s), decoding the longest: blocks {nums[0]}..{nums[-1]} ({len(nums)} present); '
          f'modes {sorted(set(hex(v["mode"]) for v in found.values()))}, revisions {sorted(set(v["version"] for v in found.values()))}')
    # the corrected audio frames themselves, a few megabytes: everything later work on the format needs
    ks = [n for n in allnums]
    if grids or videos:                               # nothing new to write when the input was a frames file
        fp = frames.save(out, ks, [np.asarray(found[(reel, n)]['bits'], np.int8)[:3440] for n in ks],
                         [found[(reel, n)]['version'] for n in ks], [found[(reel, n)]['mode'] for n in ks], reel)
        log(f'written: {fp} ({len(ks)} frames)')
    others = []
    if grids or videos:
        # The other film elements of the same scan: blocks that carry another reel number (a leader, a second
        # advertisement on the same strip), or another stretch of block numbers on the same reel. Each is written
        # to its own frames file, and decoded after the main one.
        elems = [(reel, r_) for r_ in runs if r_ is not nums]
        for r2 in sorted(set(r for r, _ in found) - {reel}):
            k2 = sorted(n for r, n in found if r == r2); s2 = [k2[0]]
            for n in k2[1:]:
                if n - s2[-1] > 64: elems.append((r2, s2)); s2 = [n]
                else: s2.append(n)
            elems.append((r2, s2))
        for r2, k2 in elems:
            if len(k2) < 8: continue
            fp = frames.save(f'{out}_reel{r2}_block{k2[0]}', k2, [np.asarray(found[(r2, n)]['bits'], np.int8)[:3440] for n in k2],
                             [found[(r2, n)]['version'] for n in k2], [found[(r2, n)]['mode'] for n in k2], r2)
            log(f'also found: {len(k2)} frames of another film element, reel number {r2}, blocks {k2[0]}..{k2[-1]}, revision {sorted(set(found[(r2, n)]["version"] for n in k2))}; written to {fp}')
            if len(k2) >= 47: others.append(fp)          # half a second at least: worth decoding
    if any(found[(reel, n)]['version'] != 9 for n in allnums):
        from srd import codebooks
        if not codebooks.available(): raise SystemExit(codebooks._NEED + ('\n\n' + codebooks.FRAMES_KEPT if grids or videos else ''))
    if conceal == 'auto':
        conceal = 'repeat'      # measured on deliberately removed blocks: repetition keeps energy and timbre best
    # The frames are decoded first, several processes side by side on a long reel. The noise that the format adds
    # to each value is drawn from a generator started afresh for every frame from its block number, so the result
    # does not depend on how the work is shared out, nor on which other frames are missing.
    todo = [(n, found[(reel, n)]['bits'], found[(reel, n)]['version']) for n in range(nums[0], nums[-1] + 1) if (reel, n) in found]
    nw = min(workers or max(1, (os.cpu_count() or 2) - 2), max(1, len(todo) // 1500)); decoded = {}
    if nw > 1:
        from srd import rsfast; rsfast.compiled()
        size = -(-len(todo) // (4 * nw)); parts = [todo[i:i + size] for i in range(0, len(todo), size)]
        with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context('spawn')) as ex:
            for k, res in enumerate(ex.map(_spectra_part, parts, [ser and not a.no_ser] * len(parts), [reel] * len(parts))):
                decoded.update(res); log(f'  sound of the frames decoded: part {k + 1}/{len(parts)}')
    else:
        decoded = _spectra_part(todo, ser and not a.no_ser, reel)
    specs, last, gap, missing, holes, unknown = [], None, 0, 0, [], 0
    for n in range(nums[0], nums[-1] + 1):
        b = found.get((reel, n))
        if b is None and conceal == 'time':
            holes.append(len(specs)); missing += 1; specs.append(None); continue
        if b is not None:
            if decoded[n] is None: b = None; unknown += 1          # a code the local codebooks do not hold: concealed
            else: last = decoded[n]
        if b is not None: gap = 0
        else:
            gap += 1; missing += 1
        specs.append(last if (b is not None or gap <= max_gap) else np.zeros_like(last))
    if conceal == 'time':
        shape = next(s for s in specs if s is not None)
        specs = [np.zeros_like(shape) if s is None else s for s in specs]
        log(f'timeline {len(specs)} frames, {missing} missing (rebuilt from the audio around each gap)')
    else:
        log(f'timeline {len(specs)} frames, {missing} missing (previous frame repeated)')
    if unknown: log(f'{unknown} of the missing frames use codes the local codebooks do not hold (incomplete learned file)')
    if restore:
        from srd.restore import restore as _restore
        specs = list(_restore(np.array(specs))); log('restoration applied')
    if conceal == 'time' and holes:
        # the missing block is predicted in the time domain, turned back into MDCT/MDST coefficients and
        # synthesized with its real neighbours, so that their overlap is cancelled properly
        from srd.plc import conceal_tdac
        audio = conceal_tdac(specs, holes, decoder.synthesize, decoder.KC, decoder.KS, decoder.KBD, decoder.W0)
    else:
        audio = decoder.synthesize(specs)
    if surround_delay:                       # stream channels 2 and 3 are the surrounds
        for ch in (2, 3):
            audio[ch, surround_delay:] = audio[ch, :-surround_delay]
            audio[ch, :surround_delay] = 0
        log(f'surround channels delayed by {surround_delay} samples')
    L, R, Ls, Rs, C, LFE = audio
    g = 0.707; st = np.vstack([L + g * C + g * Ls + 0.5 * LFE, R + g * C + g * Rs + 0.5 * LFE])
    amp, gain = level(audio, st, level_mode)
    write_wav(f'{a.out}_5.1.wav', amp(np.vstack([L, R, C, LFE, Ls, Rs])))
    write_wav(f'{a.out}_stereo.wav', amp(st)); write_wav(f'{a.out}_centre.wav', amp(C))
    log(f'{audio.shape[1] / 48000:.1f} s written to {a.out}_*.wav (gain {20 * np.log10(gain):+.1f} dB)')
    written = [f'{a.out}_5.1.wav', f'{a.out}_stereo.wav', f'{a.out}_centre.wav']
    for fp in others:
        log(f'-- decoding {os.path.basename(fp)}')
        try: written += run([fp], fp[:-len(frames.EXT)], ser=ser, workers=workers, log=log, max_gap=max_gap, restore=restore, surround_delay=surround_delay, conceal=conceal, level_mode=level_mode)
        except SystemExit as e: log(f'   not decoded: {str(e).splitlines()[0] if str(e) else "no sound"}')
    return written

if __name__ == '__main__':
    main()
