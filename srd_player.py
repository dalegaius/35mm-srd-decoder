#!/usr/bin/env python3
"""SR-D player: plays a film scan (video file or folder of frames) with the sound decoded from its SR-D blocks.

    python srd_player.py scan.mp4                 opens the player in your browser
    python srd_player.py frames_folder --fps 24
    python srd_player.py scan.mp4 --export        no player: decode everything and write the WAV files

The scan is cut into short chunks that are read and decoded in parallel, ahead of the playhead. The browser shows
the picture and plays the decoded 5.1 sound; nothing else is played. "Export WAV" in the player (or --export)
writes <name>_5.1.wav, <name>_stereo.wav and <name>_centre.wav to a srd_decoded folder next to the source.

Sound and picture: on film the digital sound is printed ahead of the picture it belongs to, nominally 26 frames.
The player applies that advance; it can be changed while playing (--advance, or the field in the player).

Needs: numpy, opencv-python, reedsolo; ffmpeg on the PATH for videos OpenCV cannot read (AV1).
"""
import argparse, base64, collections, json, os, subprocess, sys, tempfile, threading, time, webbrowser
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')      # before numpy: one thread per process
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BLOCK = 512; RATE = 48000; BPS = RATE / BLOCK            # 93.75 audio blocks per second


def python_exe():
    exe = sys.executable
    if os.path.basename(exe).lower() == 'pythonw.exe':
        cand = os.path.join(os.path.dirname(exe), 'python.exe')
        if os.path.exists(cand): return cand
    return exe


HWACCEL = ['-hwaccel', 'auto']        # decode on the graphics card when it can; ffmpeg falls back to the CPU by itself


def _hidden():
    return dict(creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


class Frames:
    """reads a scan frame after frame: yields the strip that holds the SR-D track (grayscale, full resolution) and
    writes a small JPEG of each frame for the picture. One ffmpeg process does both when ffmpeg is installed."""
    def __init__(self, source, info, x0, x1, prev):
        self.source = source; self.n, self.fps, self.W, self.H, self.mode = info; self.prev = prev; os.makedirs(prev, exist_ok=True)
        self.xa = int(x0 * self.W); self.w = max(2, (int(x1 * self.W) - self.xa) // 2 * 2); self.p = None; self.cap = None; self.pos = None
        if self.mode == 'dir':
            self.files = sorted(f for f in os.listdir(source) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.dpx')))

    def close(self):
        if self.p is not None:
            try: self.p.kill(); self.p.stdout.close(); self.p.wait(timeout=2)
            except Exception: pass
            self.p = None
        self.cap = None

    def seek(self, frame):
        self.close(); self.pos = frame
        if self.mode == 'ffmpeg':
            t = max(0.0, (frame - 0.5) / self.fps)
            self.p = subprocess.Popen(['ffmpeg', '-v', 'error'] + HWACCEL + ['-ss', f'{t:.6f}', '-i', self.source, '-filter_complex',
                                       f'[0:v:0]format=yuv420p,split[a][b];[a]crop={self.w}:{self.H}:{self.xa}:0,format=gray[s];[b]scale=960:-2,format=yuvj420p[p]',
                                       '-map', '[s]', '-f', 'rawvideo', '-', '-map', '[p]', '-start_number', str(frame), '-q:v', '5',
                                       os.path.join(self.prev, 'f_%06d.jpg')], stdout=subprocess.PIPE, bufsize=self.w * self.H, **_hidden())
        elif self.mode == 'cv':
            import cv2
            self.cap = cv2.VideoCapture(self.source); self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)

    def read(self):
        """-> the strip of the next frame (uint8), or None at the end"""
        if self.pos is None or self.pos >= self.n: return None
        if self.mode == 'ffmpeg':
            buf = self.p.stdout.read(self.w * self.H)
            if len(buf) < self.w * self.H: return None
            self.pos += 1; return np.frombuffer(buf, np.uint8).reshape(self.H, self.w)
        import cv2
        if self.mode == 'cv':
            ok, f = self.cap.read()
            if not ok: return None
        else:
            f = cv2.imread(os.path.join(self.source, self.files[self.pos]))
            if f is None: return None
        cv2.imwrite(os.path.join(self.prev, f'f_{self.pos:06d}.jpg'), cv2.resize(f, (960, max(2, int(round(f.shape[0] * 960 / f.shape[1] / 2)) * 2)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.pos += 1; return cv2.cvtColor(f[:, self.xa:self.xa + self.w], cv2.COLOR_BGR2GRAY)


def grab(source, info, start, n):
    """n whole frames in grayscale, for the calibration"""
    N, fps, W, H, mode = info
    if mode == 'ffmpeg':
        r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0.0, (start - 0.5) / fps):.6f}', '-i', source, '-map', '0:v:0', '-frames:v', str(n),
                            '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True, **_hidden())
        k = len(r.stdout) // (W * H); return np.frombuffer(r.stdout[:k * W * H], np.uint8).reshape(k, H, W)
    import cv2
    out = []
    if mode == 'cv':
        cap = cv2.VideoCapture(source); cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(n):
            ok, f = cap.read()
            if not ok: break
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    else:
        files = sorted(f for f in os.listdir(source) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.dpx')))
        for f in files[start:start + n]:
            im = cv2.imread(os.path.join(source, f), cv2.IMREAD_GRAYSCALE)
            if im is not None: out.append(im)
    return np.stack(out) if out else np.zeros((0, H, W), np.uint8)


_LOW = False


def one_thread():
    """in a worker process: OpenCV must not start a thread per core, or the workers fight each other"""
    try:
        import cv2
        cv2.setNumThreads(1); cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    # The workers take every core. They run below normal priority, so that the browser, which plays the sound, and
    # the player itself, which serves it, always get the processor first: otherwise the sound stutters.
    global _LOW
    if _LOW: return
    _LOW = True
    try:
        if os.name == 'nt':
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)      # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
    except Exception:
        pass


def warm():
    one_thread()
    from srd import blocks, decoder, ec9, scan      # noqa: imports done once per worker
    return True


_POOLS = {}; _POOL_LOCK = threading.Lock()


class shared_pool:
    """The reading processes, kept from one source to the next: starting thirty of them and loading their
    libraries takes several seconds, and it used to be done again every time a file was opened.
    Used as `with shared_pool(n) as ex:`; leaving the block does not stop them."""
    def __init__(self, workers): self.workers = workers

    def __enter__(self):
        import multiprocessing, atexit
        with _POOL_LOCK: return self._get(multiprocessing, atexit)

    def _get(self, multiprocessing, atexit):
        ex = _POOLS.get(self.workers)
        if ex is None or getattr(ex, '_broken', False):
            ex = ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context('spawn'))      # spawn: required by the RAW reader
            ex.warm = [ex.submit(warm) for _ in range(self.workers)]                # workers import their modules meanwhile
            if not _POOLS: atexit.register(lambda: [e.shutdown(wait=False, cancel_futures=True) for e in _POOLS.values()])
            _POOLS[self.workers] = ex
        return ex

    def __exit__(self, *a): return False


def packed(bits):
    """the 3,440 audio bits of a frame, in 430 bytes"""
    return np.packbits(np.asarray(bits, np.uint8)[:3440]).tobytes()


def work_strips(strips, start, count, orient, fast, off=None, qref=None, both=False):
    """one chunk, in a worker process: read the blocks of these frames, correct them, decode their spectra.
    -> (start, count, list of (audio block, frame, version, reel, mode, spectra float32 [6,2,256], grid bytes))"""
    one_thread()
    from srd import blocks, decoder, ec9, scan
    t_in = time.time(); blocks.ERASURE_STEP = 4; blocks.GIVE_UP = 0 if (fast and not both) else -1      # quick reading: hopeless blocks are dropped early
    R = scan.Reader(orient, fast, off=off, qref=qref); res = []; seen = set()
    for i in range(len(strips)): R.frame(start + i, strips[i].astype(np.float32))
    readers = [R]; got = {o[0] for o in R.out}; empty = [i for i in range(len(strips)) if start + i not in got]
    if len(R.out) < R.nperf and orient is not None and empty:
        # perforations, but fewer than one block per frame: a piece of film spliced in head to tail, or turned over
        # (leaders often are), shows its blocks flipped along the film or turned by half a turn. Two of the frames
        # without a block are enough to know; if so, those frames are read that way.
        for other in ({0: 2, 2: 0, 1: 3, 3: 1, 4: 6, 6: 4, 5: 7, 7: 5}[orient], {0: 3, 3: 0, 1: 2, 2: 1, 4: 7, 7: 4, 5: 6, 6: 5}[orient]):
            R2 = scan.Reader(other, fast)
            for i in empty[:2]: R2.frame(start + i, strips[i].astype(np.float32))
            if R2.out:
                R2 = scan.Reader(other, fast)                      # again, in order, so that cut blocks can be joined
                for i in empty: R2.frame(start + i, strips[i].astype(np.float32))
                readers.append(R2); break
    def take(Rx):
        for fr, kind, b in Rx.decode():
            if (b['reel'], b['audio_block']) in seen: continue
            seen.add((b['reel'], b['audio_block']))
            try: sp = (ec9.spectra(b['bits'], None, False) if b['version'] == 9 else decoder.spectra(b['bits'], None, False)).astype(np.float32)
            except LookupError: sp = None       # no codebooks here, or a code they do not hold: concealed, but the frame is kept for the frames file
            res.append((int(b['audio_block']), int(fr), int(b['version']), int(b['reel']), int(b['mode']), sp, bytes(b['grid'].astype(np.uint8)), int(b.get('fixed', 0)), packed(b['bits'])))
    for Rx in readers: take(Rx)
    if both:
        # The careful and the quick reader do not place the cut blocks in quite the same way, and each recovers
        # some that the other misses. When block numbers are missing inside this chunk, the other reader goes
        # over it at once, so that the blocks are there the first time these seconds are played.
        ks = sorted(seen); holes = any(a[0] == b[0] and 1 < b[1] - a[1] <= 64 for a, b in zip(ks, ks[1:]))
        if holes:
            R3 = scan.Reader(readers[-1].K if len(readers) > 1 and not R.out else orient, not fast, off=off, qref=qref)
            for i in range(len(strips)): R3.frame(start + i, strips[i].astype(np.float32))
            take(R3)
    return start, count, res, dict(cut=len(R.cover), cover=float(sum(R.cover)), dt=time.time() - t_in, careful=not fast)


def work_photos(files, start, tmp, orient=None, fast=True, off=None, qref=None, preview=False):
    """one chunk of still images (photographs of the track, or frames of a scan), in a worker process.
    With a known orientation the blocks are found from the perforations and followed from one image to the next
    (srd/scan.py), which is several times faster; an image where that finds nothing goes to the general reader.
    -> (start, count, blocks, timings)"""
    import cv2
    one_thread()
    from srd import blocks, decoder, ec9, images, scan
    blocks.ERASURE_STEP = 4; res = []; seen = set(); prev = os.path.join(tmp, 'prev'); os.makedirs(prev, exist_ok=True)
    R = scan.Reader(orient, fast, halves=False, off=off, qref=qref) if orient is not None else None
    T = dict(images=0, read=0.0, locate=0.0, correct=0.0, decode=0.0, fallback=0, quick=0, full=0)
    for i, path in enumerate(files):
        fr = start + i; t0 = time.time()
        try:
            if os.path.splitext(path)[1].lower() in images.RAW_EXT:
                r = images.read_raw_preview(path) if preview else None      # the picture the camera stored in the file: ten times faster
                gray, pv = r if r is not None else images.read_raw_fast(path)   # else the sensor data, not developed
            else:
                im = cv2.imread(path); gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
                k = 1280 / max(im.shape[:2]); pv = im
                if k < 1: pv = cv2.resize(im, (max(2, int(im.shape[1] * k)), max(2, int(im.shape[0] * k))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(prev, f'f_{fr:06d}.jpg'), pv, [cv2.IMWRITE_JPEG_QUALITY, 82])
            t1 = time.time(); T['read'] += t1 - t0; T['images'] += 1
            grids = []; found = False
            if R is not None:
                n0 = len(R.out)
                if R.frame(fr, gray.astype(np.float32), seen) > 0: grids = [(o[3], o[4]) for o in R.out[n0:]]; found = True
            if not found: grids = images.grids_from_image(path); T['fallback'] += 1
            T['locate'] += time.time() - t1
        except Exception:
            continue
        for g, cf in grids:
            raw = blocks.frame_words(g, 235)                     # the block number can be read before any correction:
            an = ((int(raw[218]) >> 8 & 3) << 16) | ((int(raw[218]) & 0xFF) << 8) | (int(raw[219]) & 0xFF)
            if an in seen: continue                               # already decoded from a neighbouring image, skip the work
            t2 = time.time(); b = R.result(g, cf) if (R is not None and found) else blocks.audio_bits(g.copy(), cf); t3 = time.time(); T['correct'] += t3 - t2
            if b is None or b['audio_block'] in seen: continue
            seen.add(b['audio_block'])
            try: sp = (ec9.spectra(b['bits'], None, False) if b['version'] == 9 else decoder.spectra(b['bits'], None, False)).astype(np.float32)
            except LookupError: sp = None
            T['decode'] += time.time() - t3
            res.append((int(b['audio_block']), fr, int(b['version']), int(b['reel']), int(b['mode']), sp, bytes(b['grid'].astype(np.uint8)), int(b.get('fixed', 0)), packed(b['bits'])))
    if R is not None: T['quick'] = R.nquick; T['full'] = R.nfull
    return start, len(files), res, T


def work_frames(items, start, count):
    """one chunk of a frames file, in a worker process: the frames are already read and corrected, only their sound
    is left to decode. items: (block number, position in the timeline, revision, reel, mode, 430 bytes, grid bytes)"""
    one_thread()
    from srd import decoder, ec9
    res = []
    for n, fr, ver, reel, mode, raw, grid in items:
        bits = np.unpackbits(np.frombuffer(raw, np.uint8))[:3440].astype(np.int8)
        try: sp = (ec9.spectra(bits, None, False) if ver == 9 else decoder.spectra(bits, None, False)).astype(np.float32)
        except LookupError: sp = None
        res.append((n, fr, ver, reel, mode, sp, grid, 0, raw))
    return start, count, res, None


def frames_source(path):
    """-> 'srd' for a frames file, 'points' for the dots read from photographs (points.npz, alone or in its
    folder), None for a video or a folder of images"""
    low = path.lower()
    if os.path.isfile(path):
        if low.endswith('.srd') or low.endswith('_trames.npz'): return 'srd'
        if os.path.basename(low) == 'points.npz': return 'points'
    elif os.path.isdir(path) and os.path.exists(os.path.join(path, 'points.npz')): return 'points'
    return None


class Session:
    def __init__(self, source, opts):
        self.source = os.path.abspath(source); self.opts = opts; self.tmp = tempfile.mkdtemp(prefix='srd_player_')
        self.sid = int(time.time() * 1000) % 100000000; self.stopped = False
        self.lock = threading.Lock(); self.spec = {}; self.meta = {}; self.grid = {}; self.frames_bits = {}; self.undecodable = set(); self.segs = []; self.cut = [0, 0.0]; self.slow = False; self.holds = 0; self.cost = [0.0, 0]
        self.chunks = {}                       # start frame -> 'run' | 'done' | 'fail'
        self.orient = None; self.a = None; self.error = None; self.playhead = 0; self.export = None
        self.nframes = self.fps = self.width = self.height = None; self.reel = None; self.t0 = time.time()
        self.chunk = opts['chunk']; self.advance = opts['advance']; self.files = None; self.note = None; self.hint = (None, None)
        self.T = collections.Counter(); self.rawprev = False
        self.stat = dict(read_frames=0, read_time=0.0, wait_time=0.0, work_frames=0, t_work0=None)
        threading.Thread(target=self.run, daemon=True).start()

    # ---- decoding, ahead of the playhead ----
    def probe(self):
        import shutil
        if os.path.isfile(self.source) and shutil.which('ffprobe') and shutil.which('ffmpeg'):
            try:
                j = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                               'stream=width,height,r_frame_rate,nb_frames,duration:format=duration', '-of', 'json', self.source],
                                              capture_output=True, text=True, **_hidden()).stdout)
                st = j['streams'][0]; num, den = st['r_frame_rate'].split('/'); fps = float(num) / float(den)
                dur = float(st.get('duration') or j['format']['duration'])
                n = int(st['nb_frames']) if str(st.get('nb_frames', '')).isdigit() else int(round(dur * fps))
                return n, fps, int(st['width']), int(st['height']), 'ffmpeg'
            except Exception:
                pass
        r = subprocess.run([python_exe(), os.path.join(HERE, 'srd_extract_video.py'), self.source, '--probe', '--fps', str(self.opts['fps'])],
                           capture_output=True, text=True, **_hidden())
        if r.returncode != 0 or not r.stdout.strip(): raise RuntimeError((r.stderr or r.stdout or 'cannot read the source').strip().splitlines()[-1])
        n, fps, w, h, mode = json.loads(r.stdout.strip().splitlines()[-1])
        if mode == 'cv' and shutil.which('ffmpeg'): mode = 'ffmpeg'       # decoding outside this process is faster
        return n, fps, w, h, mode

    def close(self):
        """stops the decoding of this source and removes its temporary files"""
        self.stopped = True
        def clean():
            import shutil
            time.sleep(8); shutil.rmtree(self.tmp, ignore_errors=True)
        threading.Thread(target=clean, daemon=True).start()

    def calibrate(self):
        """orientation of the blocks and place of the track: first where it is expected, at several places in the
        scan; then, if nothing is found, across the whole width of the frame"""
        from srd import scan
        places = [int(self.nframes * k / 6) for k in (1, 3, 5, 2, 4)] + [0]      # the start is often a leader without sound
        seen = dict(perf=0, q=0.0, tries=0)
        def look(g, x0, x1):
            xa, xb = int(x0 * self.width), int(x1 * self.width); R = scan.Reader(None, True)
            for i in range(len(g)):
                R.frame(i, g[i][:, xa:xb].astype(np.float32))
                if R.K is not None: break
            seen['perf'] += R.nperf; seen['q'] = max(seen['q'], R.bestq); seen['tries'] += 1
            if R.K is not None: self.hint = (R.off, R.qref)
            return R.K
        # perforations in view at two or three moments, and not one block that reads between them: the other moments
        # would say the same, so the search is cut short (it used to take minutes on a video that cannot be read)
        hopeless = lambda: seen['perf'] >= 3 and (seen['tries'] >= 3 or (seen['tries'] >= 2 and seen['q'] < 0.8))
        self.note = 'looking for the SR-D track...'
        for s0 in places:
            self.orient = look(grab(self.source, self.info, s0, 2), self.opts['x0'], self.opts['x1'])
            if self.orient is not None: self.note = None; return
            if hopeless(): break
        # elsewhere in the width of the frame (the expected place can show the perforations and cut the blocks)
        self.note = 'looking for the SR-D track across the frame...'
        for s0 in (places[0], places[1]):
            g = grab(self.source, self.info, s0, 2)
            for x0 in [k * 0.06 for k in range(15)]:
                K = look(g, x0, x0 + 0.16)
                if K is not None:
                    self.orient = K; self.opts = dict(self.opts, x0=round(x0, 2), x1=round(x0 + 0.16, 2))
                    self.note = f'SR-D track found between {x0:.2f} and {x0 + 0.16:.2f} of the frame width'; return
            if hopeless(): break
        if seen['perf'] >= 3:
            raise RuntimeError(f"the perforations of the film are in view, but no SR-D block between them can be read: the fixed pattern of a block matches at {100 * seen['q']:.0f} % at best "
                               '(a readable block is above 93 %, and 50 to 65 % is what chance gives). Either this print has no SR-D track, or the video is too '
                               'compressed or too small for its dots to be read.')
        raise RuntimeError('no SR-D block found in this video. The reader for videos expects a scan that shows one whole film frame per image, '
                           'perforations included. For photographs of the track, or any other framing, put the images in a folder and open the folder instead.')

    def run(self):
        try:
            photos = os.path.isdir(self.source) and not self.opts.get('scan')
            W = self.opts['workers']
            from srd import rsfast
            self.compiled = rsfast.compiled()          # compiles the error correction once, before the workers need it
            with shared_pool(W) as ex:
                warm_f = ex.warm
                if frames_source(self.source):
                    self.run_frames(ex, frames_source(self.source)); return
                if photos:
                    self.run_photos_setup()
                else:
                    self.nframes, self.fps, self.width, self.height, mode = self.probe()
                    self.info = (self.nframes, self.fps, self.width, self.height, mode); self.bpf = BPS / self.fps
                    self.calibrate()
                    if self.opts.get('frames_only'):                      # where the track is, for srd_decode.py's other reading
                        import json
                        with open(self.opts['frames_only'] + '.json', 'w') as fh: json.dump(dict(x0=self.opts['x0'], x1=self.opts['x1'], nframes=int(self.nframes)), fh)
                    src = Frames(self.source, self.info, self.opts['x0'], self.opts['x1'], os.path.join(self.tmp, 'prev')); carry = None
                def take(target):
                    """the strips of one chunk, plus the first of the next (a block can be cut between two frames).
                    The frames are read one after the other; the source is moved only when the target is elsewhere."""
                    nonlocal carry
                    if src.pos is None or not (carry is not None and carry[0] == target) and src.pos != target:
                        if src.pos is not None and 0 < target - src.pos <= 3 * self.chunk:
                            while src.pos < target and src.read() is not None: pass
                        if src.pos != target: src.seek(target)
                        carry = None
                    strips = [carry[1]] if (carry is not None and carry[0] == target) else []; tr = time.time()
                    while len(strips) < self.chunk + 1:
                        fr = src.read()
                        if fr is None: break
                        strips.append(fr); self.stat['read_frames'] += 1
                    self.stat['read_time'] += time.time() - tr
                    carry = (target + self.chunk, strips[-1]) if len(strips) == self.chunk + 1 else None      # shared with the next chunk
                    return strips
                starts = list(range(0, self.nframes, self.chunk)); pending = {}
                while True:
                    if self.stopped:                                  # another source was opened: drop what is left
                        for f in pending: f.cancel()
                        break
                    for f in [f for f in pending if f.done()]:
                        s = pending.pop(f)
                        try: self.add(*f.result())
                        except Exception as e: self.chunks[s] = 'fail'; self.error = f'frames {s}+: {e}'
                    missing = [s for s in starts if s not in self.chunks]
                    if not missing and not pending: break
                    want = (max(0, int(self.playhead - self.advance - 4)) // self.chunk) * self.chunk
                    ahead = [s for s in missing if s >= want] if not photos else missing      # still images are read in order
                    target = ahead[0] if ahead else (missing[0] if missing else None)
                    if target is None or len(pending) >= W + 2: time.sleep(0.01); self.stat['wait_time'] += 0.01; continue
                    self.chunks[target] = 'run'
                    if photos:
                        pending[ex.submit(work_photos, self.files[target:target + self.chunk], target, self.tmp, self.orient, self.opts.get('fast', True), self.hint[0], self.hint[1], self.rawprev)] = target; continue
                    strips = take(target)
                    if not strips: self.chunks[target] = 'fail'; continue
                    pending[ex.submit(work_strips, np.stack(strips), target, min(self.chunk, self.nframes - target), self.orient, self.fast_now(), self.hint[0], self.hint[1], not self.fast_now())] = target
                if not photos and not self.stopped and self.a is not None and (self.fast_now() or self.export == 'wait'):
                    # A computer too slow for the careful reader read each block once, quickly. Once the whole
                    # video is read, the parts where blocks are missing are read again with the careful reader:
                    # what it recovers is there the next time those seconds are played, and in the exported
                    # files. With the careful reader the quick one has already gone over those parts, chunk by
                    # chunk, and a second pass brings a block or two in a thousand: it is done for an export,
                    # where every block counts, and not while playing.
                    first_fast = self.fast_now()
                    def holes(s0):
                        want = range(int(np.ceil(self.a + self.bpf * (s0 - 0.5))), int(np.ceil(self.a + self.bpf * (s0 + self.chunk + 0.5))))
                        have = sum(1 for n in want if n in self.spec)
                        return 0 < have < len(want)
                    with self.lock: redo = [s0 for s0 in starts if self.chunks.get(s0) == 'done' and holes(s0)]
                    before = len(self.spec); pending = {}; left = list(redo)
                    while (left or pending) and not self.stopped:
                        for f in [f for f in pending if f.done()]:
                            s0 = pending.pop(f)
                            try: self.add(*f.result())
                            except Exception: pass
                        self.note = f"reading again{', more carefully,' if first_fast else ''} the parts with missing blocks: {len(redo) - len(left) - len(pending)} of {len(redo)}"
                        if not left or len(pending) >= W + 2: time.sleep(0.02); continue
                        target = left.pop(0); strips = take(target)
                        if strips: pending[ex.submit(work_strips, np.stack(strips), target, min(self.chunk, self.nframes - target), self.orient, not first_fast, self.hint[0], self.hint[1])] = target
                    if self.stopped:
                        for f in pending: f.cancel()
                    elif redo: self.note = f'second reading: {len(self.spec) - before} more blocks'
                if not photos: src.close()
                if not self.spec and self.frames_bits:                 # blocks read, but no codebooks to decode their sound
                    self.write_wav(); raise RuntimeError(self.export[7:] if str(self.export).startswith('error: ') else str(self.export))
                if not photos: pass
                elif not self.spec:
                    raise RuntimeError('no SR-D audio block could be decoded from these images')
                else:
                    ks = sorted(self.spec); self.note = f'{len(ks)} blocks decoded from {len(self.files)} images, {ks[-1] - ks[0] + 1 - len(ks)} missing'
            if self.export == 'wait' and not self.stopped: self.write_wav()
        except Exception as e:
            self.error = str(e)
            if self.export in ('wait', 'writing'): self.export = 'error: ' + str(e)

    def run_frames(self, ex, kind):
        """A frames file (.srd), or the dots read from photographs (points.npz): there is no picture to follow,
        only sound. The blocks are laid on a timeline in the order of the file, a gap in their numbers leaving
        as many missing blocks, and their sound is decoded by the worker processes."""
        from srd import frames
        path = self.source
        if kind == 'points':
            # the dots of every block of every photograph: read, corrected and put in order by srd_photos.py
            folder = path if os.path.isdir(path) else os.path.dirname(path)
            self.note = 'reading the blocks from the dots of the photographs (this takes a while on a whole reel)...'
            out = os.path.join(self.tmp, 'points'); here = os.path.dirname(os.path.abspath(__file__))
            pr = subprocess.Popen([python_exe(), '-u', os.path.join(here, 'srd_photos.py'), folder, '-o', out, '--no-audio', '--workers', str(self.opts['workers'])],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
            last = ''
            for line in pr.stdout:
                if self.stopped: pr.kill(); return
                if line.strip(): last = line.strip(); self.note = 'reading the blocks from the dots of the photographs: ' + last[:120]
            pr.wait(); path = out + frames.EXT
            if not os.path.exists(path): raise RuntimeError('the blocks could not be read from these points: ' + (last or f'srd_photos.py ended with code {pr.returncode}'))
        fr = frames.load(path)
        if not fr: raise RuntimeError('no frame in this file')
        self.bpf = BPS / 24.0; self.fps = 24.0; self.width, self.height = 640, 360; self.advance = 0.0; self.orient = 0; self.framesmode = True
        items = []; pos = 0; prev = None
        for b in fr:
            if prev is not None:
                step = b['audio_block'] - prev['audio_block']
                pos += step if (b['reel'] == prev['reel'] and 0 < step <= 400) else 1       # a gap in the numbers: that many blocks are missing
            prev = b; items.append((int(b['audio_block']), int(pos / self.bpf), int(b['version']), int(b['reel']), int(b['mode']), packed(b['bits']), b''))
        self.nframes = items[-1][1] + 1; self.reel = items[0][3]
        import cv2
        card = np.full((360, 640, 3), 24, np.uint8)
        for k, text in enumerate((os.path.basename(self.source), f'{len(items)} frames: sound only, no picture')):
            cv2.putText(card, text[:60], (24, 150 + 44 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if k else 0.8, (200, 200, 200), 1, cv2.LINE_AA)
        self.card = cv2.imencode('.jpg', card)[1].tobytes()
        starts = list(range(0, self.nframes, self.chunk)); by = {}
        for it in items: by.setdefault(it[1] // self.chunk * self.chunk, []).append(it)
        self.note = None; pending = {}; W = self.opts['workers']
        while not self.stopped:
            for f in [f for f in pending if f.done()]:
                s = pending.pop(f)
                try: self.add(*f.result())
                except Exception as e: self.chunks[s] = 'fail'; self.error = f'frames {s}+: {e}'
            left = [s for s in starts if s not in self.chunks]
            if not left and not pending: break
            if not left or len(pending) >= W + 2: time.sleep(0.02); continue
            want = (max(0, int(self.playhead)) // self.chunk) * self.chunk          # what is about to be played first
            s = next((x for x in left if x >= want), left[0]); self.chunks[s] = 'run'
            if s not in by: self.chunks[s] = 'done'; continue                        # nothing but missing blocks there
            pending[ex.submit(work_frames, by[s], s, min(self.chunk, self.nframes - s))] = s
        for f in pending: f.cancel()
        if self.export == 'wait' and not self.stopped: self.write_wav()

    def run_photos_setup(self):
        """a folder of still images: photographs of the track that overlap, or the frames of a scan. Finds, on a few
        images, how the blocks are oriented, where they sit, and in which direction the film was shot. The rest is
        left to the worker processes, in small chunks so that the first seconds of sound come quickly."""
        import cv2
        from srd import images, scan, blocks
        files = sorted(os.path.join(self.source, f) for f in os.listdir(self.source) if os.path.splitext(f)[1].lower() in images.IMG_EXT)
        if len(files) < 2: raise RuntimeError('no images in this folder')
        raws = os.path.splitext(files[0])[1].lower() in images.RAW_EXT
        direction = None
        # RAW files: first the developed picture the camera stored in them (ten times faster to read). It is kept
        # only if, on the test images, its blocks follow one another without a hole from one image to the next;
        # otherwise (preview too small, or cropped across the track) the sensor data is read.
        for mode in (['preview'] if raws and not self.opts.get('raw') else []) + ['full']:
            gray = lambda f: ((images.read_raw_preview(f) if mode == 'preview' else images.read_raw_fast(f))[0] if raws else cv2.imread(f, cv2.IMREAD_GRAYSCALE).astype(np.float32))
            for s0 in (0, len(files) // 3, len(files) // 2):
                R = scan.Reader(None, True, halves=False); means = []; spans = []
                try:
                    for i, f in enumerate(files[s0:s0 + 3]):
                        n0 = len(R.out); R.frame(i, gray(f))
                        nums = [b['audio_block'] for b in (blocks.audio_bits(o[3].copy(), o[4]) for o in R.out[n0:]) if b is not None]
                        if nums: means.append((i, float(np.mean(nums)))); spans.append((min(nums), max(nums)))
                except Exception:
                    means = []
                if R.K is not None and len(means) >= 2:
                    if mode == 'preview':
                        spans.sort(); joined = len(spans) == len(files[s0:s0 + 3]) and all(spans[k + 1][0] <= spans[k][1] + 1 for k in range(len(spans) - 1))
                        if not joined: break
                        self.rawprev = True
                    self.orient = R.K; self.hint = (R.off, R.qref); direction = np.sign(means[-1][1] - means[0][1]); break
            if self.orient is not None: break
        if self.orient is None:                                        # the fast reader cannot be used: general reader
            for s0 in (0, len(files) // 3, len(files) // 2):
                means = []
                for i, f in enumerate(files[s0:s0 + 4]):
                    nums = [b['audio_block'] for b in (blocks.audio_bits(g.copy(), c) for g, c in images.grids_from_image(f)) if b is not None]
                    if nums: means.append((i, float(np.mean(nums))))
                if len(means) >= 2: direction = np.sign(means[-1][1] - means[0][1]); break
            if direction is None: raise RuntimeError('no SR-D block could be read in these images')
        if direction is not None and direction < 0: files.reverse()   # the film was shot tail first
        self.files = files; self.nframes = len(files); self.bpf = 1.0; self.fps = BPS; self.photos = True; self.advance = 0.0
        self.chunk = min(self.chunk, 4)
        self.reader = ('fast' if self.orient is not None else 'general') + (' (camera preview stored in the RAW files)' if self.rawprev else '')

    def add(self, start, count, res, T=None):
        with self.lock:
            if T and 'cut' in T:
                self.cut[0] += T['cut']; self.cut[1] += T['cover']
                if T.get('careful'): self.cost[0] += T['dt']; self.cost[1] += count       # time the careful reader takes per frame
                T = None
            if T: self.T.update(T)
            if res and self.reel is None:
                self.reel = collections.Counter(r[3] for r in res).most_common(1)[0][0]
            for n, fr, ver, reel, mode, sp, grid, fixed, bits in res:
                real = n
                if self.files is not None:
                    if reel != self.reel: continue
                else:
                    # A video can hold several film elements one after the other (a leader, an advertisement, a
                    # trailer): each has its own reel number and its own block numbers, which can overlap. Within
                    # one element, block number minus (blocks per frame x frame) is constant. Each element gets a
                    # shift that puts its blocks where they play in the video, so the sound follows the picture
                    # across the splices. The first element met keeps its own numbers.
                    c = n - self.bpf * fr
                    seg = next((g for g in self.segs if g[0] == reel and abs(c - g[1]) < 300), None)
                    if seg is None:
                        seg = (reel, c, 0 if not self.segs else int(round(self.segs[0][1] - c))); self.segs.append(seg)
                    n = n + seg[2]
                # every corrected frame, decodable here or not, in the order of the picture. Two blocks can claim the
                # same instant (a leader carries test frames and loader packets side by side): both are kept here,
                # for the frames file, and the first one met gets the sound.
                self.frames_bits.setdefault((n, reel, real), (bits, ver, mode, real, reel))
                if sp is None: self.undecodable.add(n); continue
                if n in self.spec: continue
                self.spec[n] = sp; self.meta[n] = (fr, ver, mode, fixed); self.grid[n] = grid
            # a = audio block at the centre of frame 0 (the blocks advance by bpf per frame)
            if len(self.meta) >= 8:
                byf = collections.defaultdict(list)
                for n, m_ in self.meta.items(): byf[m_[0]].append(n)
                if self.files is None:
                    self.a = float(np.median([np.mean(v) - self.bpf * f for f, v in byf.items() if len(v) >= 2] or [np.mean(v) - self.bpf * f for f, v in byf.items()]))
            self.chunks[start] = 'done'
            if self.files is not None and self.spec:
                # still images: time is counted in audio blocks from the first one. Everything before the first image
                # not read yet can be played (less a few blocks that the next images may still bring).
                m = next((s for s in range(0, self.nframes, self.chunk) if self.chunks.get(s) not in ('done', 'fail')), None)
                first = min(self.spec); last = max(self.spec)
                self.prefix = last if m is None else max([n for n, m_ in self.meta.items() if m_[0] < m] or [first]) - 8
                per = (last - first + 1) / max(1, max(m_[0] for m_ in self.meta.values()) + 1)        # blocks per image so far
                self.span = int(last - first + 1 + (0 if m is None else max(0, self.nframes - 1 - max(m_[0] for m_ in self.meta.values())) * per))
                self.first = first; self.a = float(first); self.bpf = 1.0; self.fps = BPS; self.advance = 0.0
                done = sum(1 for v in self.chunks.values() if v in ('done', 'fail'))
                self.note = None if m is None else f'reading the images: {min(self.nframes, done * self.chunk)} of {self.nframes}'
            self.stat['work_frames'] += count
            if self.stat['t_work0'] is None: self.stat['t_work0'] = time.time()

    # ---- audio ----
    def block_at(self, t):
        """audio block that plays at picture time t (seconds)"""
        return None if self.a is None else self.a + self.bpf * (t * self.fps - self.advance)

    def ready(self, n0, n1):
        """True if every chunk that can hold blocks n0..n1 has been processed"""
        if self.files is not None:
            done = all(self.chunks.get(s) in ('done', 'fail') for s in range(0, self.nframes, self.chunk))
            return done or n1 <= getattr(self, 'prefix', -1)      # once everything is read, the end can be played too
        f0 = (n0 - self.a) / self.bpf - 1.5; f1 = (n1 - self.a) / self.bpf + 1.5
        for s in range(0, self.nframes, self.chunk):
            if s + self.chunk + 1 > f0 and s < f1 and self.chunks.get(s) not in ('done', 'fail'): return False
        return True

    def ahead(self, n0):
        """seconds of sound that can be played without waiting, from block n0"""
        if self.a is None: return 0.0
        if self.files is not None:
            done = all(self.chunks.get(s) in ('done', 'fail') for s in range(0, self.nframes, self.chunk))
            return 1e6 if done else max(0.0, (getattr(self, 'prefix', n0) - n0) / BPS)
        f = (n0 - self.a) / self.bpf; s = int(max(0, f - 1.5) // self.chunk) * self.chunk; end = s
        while end < self.nframes and self.chunks.get(end) in ('done', 'fail'): end += self.chunk
        if end >= self.nframes: return 1e6
        return max(0.0, (end - 1.5 - f) / self.fps)

    def pcm(self, n0, count):
        """-> (int16 [count * 512, 6] in WAV order L R C LFE Ls Rs, flags per block: 1 decoded, 0 concealed)"""
        from srd import decoder
        with self.lock:
            sp = []; flags = []; where = []; last = None; gap = 0
            for n in range(n0 - 9, n0 + count):
                s = self.spec.get(n)
                if s is not None: last = s; gap = 0
                else: gap += 1
                if n >= n0 - 1:
                    sp.append(last if (last is not None and gap <= 8) else np.zeros((6, 2, 256), np.float32))
                    if n >= n0: flags.append(1 if s is not None else 0); where.append(self.meta[n][0] if n in self.meta else -1)
        au = decoder.synthesize([x.astype(np.float64) for x in sp])[:, BLOCK:BLOCK + count * BLOCK]
        L, R, Ls, Rs, C, LFE = au; y = np.stack([L, R, C, LFE, Ls, Rs]) * self.opts['gain']
        a = np.abs(y); y = np.where(a > 0.7, np.sign(y) * (0.7 + 0.29 * np.tanh((a - 0.7) / 0.29)), y)
        return (y.T * 32767).astype('<i2'), flags, where

    def write_wav(self):
        import srd_decode
        from srd import decoder
        base = os.path.splitext(os.path.basename(self.source.rstrip('/\\')))[0] or 'srd'; fpath = None
        with self.lock:
            fk = sorted(self.frames_bits); ks = sorted(self.spec)
            if fk and self.opts.get('frames_only'):                       # asked for the frames alone
                from srd import frames
                B = np.unpackbits(np.frombuffer(b''.join(self.frames_bits[n][0] for n in fk), np.uint8).reshape(len(fk), 430), axis=1).astype(np.int8)
                fpath = frames.save(self.opts['frames_only'], [self.frames_bits[n][3] for n in fk], B, [self.frames_bits[n][1] for n in fk], [self.frames_bits[n][2] for n in fk], [self.frames_bits[n][4] for n in fk])
                self.export = f'done: {fpath} ({len(fk)} frames)'; return
            if fk:                                                        # the corrected frames themselves, a few megabytes
                B = np.unpackbits(np.frombuffer(b''.join(self.frames_bits[n][0] for n in fk), np.uint8).reshape(len(fk), 430), axis=1).astype(np.int8)
                for parent in (os.path.dirname(self.source.rstrip('/\\')), os.path.expanduser('~')):
                    try:
                        os.makedirs(os.path.join(parent, 'srd_decoded'), exist_ok=True)
                        from srd import frames
                        fpath = frames.save(os.path.join(parent, 'srd_decoded', base), [self.frames_bits[n][3] for n in fk], B, [self.frames_bits[n][1] for n in fk], [self.frames_bits[n][2] for n in fk], [self.frames_bits[n][4] for n in fk]); break
                    except OSError: fpath = None
            if not ks:
                self.export = (f'error: {len(fk)} blocks were read, but their sound cannot be decoded here: revision 11 needs codebooks.npz (see the README). The corrected frames were written to {fpath}' if fpath else 'error: nothing decoded'); return
            sp = []; last = None; gap = 0; missing = 0
            for n in range(ks[0], ks[-1] + 1):
                s = self.spec.get(n)
                if s is not None: last = s; gap = 0
                else: gap += 1; missing += 1
                sp.append((last if gap <= 8 else np.zeros_like(last)).astype(np.float64))
        audio = decoder.synthesize(sp); L, R, Ls, Rs, C, LFE = audio
        st = np.stack([L + 0.707 * C + 0.707 * Ls + 0.5 * LFE, R + 0.707 * C + 0.707 * Rs + 0.5 * LFE])
        amp, gain = srd_decode.level(audio, st, 'loud')
        for parent in (os.path.dirname(self.source.rstrip('/\\')), os.path.expanduser('~')):      # next to the source, else the home folder
            folder = os.path.join(parent, 'srd_decoded'); out = os.path.join(folder, base)
            try:
                os.makedirs(folder, exist_ok=True)
                srd_decode.write_wav(out + '_5.1.wav', amp(np.vstack([L, R, C, LFE, Ls, Rs])))
                srd_decode.write_wav(out + '_stereo.wav', amp(st)); srd_decode.write_wav(out + '_centre.wav', amp(C)); break
            except OSError as e:
                err = e
        else:
            self.export = f'error: cannot write the WAV files ({err})'; return
        self.export = f'done: {out}_5.1.wav, _stereo.wav, _centre.wav, .srd ({len(ks)} blocks decoded, {missing} concealed, {len(sp) * BLOCK / RATE:.1f} s)'

    def fast_now(self):
        """-> True to read the next chunk of a video quickly, False to read it carefully.
        Asked for on the command line: as asked. Otherwise playing starts with the careful reader, the one used for
        exports, which leaves far fewer missing blocks to conceal, and stays with it as long as the computer
        can read the film clearly faster than it plays; if it cannot, the quick reader takes over for good."""
        if self.opts.get('quality'): return self.opts.get('fast', True)
        if self.slow: return True
        # What counts is what the computer can do, not what it did: while playing, the reading waits for the
        # sound to be used, so frames read per second of clock only shows the speed of the film. The measure is
        # the time each process spends on a chunk, times the number of processes.
        t, n = self.cost
        if n >= 12 * self.chunk and self.opts['workers'] * n / max(1e-3, t) < 1.0 * (self.fps or 24): self.slow = True     # only when it truly cannot follow
        return self.slow

    def framing(self):
        """-> a warning when the video does not show the whole height of the film frame, else None. A film frame
        holds four blocks; a scan shows three of them whole and the fourth cut between the bottom of one image and
        the top of the next. If the two pieces do not add up to the whole block, it cannot be read."""
        n, c = self.cut
        if n < 12 or c / n >= 0.9: return None
        return (f'framing: the video does not show the whole height of the film frame. Of the block cut between two images, only {100 * c / n:.0f} % is in view, '
                'so about one block in four cannot be read and will be concealed. A scan that shows the four perforations of each frame entirely is needed.')

    def detail(self):
        T = self.T; n = T.get('images', 0)
        if not n: return None
        fits = T.get('quick', 0) + T.get('full', 0)
        return (f"per image: read {1000 * T['read'] / n:.0f} ms, find blocks {1000 * T['locate'] / n:.0f} ms, correct {1000 * T['correct'] / n:.0f} ms, "
                f"decode {1000 * T['decode'] / n:.0f} ms" + (f"; quick fits {100 * T.get('quick', 0) // fits} %" if fits else '')
                + (f"; {T['fallback']} of {n} images by the general reader" if T.get('fallback') else ''))

    def status(self):
        with self.lock:
            starts = list(range(0, self.nframes or 0, self.chunk))
            return dict(sid=self.sid, path=self.source, ready=self.a is not None, error=self.error, frames=(getattr(self, 'span', None) or self.nframes) if self.files is not None else self.nframes,
                        images=self.nframes, fps=self.fps, chunk=self.chunk, a=self.a,
                        bpf=getattr(self, 'bpf', None), advance=self.advance, photos=self.files is not None, reader=getattr(self, 'reader', None), note=self.note, compiled=getattr(self, 'compiled', None), framing=self.framing(), soundonly=bool(getattr(self, 'framesmode', False)), careful=(None if (self.files is not None or getattr(self, 'framesmode', False)) else not (self.opts.get('fast', True) if self.opts.get('quality') else self.slow)), missing=((max(self.spec) - min(self.spec) + 1 - len(self.spec)) if self.spec else 0), capacity=(self.opts['workers'] * self.cost[1] / max(1e-3, self.cost[0]) / (self.fps or 24)) if self.cost[1] else None, x0=self.opts['x0'], x1=self.opts['x1'], reel=self.reel, decoded=len(self.spec),
                        chunks=''.join({'done': '2', 'run': '1', 'fail': '3'}.get(self.chunks.get(s), '0') for s in starts),
                        finished=bool(starts) and all(self.chunks.get(s) in ('done', 'fail') for s in starts), export=self.export,
                        name=os.path.basename(self.source), elapsed=time.time() - self.t0, workers=self.opts['workers'],
                        read_fps=(self.stat['read_frames'] / self.stat['read_time']) if self.stat['read_time'] > 0.5 else None,
                        reader_idle=self.stat['wait_time'],
                        detail=self.detail(), photo_speed=((getattr(self, 'prefix', 0) - getattr(self, 'first', 0)) / BPS / max(1e-3, time.time() - self.stat['t_work0'])) if (self.files is not None and self.stat['t_work0']) else None,
                        speed=(self.stat['work_frames'] / self.fps / max(1e-3, time.time() - self.stat['t_work0'])) if (self.stat['t_work0'] and self.fps and not starts == [] and not all(self.chunks.get(s) in ('done', 'fail') for s in starts)) else None)


class App:
    """the source being played; another one can be opened from the page"""
    def __init__(self, base):
        self.base = base; self.S = None; self.lock = threading.Lock(); self.message = None

    def open(self, path):
        path = os.path.abspath(os.path.expanduser(path.strip().strip('"')))
        if not os.path.exists(path): raise ValueError(f'not found: {path}')
        if os.path.isfile(path) and os.path.splitext(path)[1].lower() in ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.dng', '.cr2', '.cr3', '.nef', '.arw', '.raf', '.orf', '.rw2', '.pef'):
            path = os.path.dirname(path)                               # one image chosen: take its folder
        folder = os.path.isdir(path); o = dict(self.base)
        if o.get('advance_default'): o['advance'] = 0.0 if (folder and not o.get('scan')) or frames_source(path) else 26.0
        if o.get('quality') is None: o['fast'] = not folder            # images: careful reading; video: one read per block
        with self.lock:
            if self.S is not None: self.S.close()
            self.S = Session(path, o)
        return self.S

    def pick(self, kind):
        """a file or folder dialog on this computer (a web page cannot learn real paths by itself). It runs in a
        process of its own: window toolkits want the main thread, which here belongs to the server."""
        code = ("import tkinter as tk; from tkinter import filedialog; r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); r.update(); "
                + ("p = filedialog.askdirectory(parent=r, title='Folder of images of the SR-D track')" if kind == 'folder'
                   else "p = filedialog.askopenfilename(parent=r, title='Video scan with an SR-D track, frames file (.srd) or points.npz')")
                + "; import sys; sys.stdout.buffer.write((p or '').encode('utf-8'))")
        r = subprocess.run([python_exe(), '-c', code], capture_output=True, **_hidden())
        if r.returncode: raise RuntimeError((r.stderr.decode('utf-8', 'replace').strip().splitlines() or ['?'])[-1])
        return r.stdout.decode('utf-8').strip()


def make_handler(A):
    page = open(os.path.join(HERE, 'srd_player.html'), 'rb').read()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def send(self, code, body, ctype='application/json', headers=()):
            if isinstance(body, (dict, list)): body = json.dumps(body).encode()
            self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            for k, v in headers: self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}; S = A.S
            try:
                if u.path == '/': return self.send(200, open(os.path.join(HERE, 'srd_player.html'), 'rb').read(), 'text/html; charset=utf-8')
                if u.path == '/pick':
                    try: return self.send(200, dict(path=A.pick(q.get('kind', 'file')) or ''))
                    except Exception as e: return self.send(200, dict(path='', error='no file dialog available here (' + str(e) + '): type the path instead'))
                if u.path == '/open':
                    try: s2 = A.open(q.get('path', '')); return self.send(200, dict(sid=s2.sid))
                    except Exception as e: return self.send(200, dict(error=str(e)))
                if S is None: return self.send(200, dict(empty=True)) if u.path == '/status' else self.send(404, b'', 'text/plain')
                if 'sid' in q and int(q['sid']) != S.sid: return self.send(410, b'', 'text/plain')       # asked for a source since replaced
                if u.path == '/status':
                    if 'playhead' in q: S.playhead = float(q['playhead'])
                    if 'advance' in q and S.files is None: S.advance = float(q['advance'])
                    return self.send(200, S.status())
                if u.path == '/frame':
                    if getattr(S, 'card', None): return self.send(200, S.card, 'image/jpeg')      # a frames file: no picture
                    p = os.path.join(S.tmp, 'prev', f'f_{int(q["i"]):06d}.jpg')
                    if not os.path.exists(p): return self.send(404, b'', 'text/plain')
                    return self.send(200, open(p, 'rb').read(), 'image/jpeg')
                if u.path == '/pcm':
                    if S.a is None: return self.send(202, b'', 'text/plain')
                    n0 = int(q['b']); cnt = min(int(q.get('n', 47)), 400)
                    if not S.ready(n0 - 1, n0 + cnt): return self.send(202, b'', 'text/plain')
                    y, flags, where = S.pcm(n0, cnt)
                    return self.send(200, y.tobytes(), 'application/octet-stream', [('X-Flags', ''.join(map(str, flags))), ('X-Frames', ','.join(map(str, where)))])
                if u.path == '/held':               # the page ran out of sound and had to wait
                    S.holds += 1
                    if S.holds >= 3 and not S.opts.get('quality'): S.slow = True      # careful reading does not keep up here: quick from now on
                    return self.send(200, dict(holds=S.holds))
                if u.path == '/ahead': return self.send(200, dict(seconds=S.ahead(int(q['b']))))
                if u.path == '/grid':
                    n = int(q['b'])
                    with S.lock:
                        g = S.grid.get(n); m = S.meta.get(n)
                    if not g: return self.send(404, b'', 'text/plain')       # not read yet, or a frames file (it holds no dots)
                    return self.send(200, dict(grid=base64.b64encode(g).decode(), frame=m[0], version=m[1], mode=m[2], fixed=m[3]))
                if u.path == '/export':
                    if S.status()['finished']:
                        def _w():
                            try: S.write_wav()
                            except Exception as e: S.export = 'error: ' + str(e)
                        S.export = 'writing'; threading.Thread(target=_w, daemon=True).start()
                    else: S.export = 'wait'
                    return self.send(200, dict(export=S.export))
                self.send(404, b'', 'text/plain')
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                try: self.send(500, dict(error=str(e)))
                except Exception: pass
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', nargs='?', help='video file, or folder of images; without one, choose it in the page')
    ncpu = os.cpu_count() or 2
    ap.add_argument('--workers', type=int, default=max(1, ncpu - 8 if ncpu >= 16 else ncpu - 2), help='processes reading the blocks (some cores are left to the video decoder)')
    ap.add_argument('--no-hwaccel', action='store_true', help='do not let ffmpeg decode the video on the graphics card')
    ap.add_argument('--advance', type=float, default=None, help='frames by which the digital sound leads the picture on the film (default 26 for a video, 0 for a folder of images)')
    ap.add_argument('--scan', action='store_true', help='a folder holds the numbered frames of a scan (whole film frames, track near the left edge): read it like a video')
    ap.add_argument('--x0', type=float, default=0.03, help='left edge of the SR-D track, as a fraction of the frame width')
    ap.add_argument('--x1', type=float, default=0.17, help='right edge of the SR-D track')
    ap.add_argument('--fps', type=float, default=24.0, help='frame rate of a folder of frames')
    ap.add_argument('--chunk', type=int, default=12, help='frames per work unit')
    ap.add_argument('--gain', type=float, default=10.0, help='playback gain in dB (the exported files are levelled separately)')
    ap.add_argument('--quality', choices=['fast', 'best'], default=None, help="'fast': one read per block (default for playing); 'best': several reads per block, slower, more blocks (default for --export)")
    ap.add_argument('--raw', action='store_true', help='RAW files: always read the sensor data, never the preview stored by the camera (slower; --export does it)')
    ap.add_argument('--bits', type=int, choices=[16, 24], default=24, help='sample size of the exported WAV files (default 24)')
    ap.add_argument('--frames-only', metavar='FILE', help='with --export: write only the corrected frames to this .srd file, no WAV (used by srd_decode.py on videos)')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--export', action='store_true', help='no player: decode everything, write the WAV files, quit')
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    if a.no_hwaccel: HWACCEL.clear()
    base = dict(workers=a.workers, advance=26.0 if a.advance is None else a.advance, advance_default=a.advance is None, scan=a.scan, x0=a.x0, x1=a.x1,
                fps=a.fps, chunk=a.chunk, gain=10 ** (a.gain / 20), raw=a.raw or a.export, frames_only=a.frames_only, quality=a.quality, fast=(a.quality or 'fast') == 'fast')
    import srd_decode
    srd_decode.BITS = a.bits
    A = App(base)
    if not a.export: threading.Thread(target=lambda: shared_pool(base['workers']).__enter__(), daemon=True).start()      # the processes get ready while the page opens
    if a.export:
        if not a.source: sys.exit('--export needs a source')
        if a.quality is None: base['quality'] = 'best'; base['fast'] = False
        try: S = A.open(a.source)
        except ValueError as e: sys.exit(str(e))
        S.export = 'wait'; last = -1; lastnote = None
        while True:
            st = S.status()
            if st['error'] and not st['frames']: sys.exit('error: ' + st['error'])
            if st['frames']:
                done = st['chunks'].count('2') + st['chunks'].count('3')
                if done != last: print(f'  {done}/{len(st["chunks"])} chunks, {st["decoded"]} blocks decoded ({st["elapsed"]:.0f} s)', flush=True); last = done
            if st.get('note') and st['note'] != lastnote: lastnote = st['note']; print('  ' + lastnote, flush=True) if not lastnote.startswith('reading again') or lastnote.endswith(' 0 of ' + lastnote.rsplit(' ', 1)[-1]) else None
            if st['export'] and st['export'] != 'wait' and st['export'] != 'writing':
                if st.get('framing'): print('  ' + st['framing'])
                print(st['export']); break
            if st['error'] and st['finished'] and not st['decoded']: sys.exit('error: ' + st['error'])
            time.sleep(0.5)
        return
    url = f'http://127.0.0.1:{a.port}/'
    try: srv = ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(A))
    except OSError:                                    # the player is already running: hand it the source and leave
        import urllib.request, urllib.parse
        try:
            if a.source: urllib.request.urlopen(url + 'open?path=' + urllib.parse.quote(os.path.abspath(a.source)), timeout=10).read()
            else: urllib.request.urlopen(url + 'status', timeout=10).read()
        except Exception: sys.exit(f'port {a.port} is used by another program: try --port {a.port + 1}')
        print('The player is already running: ' + url)
        if not a.no_browser: webbrowser.open(url)
        return
    if a.source:
        try: A.open(a.source)
        except ValueError as e: sys.exit(str(e))
    print(f'SR-D player: {url}   (Ctrl+C to quit)')
    if not a.no_browser: threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
