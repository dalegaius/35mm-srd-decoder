# 35mm-srd-decoder

An open decoder for **Dolby SR-D**, the 5.1 digital soundtrack printed between the perforations of
35 mm release prints. It goes from photographs or scans of the film to 5.1 audio, with no Dolby hardware
in the playback path.

Both codec revisions found on film are decoded:

| | Revision 9 ("EC9") | Revision 11 ("EC11") |
|---|---|---|
| Needs data from a hardware dump | **no** | yes, the mantissa codebooks only |
| Checked against an independent reference | not yet | yes, the DTS disc of the same reel |
| Tested on | a 1999 trailer, a 2007 cinema ad, rating cards, a Dolby leader | a 2005 feature reel, a 2006 trailer |

## Work in progress

This is research code, not a finished product. It decodes, and the result is good, but read
`docs/STATUS.md` before relying on it: it says what is established, what is measured, and what is still
assumed. Expect rough edges, and please report what breaks.

## Install

```
pip install -r requirements.txt
```

Python 3.9 or later.

## Use

### The window

Double-click `Decode SR-D (Windows).bat` or `Decode SR-D (Mac).command`, choose a folder. What happens
depends on what the folder holds:

| Folder contents | What runs |
|---|---|
| Camera RAW/ images | `srd_prepare.py`, then `srd_photos.py`: the path that recovers the most blocks |
| `points.npz` and `rapport.csv` from an earlier run | `srd_photos.py` only |
| Other images (JPEG, PNG, TIFF), or `.npz` block files from the video extractor | `srd_decode.py` |

The result goes to a `srd_decoded` folder inside the one you chose: `name_5.1.wav` (L R C LFE Ls Rs),
`name_stereo.wav`, `name_centre.wav`, 48 kHz 16 bit. The window shows the current step, the elapsed time
and an estimate of the time left.

### The player

```
python srd_player.py
```

or double-click `Play SR-D (Windows).bat`. A page opens in your browser. **Open video...** and **Open image
folder...** choose the source; another one can be opened at any time without restarting the tool (a path
can also be pasted in the field next to the buttons, or given on the command line, or dropped on the
launcher). The page shows the scan and plays the
sound **decoded from its SR-D blocks**, with the block being played, its corrected dots, and the level of the
six channels. The scan is read and decoded in parallel, a little ahead of the playhead; on a machine with
many cores this keeps up with playback, on a small one it buffers. `Export WAV` writes the three WAV files to
a `srd_decoded` folder next to the scan; `python srd_player.py scan.mp4 --export` does the same without the
player, with more careful reading.

On film the digital sound is printed ahead of the picture it belongs to, nominally by 26 frames. The player
applies that advance, and the field next to the Play button changes it while playing: scans are not always
framed the same way.

A **folder of images** works as well: photographs of the track that overlap, or the frames of a scan. Give
the folder instead of a video.
Photographs do not follow each other at a steady pace, so time is counted in audio blocks and the picture is the
image that holds the block being heard. The images are read in order while you watch: everything already read
can be played, and playback waits when it catches up with the reading. `--scan` reads a folder of whole numbered film frames the way a video
is read.

**RAW photographs** (DNG and other formats built like a TIFF) usually carry a developed JPEG picture stored by
the camera. When that picture is large enough and its blocks follow one another without a hole on the first
images, the player reads it instead of the sensor data: about five times faster. `--raw` forces the sensor
data, and so does `--export`. The picture can be cropped by the camera (aspect ratio setting), in which case
it holds fewer blocks per image than the sensor data.

Videos OpenCV cannot read (AV1, for instance) need `ffmpeg` on the PATH. `--x0` and `--x1` give the position
of the SR-D track in a video when it is not near the left edge of the frame.

### The command line

```
python srd_decode.py path/to/images -o myreel            # images, grid files, .npz block files
python srd_prepare.py photos_dng -o work --no-crops      # RAW photos: read every block once
python srd_photos.py work -o work/myreel                 # correct, combine the reads, decode
python srd_extract_video.py scan.mkv -o blocks.npz       # film scans delivered as video
```

`srd_decode.py` also reads 722-byte grid files such as the `output.bin` of davidferguson/dolby-srd's
srd-recognize, and `.npy` arrays of shape (n, 19, 38).

| Option of `srd_decode.py` | Effect |
|---|---|
| `--workers N` | read images in parallel |
| `--level loud` / `peak` | output level: average at -20 dBFS (default), or highest sample at 0.89 |
| `--max-gap N` | conceal up to N missing blocks in a row by repeating the previous one (default 8) |
| `--no-ser` | EC11: disable the noise reconstruction of quantization error |
| `--surround-delay N` | delay the surrounds by N samples; off by default |
| `--restore` | soften codec artifacts; does not recover lost information |

`srd_photos.py` is the better tool when a block appears in several photographs: a block that fails in
every photograph is retried by **adding its reads together** before thresholding, which often turns two
poor reads into a good one. It also writes `name_manquants.csv`, the blocks still missing and the
photographs they appear in, so that you know what to shoot again.

### Photographing the blocks

- At least 3.5 pixels per dot; 5 is comfortable.
- Each block should appear in **two** photographs. With six blocks per photograph, advance three blocks
  between shots.
- Blocks in the middle of the frame read at 94 to 99%, blocks at the edges often below 15%: what matters
  is that every block is near the middle of at least one photograph.
- Even, diffuse backlight, the camera parallel to the film, focus on the blocks.
- The block finder locates and orients blocks on its own, including mirrored film.

Film scans published as compressed video are a harder source: below about 98.5% of dots read correctly,
almost no block survives the error correction. `srd_extract_video.py` handles the good ones.

## Help the project: send us your frames

Every tool writes, next to the WAV files, a small file whose name ends with `_trames.npz` (*trames* is
French for frames). It holds the audio frames of the print once read and corrected: the 3,440 bits of each
block, its number, the reel, the revision and the mode word. A minute of film is about 3 MB.

**These files are what moves the format work forward**, much more than pictures do:

- Revision 11 codes its mantissas with codebooks that follow no rule. We are learning them from film
  (`docs/CODEBOOKS_FROM_FILM.md`); some have never been met and others too rarely. Any revision 11 print helps,
  quiet passages above all.
- Prints differ: three mode words and two ways of filling the end of a frame have been seen so far. Yours may
  show something new.
- A print that reads badly or decodes wrong is the most useful of all.

The file is written **even when the sound cannot be decoded**: a revision 11 print read without
`codebooks.npz` still gives its frames.

To send one, open an issue on this repository and say what the print is (title, reel, year if you know it):
we will get in touch. Please do not attach the file to a public issue: it is the soundtrack of a film in
compressed form. If you have a reference for the same passage (the DTS disc of the print, a recording of a
cinema processor), say so: that is what lets the values of the codes be learned.

## The EC11 codebooks

Revision 11 codes its mantissas with 36 prefix codes that Dolby chose from statistics. They follow no
rule, so this repository cannot contain them as a formula, and it does not contain them as data. You
generate them once, from a dump of hardware you own:

```
python tools/extract_tables.py your_dump.bin
```

The dump is the 128 KB flash marked **84147** on a Dolby **Cat. No. 673A** card, firmware 3.00. The tool
checks what it reads and writes `codebooks.npz`, a plain file (code lengths and code values, format in
`srd/codebooks.py`) that stays on your machine and is in `.gitignore`. A `tables.npz` made by an earlier
version of this repository can be converted with the same command.

The codebooks can also be learned from film, without any dump: see `docs/CODEBOOKS_FROM_FILM.md` for the
method and how far it has gone (most of them, from 43 seconds of one reel).

Everything else is rules written in this repository. **A revision 9 print needs no dump at all.**
Read `NOTICE.md` for why the project is built this way.

## How it works

`docs/FORMAT.md` describes the format in full. In short:

| Stage | Detail |
|---|---|
| Grid | 76 x 76 dots, 2 x 4 dots per byte, 722 bytes per block, 4 blocks per film frame |
| Error correction | outer RS(87,67) x 8 and inner RS(177,157) x 3 over GF(256), poly 0x187, first root 120. Symbol positions are generated from rules (`srd/layout.py`). A block is accepted only if all 11 codewords agree on the final grid |
| Frame | 16-bit words from the message symbols of the three inner codewords, de-whitened: word w XOR (0xD944 + w x 0x2777) mod 65536 |
| Header | word 0 = mode (0x0000, 0x4000 and 0x8000 seen), word 1 high byte = revision (9 or 11) |
| Audio | 3,440 bits per block for six channels, 512 samples at 48 kHz, stream order L, R, Ls, Rs, C, LFE |
| Synthesis | **evenly stacked TDAC**: half-block 0 cos(2 pi / N (n + 128) k), half-block 1 sin(...), N = 512, hop 256, **KBD window alpha 4** |
| Coupling | above 3 kHz (EC9) or 4.7 kHz (EC11) the channels share one composite signal, which only gives the shape of each band; every channel has its own absolute level per band |

Two points cost the most to find and are worth stating plainly. The transform is **evenly stacked**, not
the odd stacking of AC-3: using the wrong one shifts every frequency by 47 Hz and makes speech sound
metallic. And the window is **KBD alpha 4**.

The format is described in **US patent 5,583,962** (Dolby Laboratories, filed 1991), now expired. Revision
9 follows it closely.

## Credits

**Mike Saur** and **Alexis Ghnassia**, equally. With thanks to **David Ferguson**, whose `dolby-srd`
documented the format publicly and provides a block reader, and to **furrtek** for the flash dump used
during development. See `NOTICE.md`.

## Licence

**GNU GPL v3 or later**, for the source code in this repository only. Any version you build on must stay
free software. See `LICENSE` and `NOTICE.md`.
