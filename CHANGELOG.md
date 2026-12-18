# Changes

## December 2026

**The player opens frames files and points files.** A `.srd` file (yours, or one somebody sent) plays at once:
there is nothing left to read, only the sound to decode, so it starts in a second or two. A `points.npz` file
from `srd_prepare.py` (or its folder) is first read and corrected by `srd_photos.py`, which takes a while on a
whole reel, then plays the same way. There is no picture in either: the page shows a card with the file name,
and everything else works (timeline, missing blocks, level meters, export).

**A whole reel decodes several times faster once its blocks are read.** The frames of a long reel are decoded
by several processes side by side, and each frame faster (its fields are read with a shift on one integer
instead of bit by bit, each band is handled at once). On 42 s of a revision 11 reel: 37 s to 18 s with one
process, 10 s with two. Revision 9 files come out identical to the bit. Revision 11 files differ from earlier
versions by their noise only: the noise the format adds to each value is now drawn from a generator started
afresh for every frame from its block number, so the result no longer depends on how the work is shared out
or on which other frames are missing (the old and the new file are 32 dB apart, which is the level of that
noise).

**Opening a file in the player is quicker.** The reading processes are kept from one source to the next and get
ready while the page opens, instead of being started again for every file: first blocks after 8 s instead of
31 s on the first file opened, on the test machine.

Tried and not kept: compiling the reading of the dots with Numba (OpenCV already does it as fast; 3 % at best),
and a faster transform for the sound synthesis (it is 0.4 s for 6 s of sound, not worth it).

**Faster again, mostly on damaged scans.** Measured on samples of two test videos, reader alone, against the
version before the speed work: 3.5 times faster on a clean trailer, and on a badly damaged one 42 s to 16 s
since the last entry, with the same blocks.
- The error correction is compiled when Numba is installed (`pip install numba`; the launchers try to install
  it, and nothing changes without it except the speed). Same answers as the plain version on 30,000 words.
- The sharpened strip of a frame is kept instead of being rebuilt at every reading of a block.
- A join of two pieces of a cut block that gives the very same dots as one already tried is not corrected twice.
- The outer codewords are taken in two passes (those that correct by themselves, then the others with
  erasures). A quick reading gives up a block where none of the eight corrects by itself; the careful reading
  does not, because on a damaged scan that rule loses a few blocks in a hundred.
- The two brightness levels used to find the perforations are computed in one pass.
Tried and not kept: giving a full correction effort to the best joins only (loses blocks on a damaged scan), and
four ways of concealing a missing block from the phase of its neighbours (none better than repeating the
previous block, which stays).

**The block reader is about twice as fast**, for the player and the decoder alike (measured on a test trailer:
214 s to 116 s for an export, 171 s to 101 s for a first careful pass while playing).
- The Reed-Solomon correction is written for the two codes of a block, with tables (`srd/rsfast.py`). It gives
  the same answer as the general library on 30,000 random damaged words and on 3,200 recorded blocks.
- While the corners of a block are fitted, only its 514 fixed dots are sampled, against thresholds taken from one
  full reading, instead of all 5,776 dots at every trial. The readings that are kept are full ones, as before.
- Dot positions are computed from 76 + 76 products instead of 5,776 x 3; a block wholly inside the image needs
  one local mean instead of two; one reading serves the eight orientations when the orientation is not known;
  a frame is no longer decoded twice (once to validate it, once for its sound).
The blocks read are the same to within a few in a thousand (the fit of the corners can end a fraction of a dot
elsewhere), and every block read by both versions is identical bit for bit. Checking the fixed dots before
attempting a correction was tried and dropped: it does not tell the blocks that will decode from the others.

**More blocks read from video scans.** A film frame holds four blocks; a video shows three of them whole and the
fourth cut between the bottom of one image and the top of the next. The two pieces are now joined much more
often: the cut block is placed by extending the row of whole blocks, each piece is read at three places instead
of one, and the careful and the quick reader are both run on the parts where blocks are missing. On a test
trailer of 3,041 blocks the player's export goes from 2,732 to 3,026 blocks, in less time than the two readings
of the decoder took before (2,913). On a 69 second advertisement: 5,959 of 5,960 blocks of the main element.

**The player reads twice.** Playing reads each block once, for speed. Once the whole video is read, the parts
with missing blocks are read again with the careful reader: what it recovers is there when those seconds are
played again and in the exported files (2,508 then 3,021 blocks on the test trailer).

**Far fewer concealed blocks while playing.** Playing a video used the quick reader, which missed most of the
blocks cut between two images: about one block in six was concealed on the first pass, against one in three
hundred in an export. Playing now starts with the careful reader and keeps it as long as the computer reads
the film at least one and a half times faster than it plays; otherwise the quick reader takes over, and it now
places the cut blocks the new way too, at no cost in time (458 to 513 blocks on a sample of 564). On a two-core
machine, too slow to stay careful, the first pass of the test trailer gives 2,775 blocks instead of 2,508.
`--quality fast` or `--quality best` still force one or the other.
While the careful reader is in use, a chunk where block numbers are missing is gone over at once by the quick
reader too (each recovers blocks the other misses), so the blocks are there the first time those seconds are
played: 3,032 of the 3,041 blocks of the test trailer on the first pass, the same as the decoder. The page shows
how many blocks are missing and which reader is in use.

**No more stutter while the careful reader works.** The reading processes take every core, and the browser
that plays the sound was left waiting. They now run below normal priority; the page keeps three seconds of
sound scheduled ahead instead of one and a half; and if the sound still runs out three times, the player
switches to the quick reader by itself.

**The decoder decodes every film element of a scan**, each to its own files (`<name>_reel<N>_block<first>`),
instead of only the main one.

**A video that cannot be read is given up quickly, and says why**: perforations in view but no readable block
(about three times faster than before on a test video), or a framing that does not show the whole height of the
film frame, in which case about one block in four is lost (the message gives how much of the cut block is in
view).

**`--fast` for videos in the decoder** (the "Fast" box of the window): one reading instead of two. On the test
trailer: 3,030 blocks instead of 3,032, in 40 % of the time.

**Film spliced in head to tail or turned over** (leaders often are) is read too: when a part of the video shows
perforations but less than one block per frame, the two other possible orientations are tried.

**Learned codebooks: books shared between band groups** (see `docs/CODEBOOKS_FROM_FILM.md`): 29 books instead
of 27, 26 of them entirely right (22 before), 621 of 649 code values right.

Concealment was measured again on blocks removed on purpose, with four other ways of filling a missing block
(the next block, the mean of both neighbours, band levels in between, mean amplitudes): none is better than
repeating the previous block by more than 0.2 dB of spectral distance. Nothing changed there.

**Fixed: the player read only the first film element of a video.** A scan that holds several elements one
after the other (a leader, an advertisement, a trailer) carries several reel numbers, and the player kept
only the blocks of the first one it met: on a test advertisement, 376 blocks out of about 6,400. It now follows
every element and plays them in the order of the picture (6,159 blocks on the same video). The `.srd` file
then holds one reel number per frame.

**Frames of another film element are kept.** A scan can hold blocks that carry another reel number than the
main one (a second advertisement or a trailer on the same strip). The decoder decodes the main one as before
and now writes the others to `<name>_reel<N>.srd` instead of dropping them.

**Fixed: the decoder was very slow on videos whose SR-D track is not where it is expected**, and its full
search then found nothing. The player's reader now runs first and tells the full search where the track is;
the full search also runs as several processes side by side. A scan that does not show the whole height of
the film frame lacks the blocks that fall outside the picture: no reading can bring those back.

**A video given to the decoder is read by both readers.** `srd_decode.py scan.mp4` (or a folder of videos in
the decoder window) runs the player's reader, then the full search of `srd_extract_video.py`, and unites their
blocks. On a test trailer of 3,041 blocks: 2,910 decoded and 131 concealed, against 2,768 and 2,732 for each
reading alone. `srd_player.py --export --frames-only FILE` writes the frames file without the sound. The decoder window has a
second button, **Choose video files...**, to pick one or several videos directly.

**Images cropped on one block are read.** A folder of block crops (the `blocs` folder an earlier
`srd_prepare.py` run can leave, one small square image per block) gave less than half of its blocks, because
the reader looks for the perforations first. A block is now searched for directly in such images: on a test of
48 consecutive crops, 40 decode instead of 14 and no block of the passage is missing.

**Fixed: the player stopped on videos** with "too many values to unpack" (an error introduced with the
count of corrected bytes).

**The frames file is now called `.srd`** (it was `_trames.npz`; the content is the same and the old files are
still read). `srd_decode.py` and the window read it back, to decode the sound again without the images.
The README compares the decoder and the player, with a picture of each, and gives an address for sending
frames files.

**The corrected frames are written by every tool**, the player's export included, and also
when the sound cannot be decoded: a revision 11 print read without `codebooks.npz` still gives its frames,
with a message saying so. Reading and correcting the blocks no longer needs the codebooks. The README asks
for these files: they are what the format work needs.

**Frames recovered with erasures on prints that fill the end of the frame** (mode word 0x4000) are no longer
rejected: the check of where a frame ends now removes the filler words first.

**Learning the EC11 codebooks from film: 27 of 36 structures, 485 of 523 code values**, from 43 seconds of
one reel and its DTS disc, with no dump read at any point (`docs/CODEBOOKS_FROM_FILM.md`). Up from 13.
New in the method: alignment of the reference without any codebook, the end of the frame as a test of a
code tree, a local search scored by how much a code tells about the reference, and a per-channel
re-alignment of the reference.

**A second film for the codebooks** (a trailer, with a stereo MP3 as reference): the 27 structures are
confirmed on it, one more book gets its values (22 books, 487 of 523 codes), and a test on random halves of
the data tells which books can be trusted without any dump. `docs/FORMAT.md` documents the filler words this
print puts at the end of its frames.

**The decoder accepts an incomplete `codebooks.npz`.** A frame that needs a code the file does not hold is
treated as unreadable and concealed, in `srd_decode.py`, `srd_photos.py` and the player.

## November 2026

**WAV files in 24 bits** by default (`--bits 16` for the previous size), in all tools.

**Player: bytes corrected** in the block being played, next to "decoded".

**Player: sources are opened from the page.** Two buttons, *Open video...* and *Open image folder...*, and a
path field. Opening another source stops the decoding of the previous one; the tool no longer has to be
restarted. Starting the tool a second time (or dropping a file on the launcher while it runs) opens the
source in the player already running.

**Player: RAW photographs read from the picture the camera stored in them** when it is large enough and
loses no block (`srd/images.py: read_raw_preview`), about five times faster than the sensor data. `--raw`
turns it off.

**Revision 9 (EC9) is decoded**, with no data from any hardware dump (`srd/ec9.py`).

**Less dependence on a dump for revision 11.**
- The positions of the Reed-Solomon symbols are generated from rules (`srd/layout.py`) instead of
  being read from a table.
- Quantizer selection and step sizes are rules.
- The only local data left is the mantissa codebooks, in a plain format: `codebooks.npz`
  (`srd/codebooks.py`). `tools/extract_tables.py` writes it from a dump, or converts a `tables.npz`
  made by an earlier version. **`tables.npz` is no longer read: run the tool once.**

**Coupling.** The measured per-band gains are gone. Each channel has an absolute level per coupled
band, applied to the unit-RMS composite; in revision 11 its exponent is raised by three times the
channel's 2-bit field, which the decoder used to ignore. Against a DTS soundtrack: 1.3 dB rms per
block, where the former rule gave 8 to 9 dB.

**Error correction.**
- A corrected codeword is accepted only with a safety margin. Before, a 20-check codeword could be
  "corrected" with 20 erasures, which accepts anything.
- A block is kept only if all 11 codewords are consistent on the final grid.
- Confidence maps from the readers are used for erasures.

**Photographs.** `srd_photos.py` works from the output of `srd_prepare.py`: several reads of each
block, block numbers predicted from decoded neighbours, and blocks that fail everywhere retried by
adding their reads together. On one reel: from 1,033 to 3,966 frames out of 4,014.

**Video scans.** `srd_extract_video.py` reads blocks from film scans delivered as video, stitching
blocks cut between two frames.

**Output.** Average level set to -20 dBFS by default (`--level peak` for the former behaviour).
Missing blocks are concealed by repeating the previous one.

**Mode word 0x0000** (seen on a 1999 trailer) is accepted alongside 0x4000 and 0x8000.

**Player.** `srd_player.py` plays a film scan with the sound decoded from its blocks, in the browser, decoding
ahead of the playhead in parallel, and exports WAV files.

**Window.** `srd_gui.py` picks the right tools for the folder's contents and shows progress and an
estimate of the time left.
