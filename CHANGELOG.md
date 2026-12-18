# Changes

## December 2026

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
