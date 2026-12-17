# Learning the EC11 codebooks from film

Revision 11 codes most mantissas with prefix codes (36 codebooks: 30 Huffman books of 5, 7, 15, 31 or 63
levels, and 6 books of three-level pairs). They follow no rule, so `codebooks.npz` has to come from
somewhere. `tools/extract_tables.py` reads it from a dump of hardware you own. This page describes the other
way: **recovering the codebooks from the film itself**, with a second soundtrack of the same reel as a guide.
No dump is read at any point.

Status: research. It works on the one reel we had with a matching reference (43 seconds of *Star Wars:
Episode III*, reel 7, with its DTS disc). The scripts are not packaged as a tool yet.

## What is needed

- The corrected frames of a reel (the `_trames.npz` written by `srd_photos.py` or `srd_decode.py`).
- Another soundtrack of the same reel, channel by channel: here the DTS disc of the print, decoded to five
  channels. It only has to be the same mix; it is a different lossy encoding, so it never matches bit for bit.

## Method

Everything a frame holds before its mantissas (exponents, allocation, coupling levels) is read without any
codebook. It tells, for every band of every channel, which quantizer is used, hence which codebook and how many
codes. What is unknown is, for each codebook, the **length** of each code and the **value** it stands for.

**1. Aligning the reference, without codebooks.**
The exponents give the energy of each block; correlating it with the energy of the reference gives the lag to
within about a hundred samples. Then, for the codebook that comes first in the frames, the position of its first
code is known in every frame. The lag kept is the one for which the first bits read there tell the most about
the value the reference predicts at that place (mutual information between the 6 leading bits and the predicted
value, by rank). No code value is assumed. On our reel this lands within one sample of the true lag.

**2. The structure of each codebook (the length of every code).**
Three tools, all independent of the code values:

- *Peeling.* A frame is read as far as known books allow. At the first unknown book the bit position is exact,
  and the reference predicts the value. A prefix is a complete code when the bits after it no longer change the
  predicted value. Each book learned lets every frame be read further.
- *The end of the frame.* A frame ends just after its last non-zero bit. With a wrong code length the reading
  drifts and ends elsewhere. For small books (pairs, 5 and 7 levels) every possible prefix tree is tried and the
  one kept must be the only best.
- *Local search.* For larger books: merge two sibling codes and split another, keeping the move when the score
  rises. The score is either the number of frames that end in the right place, or, for books with many codes per
  band, how much the code read tells about the value the reference predicts (the end-of-frame test alone is too
  weak there: prefix codes resynchronise, and a wrong tree still ends most frames correctly).

A tree is accepted only if nearly all the frames in which it is the last unknown book end in the right place.

**3. The value of each code.**
All frames are read again. For each code, the values the reference predicts where that code occurs are turned
into quantizer levels, and each level is given to one code (an assignment problem). The reference is first
re-aligned channel by channel with the books already learned: on our reel the DTS surrounds were 4 samples
away from the fronts, enough to flip the sign of everything above 3 kHz.

## Result on the test reel

3,962 frames, 42 seconds.

| | |
|---|---|
| Codebooks met in the reel | 29 of 36 |
| Structure recovered | 27 (the two others appear in 45 frames only) |
| Frames readable to the end with the learned books | 3,931 of 3,962 |
| Codes whose value was recovered correctly | 485 of 523 |

Checked afterwards against a file made from a dump, which the learning never reads: the 27 structures are
identical, and so are the values of 21 books. Decoding the reel with the learned file instead of the dump
file gives the same sound to better than 58 dB below peak in the worst block, and about 85 to 105 dB below peak
on average. One second of another EC11 film decoded with the same learned file stays within 57 dB of the dump
file in the worst block.

### A second film, with a poorer reference

Twenty seconds of a 2003 trailer (1,954 frames, mode word 0x4000), with only a stereo MP3 of the same trailer as
reference. The MP3 runs 0.1 % slower (23.976 against 24 frames per second) and drifts by a few samples; it is
brought onto the film's time axis piece by piece. Each front channel is compared with the stereo mix only where
the exponents say that channel dominates the mix.

- The 27 structures learned from the first reel read 1,918 of the 1,924 frames that need no other book to the
  right place: an independent check on another film.
- The values of one more book (pairs, bands 5 to 8) come out right once the observations of both films are
  put together: 22 books and 487 of 523 codes are now right.
- A stereo mix is no use below 470 Hz or above 3 kHz: the mixes differ too much in the bass, and the timing is
  not fine enough in the treble.
- Decoding this trailer with the learned file stays within 65 dB of the dump-derived file in the worst block.

**Knowing which books to trust without a dump.** Redo the assignment on random halves of the observations: a
book whose values come out the same every time is right, a book whose values change is not. On our data this
separates the wrong books from the right ones (the one exception has two neighbouring extreme levels swapped).

What is still wrong or missing, and why:

- **Seven books never occur** in 42 seconds of a loud reel. Nothing can be learned about them here.
- **Two 63-level books** occur in too few frames to settle their structure.
- **Small books of the lowest bands** (bands 2 to 4, three to fifteen levels): in this reel the front channels
  only use them on digital silence, and otherwise they belong to the LFE channel, for which the DTS disc has no
  separate track. Their structure is right, their values mostly are not. This is what a quiet passage would fix.
- A few codes seen fewer than twenty times.

A learned file can therefore be incomplete. The decoder accepts that: a frame that needs a code the file does
not hold is treated as unreadable and concealed.

## What would complete it

More film with a matching reference, and above all **quiet passages** (dialogue, ambience), where the small
books carry real signal. A recording of a cinema processor decoding the same reel would be the best reference,
since it includes the LFE channel.
