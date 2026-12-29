# counterface

Reads both faces of a traced papyrus sheet in a scroll CT with the same ink reader, and uses the back face as the control for the front.

## Result: PHerc0257

PHerc0257 is an unread scroll (no published letters that we know of). Run over 307 traced sheets in its top third, counterface turned up seven sheets with marks on the front face and next to nothing on the back. Six of them were read on both the 2025 and the December 2026 reconstruction of the scan and hold on both; sheet B has only been read on the new one.

![PHerc0257, sheet C, two rows](results/PHerc0257/pictures/sheet_C_two_rows_all_readers_agree.jpg)

*Sheet C, two neighbouring rows, 1 cm bar. Top: what Readers V3, V4 and V5 all mark on the front face. Bottom: the same for the back face of the same sheet. Nothing is drawn in.*

![PHerc0257, sheet D, one line](results/PHerc0257/pictures/sheet_D_two_forms_all_readers_agree.jpg)

*Sheet D, one line, same layout.*

| sheet | area | front over back (95% interval) | Reader V3 marks, front / back |
|---|---:|---:|---:|
| A (upper part) | 7.3 cm² | +9.6% (7.9 to 11.2) | 11.6 / 1.8% |
| B | 5.9 cm² | +30.3% (27.5 to 33.4) | 12.4 / 0.8% |
| C | 8.4 cm² | +8.8% (7.1 to 10.5) | 15.3 / 2.9% |
| D | 1.5 cm² | +14.8% (10.2 to 20.9) | 14.3 / 1.9% |
| E | 2.1 cm² | +18.1% (14.1 to 22.7) | 11.9 / 0.7% |
| F | 5.1 cm² | +9.3% (7.2 to 11.4) | 8.7 / 1.3% |
| G | 2.6 cm² | +36.6% (31.4 to 41.1) | 12.8 / 0.8% |

Numbers are for the December 2026 reconstruction. Sheet G shows rows of dots, the others stroke-like marks.

This is not a reading. A few shapes can be named tentatively: an omega and a nu on sheet C, and on sheet D two round forms side by side (an oval, and a ring with a bar in it). There is no word and no run of ten letters.

The surfaces, reports, reader maps and more pictures are in [results/PHerc0257](results/PHerc0257/README.md), with what was checked and what is still open. Anybody with a better reader or real papyrology training can start from those places instead of tracing the scroll again.

## Why the back face

Ink readers also fire on bare fibres, and on an unread scroll there is no way to tell which marks to believe. But ink sits on one face of a sheet. So counterface reads the front and the back of the same sheet with the same frozen reader (Reader V3, unchanged, nothing is trained) and counts how much shows up on one face that the other face doesn't have. The back face tells you, for this scroll and this scan, how many marks you would get without any ink.

What it can't tell you is whether the one-sided marks are writing. Soft blobs a few millimetres across also turn up on one face of some sheets and get the same grade. You still have to look at the picture.

## Checks on known text

Against human ink labels on PHerc0841 the label-free direction scores the same as the reader's own trained output:

| region (PHerc0841) | reader, AUC | counterface, AUC |
|---|---:|---:|
| text line | 0.860 | 0.863 |
| sheet area | 0.886 | 0.891 |
| upper area | 0.923 | 0.929 |
| lower area | 0.934 | 0.940 |

So it reads about as well as the reader does on its own, and the useful part is the control. Of seven regions with known text, six are graded clear. The seventh (PHerc0211, a crushed part where written faces press against each other) comes out weak, and that is a real failure of the method. On labelled bare papyrus the excess is -0.6%.

Ten whole strips of PHerc0826 gave no clear grade and no new letter shapes. Everything it flagged there was soft blobs. Full tables are in [docs/details.md](docs/details.md#results).

## Install and run

Python 3.10+, CPU only.

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests     # 15 tests, a few seconds, no data needed
python -m counterface selftest
```

You also need the public [Reader V3 checkpoint](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) (its SHA-256 is checked on load). OpenVINO is optional and about twice as fast. The December 2026 volumes need the organisers' `vc-delta3d` codec.

```
python -m counterface sheet --volume URL_OR_FOLDER --surface SURFACE --centre CENTRE.json \
       --weights reader-v3.pth --out RUN --um 9.362 --cache CACHE
```

- `--volume`: level 0 of a uint8 OME-Zarr, local or a public URL. Both the older Zarr v2 volumes and the new `.vcd3d.zarr` stores work. Only the chunks around the sheet are fetched.
- `--surface`: a tifxyz folder (`x.tif`, `y.tif`, `z.tif`, `meta.json`) or an `.npz`.
- `--centre`: the scroll's centre line, used to point the normals inward.
- `--move`: a 3 x 4 matrix, for when the surface was traced on one reconstruction and is read on another.
- `--quick`: half the reading time, good enough for screening lots of sheets.

A run folder gets `sheet.jpg` (the picture to look at), `report.json` (the numbers) and the maps as `.npz`. A 400 x 1,664 voxel strip takes about 50 seconds on 12 threads; a whole sheet of PHerc0257 took 25 to 35 minutes, mostly download. All options and the meaning of every report field are in [docs/details.md](docs/details.md).

## How it works

1. Sample the CT along the surface normals, 24 voxels either side.
2. Find the two faces: the papyrus-to-gap step nearest the surface, and the next one behind it. Both are smoothed heavily, because a frozen reader given a face that follows every bump marks more than half of bare papyrus.
3. Read each face the way the reader expects a written face (the back is read from the other side and turned a quarter turn so the fibres run the same way).
4. Take the reader's 32 features per point from its last decoder stage. In that feature space, find the direction that varies on one face and not on the other. No ink labels are used for this.
5. Score both faces of every spot on that direction and take the difference. Without ink it is symmetric around zero, so the negative side says how many marks to expect by chance on the positive side.
6. Report the excess at the level where at most 5% of the marks would be expected without ink, with a bootstrap interval, and grade it clear, weak or none.

Each face is tried as the candidate with the other as control, so nothing assumes which side was written on. Large soft areas are set aside before the count. The longer story, including what didn't work, is in [docs/method.md](docs/method.md).

## Limits

- The features come from a reader that was trained with ink labels. "Label-free" is about the fit, not the backbone.
- The back face is only a good control if it is blank. In tight windings the view of the back reaches the neighbouring sheet, which makes the estimate more cautious but doesn't create marks.
- It can't tell writing from anything else that only one face has.
- One direction is fitted per region. A few cm² with one kind of content works. A big strip with blobs in one part and strokes in another doesn't, and the strokes get lost.
- It needs a traced surface, and both faces have to be found, which needs a gap on either side of the sheet.
- CPU only so far.

## Tools

Small scripts that work on stored runs (they look in `$COUNTERFACE_RUNS`, default `runs`):

- `tools/census.py`: ranks runs by the longest row of separate stroke-like marks on one face. This is what found five of the seven sheets above.
- `tools/inkview.py`: the reader's output as dark ink on the papyrus, with a scale bar.
- `tools/compare_runs.py`: the same surface on two reconstructions.
- `tools/row_phase.py`: do rows on two pieces sit at the same heights along the roll's axis?
- `tools/side_by_side.py`: two pieces of one trace next to each other.

They were written for PHerc0257, whose charts are upside down, so they turn pictures by half a turn unless the run folder has a file called `UPRIGHT`.

## Credits and licence

- Reader V3: [domenicor046/reader-v3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46), MIT, used unchanged. `reader_v3.py` follows the Vesuvius Challenge implementation (villa, MIT).
- vc-delta3d: [ScrollPrize/vc-delta3d](https://github.com/ScrollPrize/vc-delta3d), MIT.
- CT scans, surface predictions, centre lines and labels: Vesuvius Challenge open data, CC BY-NC 4.0.

Code is MIT ([LICENSE](LICENSE)). Everything under `results/` is derived from the open data and is CC BY-NC 4.0. Details in [NOTICE.md](NOTICE.md).
