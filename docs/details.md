# Counterface: usage details and results

The short version is in the [README](../README.md). This page has every option, what is in the picture and the report, and the full result tables.

## Command line

```
python -m counterface sheet --volume URL_OR_FOLDER --surface SURFACE --centre CENTRE.json \
       --rows 70:140 --cols 150:195 --weights reader-v3.pth --out RUN --um 9.366 --cache CACHE
python -m counterface sheet --slab SLAB.npy --weights reader-v3.pth --out RUN      # a slab already cut
python -m counterface analyse --run RUN          # redo the contrast and the picture from stored features
python -m counterface score --run RUN --labels LABELS.npz      # development, where the text is known
python -m counterface selftest
```

- `--volume`: level 0 of a uint8 OME-Zarr array, a local folder or a public URL: Zarr v2, or the organisers' newer
  Zarr v3 stores whose shards hold `vc-delta3d` chunks (names ending in `.vcd3d.zarr`). Bricks are cached in
  `--cache`. For the newer stores only the shard index and the chunks a cutout touches are fetched, by byte range.
- `--move`: a JSON file with a 3 x 4 matrix (z, y, x order; a bare matrix or under the key `matrix`) that carries
  the surface into the frame of `--volume`. Needed when the surface was traced on one reconstruction of a scan and
  is read on another: the December 2026 reconstructions are stretched by about 0.3 % along the scroll and shifted
  by tens of voxels against those of 2025.
- `--surface`: a folder with `x.tif`, `y.tif`, `z.tif`, `meta.json` (the layout of published segments), or an
  `.npz` with `x`, `y`, `z`, or an `.npz` with points `p` and normals `n` in (z, y, x).
- `--centre`: the scroll's centre line (JSON rows of z, x, y). Normals are turned toward it. Without it the grid's
  own normals are used; `--flip` reverses them.
- `--weights`: the public Reader V3 checkpoint. Its SHA-256 is checked
  (`ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`).
- `--quick`: read each face at one turn instead of two (half the reading time; for screening many sheets).
- `--no-slab`: do not keep `slab.npy` (the sampled CT) in the run folder. `--threads N`: CPU threads (default 8).
- `--broad`: the window of the broad-area rule in voxels. The default is 4.6 mm at `--um`, or 496 voxels when no
  voxel size is given. `--broad 0` switches the rule off.

A run folder holds `sheet.jpg` (the picture), `report.json` (all numbers), `maps.npz` (the maps), `features.npz`,
`faces.npz`, `axis_a.npz`, `axis_b.npz` and, when the CT was read, `slab.npy`.

OpenVINO is used when present and checked against PyTorch on a random tile before use. `numcodecs` is needed for compressed
volumes. The newer stores need the organisers' codec package `vc-delta3d` (MIT; or the environment variable
`VC_DELTA3D_PATH` pointing at an unpacked wheel of it). A strip of 400 x 1,664 voxels takes about 50 seconds on
12 CPU threads.

## The picture

Rows from the top: the CT at the candidate face; the frozen reader's own trained answer on that face; the same
reader on the other face, shown to it the same way; the contrast on the candidate face; the same axis on the other
face; the paired difference (white: only this face, black: only the other face, flat grey: one face not found or
the point was set aside); the broad areas, when any were set aside; the marks above the level at which at most 5 %
of them are expected without ink.

## The report

- `level_5pct`: the lowest level t at which (points below -t, plus one) is at most 5 % of the points above +t.
- `at_level`: share of paired points with d above that level, share below its negative, their difference (the
  excess), and a 95 % interval from a bootstrap over blocks of 32 x 32 feature points. Absent when there is no
  such level.
- `asymmetry`: the same at the fixed level of 5 spreads. Kept for comparison; the grade no longer uses it (see
  "The December 2026 reconstructions" below).
- `tails`: the shares at eight fixed levels.
- `evidence`: clear when the interval of the excess at the own level lies above 5 %; weak when it lies
  above 0.5 %; otherwise none. Weak means an excess of the size that two faces can also show for reasons other
  than ink (the reverse direction reaches +0.3 to +2.1 % on the known-text regions). It needs other support. Every
  grade says that one face carries something the other lacks. None of them says that the something is writing.
- `broad`: the share of paired points in broad areas on each face, and the share set aside with their margin.
- `first_pass`: the favoured face and the grade before broad areas were set aside (present only when some were).
- `places`: up to six windows of 1,024 voxels, half overlapping, with the largest excess of the favoured face, as
  rows and columns of the slab. For finding the spot in a large strip.

## Results

All regions are development data. Nothing below was tuned on the labels; they are used for scoring only. The four
lines are the open test lines of earlier work (400 x 1,664 voxels each, one text line). Labels are the team's
published human labels on PHerc0841 and Reader V3's own reading on the other three, so on those three the score
only says how closely the contrast follows the reader. AUC: 0.5 is chance, 1.0 is perfect.

| region | labels | scored points | reader's trained answer, AUC / AP | contrast without any ink label, AUC / AP |
|---|---|---|---|---|
| PHerc0841 line | human | 16,072 | 0.860 / 0.809 | 0.863 / 0.812 |
| PHerc0841 sheet area, published surface (holds 56 % of the line) | human | 56,227 | 0.886 / 0.721 | 0.891 / 0.725 |
| PHerc0841 upper area, published surface (no overlap with the line) | human | 11,444 | 0.923 / 0.871 | 0.929 / 0.879 |
| PHerc0841 lower area, published surface (no overlap with the line) | human | 16,768 | 0.934 / 0.920 | 0.940 / 0.925 |
| PHerc0306B line | reader | 30,116 | 0.997 / 0.998 | 0.996 / 0.997 |
| PHerc0343 line | reader | 29,513 | 0.997 / 0.996 | 0.996 / 0.996 |
| PHerc0211 line | reader | 29,550 | 0.993 / 0.981 | 0.991 / 0.978 |

The contrast is 0.003 to 0.006 above the reader on the four human-labelled regions. Part of that comes from the
6 voxel averaging (without it: 0.860 and 0.888 on the first two). Read it as equal.

| region | paired points | own 5 % level | excess of face A at that level (95 % interval) | face B the same way | at the fixed level 5: face A (95 % interval) | evidence |
|---|---|---|---|---|---|---|
| PHerc0841 line | 35,987 | 2.0 | +41.0 (+32.3 to +49.1) | no level | +20.5 (+13.2 to +27.5) | clear |
| PHerc0841 sheet area | 72,069 | 5.25 | +8.9 (+5.1 to +12.2) | no level | +9.6 (+5.6 to +12.9) | clear |
| PHerc0841 upper area | 48,415 | 3.25 | +25.1 (+17.2 to +33.1) | no level | +15.5 (+9.8 to +21.9) | clear |
| PHerc0841 lower area | 24,809 | 3.75 | +26.8 (+15.1 to +39.3) | no level | +25.9 (+14.6 to +37.5) | clear |
| PHerc0306B line | 37,473 | 2.25 | +65.0 (+55.7 to +73.5) | +1.6 (+1.3 to +2.0) | +56.5 (+48.0 to +64.5) | clear |
| PHerc0343 line | 35,191 | 3.75 | +30.9 (+21.5 to +41.2) | +1.6 (+1.1 to +2.2) | +20.7 (+13.2 to +29.2) | clear |
| PHerc0211 line | 37,366 | 7.75 | +3.2 (+1.5 to +5.0) | +0.3 (+0.2 to +0.5) | +7.7 (+0.6 to +13.5) | weak |
| PHerc0826 strip 7296/0023, no established text | 211,835 | 5.25 | +1.2 (+0.7 to +1.8) | no level | +1.5 (+0.9 to +2.3) | weak |

On papyrus that the human labels mark as bare (PHerc0841 sheet area, 29,348 paired points at least 48 voxels from
any labelled ink), d is above +5 at 0.20 % of the points and below -5 at 0.76 %. The difference is -0.6 % (-1.6 to
+0.2). On labelled ink in the same area it is above +5 at 43.4 % and below -5 at 0.36 %.

PHerc0211 is the known failure of the control. The line lies in a crushed part of the scroll where written faces
press against each other, and the reader answers on 9.2 % of the back face there. The text is real (the reader
reads it at 0.993), but the tool cannot certify it.

With the count at the fixed level 5 (versions 0.1 and 0.2) the grades did not depend on the three free choices
(bands, averaging, level) on the known-text regions; the grade of the PHerc0826 strip does depend on the averaging
([method.md](method.md), `results/known-text/robustness.txt`; not repeated for the own-level count). The broad-area rule sets
nothing aside on any of the seven known-text regions, so every number above is the same with and without it.

### The December 2026 reconstructions

On 23 December 2026 the organisers published sharper reconstructions of about twenty scrolls, in a new store
format. The PHerc0343 line was read on both, with its surface carried over by a fitted transform (the fitting script is not part
of this repository; the matrix for PHerc0257 is in `results/PHerc0257/`; residual 0.75 voxel median; the same method reproduces the organisers' published transform for PHerc0306B to
0.6 / 0.2 / 0.3 voxel rms in z / y / x).

| PHerc0343 line | reader >= .5 on A / B | own level | excess of face A at that level | at the fixed level 5 |
|---|---|---|---|---|
| 2025 reconstruction | 38.2 / 11.8 % | 3.75 | +30.9 (+21.4 to +41.2) | +20.7 (+13.2 to +29.2) |
| December 2026 reconstruction | 39.5 / 15.5 % | 3.0 | +23.1 (+14.5 to +31.7) | +0.2 (+0.0 to +0.4) |

- The reader reads the same letters on both. Its answers correlate at 0.97 on face A. The CT is sharper (mean
  gradient up about 40 %), the letters are not: the blur of the reader's strokes is the reader's own.
- The fixed level failed. The unit of d is the control face's spread. On the new reconstruction that spread is
  37 % wider, the known letters fell just under 5 spreads, and versions up to 0.2 graded this line "face B, weak".
  Counting at the region's own 5 % level removes the dependence on the unit. All earlier grades are unchanged by it.

### Whole strips of PHerc0826

Ten traced strips of PHerc0826 were run whole: 91.4 cm2 with both faces found, 1,760 to 3,232 voxels high and
5,120 to 18,752 long. No text is established on any of them. The full table is `results/PHerc0826/survey.md`.

| strip | reader >= .5 on A / B | version 0.1, fixed level 5 | set aside as broad | version 0.2, fixed level 5 (95 % interval) | version 0.3, own level (95 % interval) | what the picture shows |
|---|---|---|---|---|---|---|
| 7296/0023 | 5.9 / 17.4 % | B, clear | 16.7 % | B, +3.1 (+0.8 to +5.9), no level: none | A, level 8.5, +0.0: none | A: two lines of stroke forms, known before. B: soft clouds |
| 7296/0016 | 5.3 / 11.5 % | B, none | 0 | B, +10.5 (+7.8 to +13.2), no level: none | no level on either face: none | A: thin stroke forms in lines, known before. B: soft patches |
| 7296/0021 | 0.8 / 11.3 % | B, clear | 15.5 % | B, +6.0 (+3.8 to +8.2): weak | B, level 15.5, +0.0: none | B: one soft cloud. A: nearly empty |
| 7296/0029 | 10.6 / 1.5 % | A, clear | 0 | A, +13.6 (+10.7 to +16.5): clear | A, level 12, +4.0 (+3.0 to +5.3): weak | A: a soft cloud, blobs, one ring |
| 8448/0020 | 3.2 / 9.8 % | B, clear | 9.5 % | neither: none | no level: none | B: one soft cloud |
| 8448/0012 | 3.5 / 1.0 % | A, weak | 0 | A, +5.7 (+4.5 to +7.2): weak | A, level 15.5, +0.7 (+0.47 to +1.0): none (lower bound under 0.5 %) | A: blobs |
| 8448/0033 | 4.9 / 1.0 % | A, weak | 0 | A, +6.3 (+4.0 to +8.6): weak | A, level 13, +1.7 (+0.9 to +2.6): weak | A: blobs |
| 7296/0011 | 3.6 / 3.2 % | none | 0 | none | A, level 12, +0.1: none | A: a row of ovals, known before |
| 7296/0012 | 5.5 / 4.2 % | none | 0 | none | no level: none | blobs on both faces, one ring on A, known before |
| 8448/0006 | 3.6 / 4.2 % | none | 0 | none | A, level 11, +0.0: none | blobs on both faces |

- Every grade on these strips comes from soft areas or blobs on one face, not from strokes. The soft areas are
  several millimetres across. The reader answers on them with about 0.7, and they have no letter shape. On four
  strips they are on face B, on three on face A.
- The broad-area rule removes the plainest of them (three strips). It was added after this survey showed the
  failure. The four "clear" grades of the first pass become one.
- Counting at the own level leaves no "clear" grade (two weak, eight none). The clouds are matched by decoys
  on the other face up to high levels, so their 5 % level lies at 11 to 15 spreads and little remains above it. This was not designed for
  these strips: the own-level count was adopted because of the PHerc0343 result above.
- The stroke forms seen in earlier readings are on face A only, to the eye. `results/PHerc0826/stroke_forms_two_strips.jpg`
  shows them in the reader and in the contrast on face A of 7296/0023 and 7296/0016, and soft clouds without
  strokes on face B of the same places.
- The count does not carry them on whole strips. Face A against B: +0.6 % (-0.1 to +1.2) on 7296/0023 and
  +0.0 % (-0.4 to +0.4) on 7296/0016. On the two-line region of 7296/0023 alone it is +1.5 % (+0.9 to +2.3), weak.
  On the region of 7296/0016 that holds the forms (1,760 x 2,320 voxels) face A is not above zero (+0.5 %, -0.2 to
  +1.2), and face B with its soft patches shows +11.3 % (+7.2 to +15.7).
- No new letter forms were found on either face of any strip.

Pictures: `results/PHerc0826/ten_strips_reader_both_faces.jpg`, `results/PHerc0826/strip_7296_0023_whole.jpg`.

## Limits

- The features come from a reader that was trained with ink labels. "No ink label" describes the contrast
  fit, not the backbone. The same contrast on a public self-supervised backbone (DINOVOL, patch 8, trained on
  2.4 um scans) found nothing on these 9.4 um scans: 0.34 to 0.60 against the labels on two lines, and a
  supervised linear probe on the same tokens gave 0.35 to 0.54.
- The contrast does not read more than the reader. Against human labels it equals the reader's own trained
  answer. What it adds is the control.
- The control is only as blank as the back face. A reader stack is 17 voxels deep and a sheet about 8 voxels
  thick, so the view of the back face reaches the sheet's own written face, and in tight windings the neighbouring
  sheet. Both fatten the negative tail and make the estimate cautious. They do not create marks.
- The tool cannot tell writing from anything else that one face has and the other lacks. On whole strips of
  PHerc0826 the grades follow soft areas and blobs, not strokes. Rules based on the width of the marks do not
  separate the two, because known ink at this resolution also reads as broad marks (see [method.md](method.md)).
- Large, mixed strips are a poor fit for one axis. The axis and the calibration are fitted once per region. A
  region of a few square centimetres with one kind of content works; a strip of ten to twenty with clouds in one
  part and strokes in another does not, and the strokes are lost in it.
- A surface is needed. The tool does not find sheets by itself.
- Both faces must be found. That needs a gap on either side of the sheet. On the regions above face A was
  found at 51 to 76 % of the points and face B at 39 to 57 %; after smoothing, the pair is available at 86 to 92 %
  of the feature points of the labelled regions and at 63 % on the PHerc0826 strip.
- Never run on a graphics card. CPU only so far.
- The weak grade is not a claim of writing.

## Tests

```
python -m unittest discover -s tests -v      # 15 tests, a few seconds, no weights, no scroll data
python -m counterface selftest
```

The tests cover the surface forms, slab sampling, face finding, the two views, the mode rule when ink is the
majority, a control that carries as much ink as the candidate (nothing may pass), the broad-area rule (a cloud is
found, bold strokes with ground between them are not, a cloud on one face does not decide the face), and the whole
command on a synthetic sheet with and without ink, through a stand-in for the trunk (`--weights standin`), the
CRC-32C of shard indexes, a surface carried into another frame with its normals, and a sharded `vc-delta3d` store
written and read back exactly (skipped where the codec is not installed), and a surface stored at one voxel per
node with missing nodes or a tear (nothing far from the sheet may be fetched).
