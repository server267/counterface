# Method notes

How the method came about, what was tried first and what the checks showed. Everything here was measured on open development data.

## The question

Readers of carbon ink in CT are trained on ink labels from a few scrolls. On a scroll with no known text nobody can
say which of a reader's marks are ink and which are papyrus texture. Is there a way to read that does not rest on
ink labels, or at least a way to tell the two kinds of mark apart on the scroll itself?

## What was ruled out, and why

Reading the surface relief. A 2026 study measured ink on opened Herculaneum papyri by optical profilometry
(Angelotti, Nicolardi, Henderson, Seales, "Ink Detection from Surface Topography of the Herculaneum Papyri",
arXiv:2603.27698). Relief alone separates ink at 0.34 um sampling (Dice 0.89) and no longer at 2 um or coarser
(Dice 0.47 to 0.52, about what marking everything gives). The scans of the unread scrolls have 9.4 um voxels. A
"virtual profilometer" on them cannot work. Not built.

Looking at the fine scan for a physical trace. PHerc0841 has a second scan at 2.4 um and human labels on the
same sheet. Around the published surface the fine scan shows delaminated strata, mineral grains and gaps; the
surface wanders through them. A plain average of the CT at labelled ink against labelled bare papyrus differs by
0.19 pooled standard deviations at the surface, and the sign is not steady from block to block (22 blocks, +5.6 +- 5.0
grey levels, 64 % of blocks positive). No clean physical signature came out. Dropped.

A density signature on the 9.4 um scans. With both faces located and the profiles aligned to the written face,
ink minus bare is +0.25 to +0.36 pooled standard deviations just inside the face on PHerc0841 and PHerc0343,
+0.12 on PHerc0211 and about zero on PHerc0306B. Weak and not the same from scroll to scroll.

A small model trained from scratch. A network with a 25 voxel receptive field, trained on one half of a
labelled strip and tested on the other half, scores 0.47 to 0.59 against the labels (0.49 against the human labels
of PHerc0841). Trained on three lines and tested on the fourth: 0.58 and 0.52 on the two lines that were run. A few
square centimetres of labels
teach a small model nothing that carries over. A label-free method with a weaker training signal would need far
more.

Fitting the stack to the face pixel by pixel. The first face-following stacks used a lightly smoothed face map
(sigma 2 to 3 voxels). Reader V3 then marked 59 % of the labelled bare papyrus on PHerc0841 and 25 % on PHerc0211,
and as much or more of the back face. With the published surface it marks 7 % of the labelled bare papyrus on
PHerc0841, and 0 to 5 % of the back side when that surface is moved rigidly behind the sheet and the layers are
reversed. The warp was the cause. A frozen reader must be given smooth geometry. (With the tool's own back-face view,
smoothed at sigma 24, the reader is at or above 0.5 on 1.3 to 11.8 % of the back face of the four lines.)

Telling the faces apart with a classifier. A linear classifier on the reader's features separates written face
from back face almost perfectly on held-out halves (0.90 to 1.00) and its answer on the written face follows the
ink only partly (0.56 to 0.73 against human labels with all features or the last 32, where the reader's own answer
scores 0.86). It learns whatever is constant per face. First-order contrast does not isolate ink.

A backbone that never saw an ink label. The same contrast on DINOVOL tokens (patch 8, 216 M parameters, trained
by its authors on 2.4 um scans without labels) gives 0.34 to 0.60 against the labels on two lines at the native
9.4 um, and a supervised linear probe on the same tokens gives 0.35 to 0.54. These tokens do not hold ink at this
voxel size, so there is nothing for a contrast to find. Untested: the same backbone on a 2.4 um scan, which is what
it was trained on.

## What worked

Second-order contrast. Centre each face on its own mean, so that everything constant per face is gone. Then ask
for the direction along which the written face varies and the back face does not: the first axis of the difference
of the two covariance matrices. On the reader's last 32 features this axis is the ink axis on all four lines.

| line | labels | reader's trained answer | first contrast axis, two-fold |
|---|---|---|---|
| PHerc0841 | human | 0.856 | 0.812 to 0.852 |
| PHerc0306B | reader | 0.997 | 0.963 to 0.983 |
| PHerc0343 | reader | 0.997 | 0.979 to 0.996 |
| PHerc0211 | reader | 0.992 | 0.988 |

Three checks on this result:

- *Does the back face matter for finding the axis?* Only a little. Plain principal components of the written
  face alone give 0.816 on PHerc0841 where the contrast gives 0.852 (last 32 features). In a reader's last layer
  ink is already the largest source of variance.
- *Larger feature sets.* With 96 or 224 features (deeper decoder stages added) the first axis is not the ink axis on
  PHerc0306B (0.72). The tool uses the last 32.
- *Other rules for the axis.* A whitened "mean minus median" direction and a variance-ratio (generalised
  eigenvector) rule were worse on the last 32 features (0.61 to 0.92 and 0.58 to 0.93).

The axis must not be judged on the points it was fitted on. With 32 features and independent blank noise on
both faces, an axis fitted and judged on the same points puts 1.7 % of the "written" face above the control's 99 %
level; fitted on other bands of the region it puts 0.8 % there (eight draws). Real features are correlated from
point to point, which makes the effect larger. The tool cuts the region into four bands and applies to each band
the axis fitted on the other three.

The same rule for both faces. Measuring the written face from "the median of its lower half" made a blank face
exceed its control (4.8 % above the 99 % level with bands, 7.2 % without). Both faces are now measured from their
mode, the centre of the
shortest interval holding a fifth of the points. Bare papyrus scores are packed tightly and ink scores are spread
out, so the mode stays on the bare papyrus even on a strip where ink covers half of the points (PHerc0306B, where
the earlier rule picked the wrong face).

Paired evidence. The back face is not blank in the reader's features. A stack is 17 voxels deep and a sheet
about 8 voxels thick, so the view of the back reaches the sheet's own written face, and where the gap is narrow it
reaches the neighbouring sheet. On the four lines the share of back-face points above 5 control spreads was 2.6 to
8.6 %. Comparing the two faces at the same spot removes most of this: d = (written - back) / sqrt(2). When
neither face has ink, d is symmetric about zero, so the share of points below -t estimates the share of marks above
+t that arise without ink (the target-decoy estimate of proteomics, with the other face as the decoy).
Scores are averaged over 6 voxels before pairing: a pen stroke is several times wider, a reader's speckle on bare
fibres is not.

A check on real bare papyrus. On the PHerc0841 sheet area, at points the human labels mark as bare and at least
48 voxels from any labelled ink (29,348 paired points), d is above +5 at 0.20 % and below -5 at 0.76 %. On labelled
ink it is above +5 at 43.4 % and below -5 at 0.36 %.

## Validation

See the two tables in [details.md](details.md#results). In short:

- Against human labels on four regions of PHerc0841 the contrast, fitted without any ink label, scores 0.863,
  0.891, 0.929 and 0.940; the reader's own trained answer scores 0.860, 0.886, 0.923 and 0.934 on the same points.
  The first two regions overlap (56 % of the line lies inside the sheet area); the upper and lower areas overlap
  neither. Three of the four were read through the published surface, end to end from the bucket.
- The paired difference is clear on six of seven known-text regions (+9.6 to +56.5 % of paired points) and weak on
  the seventh, PHerc0211, a crushed line where written faces press against each other.
- The reverse direction (the back face as candidate) shows +0.9 to +4.0 % on the same regions. A difference of one
  to four per cent can therefore arise without ink on the candidate face. This is why a "weak" grade exists.
- The broad-area rule (added after the survey below) sets nothing aside on these seven regions. Their numbers are
  the same with and without it.

## How much the free choices matter

Three numbers in the paired evidence were chosen by hand: the number of bands (4), the averaging before pairing
(6 voxels) and the level of the headline difference (5). Stored features were re-analysed with 2 and 8 bands, with
no averaging and with 12 voxels, and at levels 3 and 8 (`results/known-text/robustness.txt`). On the five known-text regions
no grade changes: the difference at level 5 moves by at most 2 points (PHerc0841 line 19.4 to 20.6 %, sheet area
9.3 to 9.6 %, PHerc0306B 55.3 to 57.4 %, PHerc0343 19.1 to 20.7 %, PHerc0211 5.8 to 8.5 %, weak throughout), and
the contrast scores 0.860 to 0.868 and 0.888 to 0.896 against the human labels. The PHerc0826 region is weak in four
settings (+1.4 to +1.5 %) and "none" with no averaging, where the difference is the same (+1.4 %, +0.8 to +2.1) but
no 5 % level exists. Its grade therefore rests on the averaging.

## Use on a region with no established text

PHerc0826, traced strip 7296/0023, the region with two lines of stroke-built forms seen earlier with Reader V3 and
Reader V4 (1,600 x 3,360 voxels, 15 x 31 mm, 211,835 paired feature points).

- Reader V3's own answer is at or above 0.5 on 11.4 % of face A and on 11.8 % of face B. By that count the two
  faces are alike.
- On the contrast axis the forms stand out on face A as two lines of strokes on a dark ground. The same axis on
  face B shows blotches and no strokes.
- Paired: d above +5 at 1.6 % of the points, below -5 at 0.11 %; difference +1.5 % (+0.9 to +2.3). A 5 % level
  exists (5.25); 1.2 % of the paired points pass it, about 3.6 mm2.
- Grade: weak. The excess is on face A, it is statistically clear of zero, and it has the shape of strokes. It
  is also of the size that the reverse direction reaches on other regions. It supports the earlier reading that
  the forms are on one face of this sheet. It does not make them legible letters.

Pictures: `results/PHerc0826/strip_montage.jpg`, `results/known-text/line.jpg`, `results/known-text/sheet_area.jpg`.

The whole strip gives a different answer from this region; see the next section.

## Survey of ten whole strips, and what it changed

All ten traced strips of PHerc0826 were run whole (91.4 cm2 with both faces found; `results/PHerc0826/survey.md`,
`results/PHerc0826/ten_strips_reader_both_faces.jpg`). The first version of the tool graded four of them clear, two
weak and four none. Looking at the pictures, none of the six grades came from strokes.

What the grades came from. Soft areas several millimetres across on one face: on face B of 7296/0023,
7296/0016, 7296/0021 and 8448/0020, on face A of 7296/0029, and blobs on face A of 8448/0012 and 8448/0033. The
reader answers about 0.7 on them. The same clouds had appeared in the earlier reversed-stack control of these
strips. On 7296/0023 the reader is at or above 0.5 on 5.9 % of face A and 17.4 % of face B; the contrast with face
B as candidate takes the cloud as its first axis (variance 25 on B against 6 on A), and with face A as candidate
it is pushed away from the ink direction, because that direction also varies on B. The strokes on face A are then
lost: +0.45 % above against 0.51 % below.

What the clouds are is not known. Three checks on stored data:

- They do not follow the gap behind the face. Correlation of the reader's answer on face B with the local share
  of wide gaps behind B: +0.04, +0.10, -0.12, +0.07, +0.02 on five strips.
- They do not follow the sheet's thickness in one direction: -0.12 to +0.13.
- The mean CT profile through the sheet is nearly the same at cloud points and at quiet points of the region run
  of 7296/0023: the sheet is 8.1 against 8.5 voxels thick and the gap behind B is 75 against 79 grey levels. A
  neighbour pressed against the back would look different. (At points where the reader marks face A the sheet is
  9.0 voxels thick, half a voxel more than at quiet points.)

Rules tried to tell clouds from writing, on stored features.

| rule | outcome |
|---|---|
| Subtract each face's local background (the mode of every feature over 2 to 4.6 mm) before the contrast | Human-labelled scores hold at 3 mm (0.876, 0.889, 0.934, 0.931). The two bold lines break (PHerc0306B 0.870, PHerc0343 0.961 at 3 mm). Whole strips are not rescued (7296/0023: face A +2.1 % against 2.3 %) |
| Count only thin marks (those a morphological opening of 0.45 to 0.75 mm removes) | Known ink is itself broad by this measure: on the PHerc0841 line 94 % of the marks survive an opening of 0.45 mm and 82 % one of 0.6 mm. Useless |
| Set aside discs of 1.2 to 3 mm that are filled to 85 % with marks | Sets aside 8 to 87 % of the known-text regions at 1.5 mm, and 23 to 58 % of three of them at 3 mm |
| Set aside where the local mode of the score is high | Finds the clouds (5 to 14 % of the points) and also 50 % of the PHerc0306B line and 33 % of the PHerc0343 line, whose bold strokes saturate |
| Softness of the borders | Border width of the reader's answer: 7 to 14 feature points on known text, 17 to 24 on clouds, 16 on the cloud of 7296/0029. Overlaps; not used |
| Set aside where the lower quartile of a 4.6 mm window is above 3 spreads and above half the upper decile | Nothing on all seven known-text regions (0.0 %). The cores of the three largest clouds (2.8 to 3.5 % of the points; 9.5 to 16.7 % with the margin). Misses the ragged ones. Adopted |

The adopted rule is a guard against the plainest case, not a test for writing. With it the ten strips grade one
clear (7296/0029, a soft cloud and blobs on face A), three weak and six none. It was designed after looking at
these ten strips. The only independent check is that it sets nothing aside on the seven known-text regions, so
their numbers are unchanged.

The stroke forms. The forms of earlier readings (two lines on 7296/0023, thin forms in lines on 7296/0016)
appear on face A in the reader and in the contrast, and not on face B (`results/PHerc0826/stroke_forms_two_strips.jpg`).
The whole-strip count does not carry them. On the region of 7296/0023 it is weak (+1.4 to +1.5 %). On the region
of 7296/0016 it fails: face A +0.5 % (-0.2 to +1.2), face B +11.3 % (+7.2 to +15.7) from soft patches at the same
place. No new letter forms were found.

What follows for the tool.

- A grade says that one face carries something the other lacks. It never says the something is writing.
- One axis per region fits a few square centimetres of one kind of content. A mixed strip needs a fit per window;
  the report now lists the windows with the largest excess (`places`), but each is still scored on the strip's axis.
- Telling strokes from soft areas needs shape, and the tool has no shape criterion.

## The December 2026 reconstructions, and what they changed (version 0.3)

On 23 December 2026 the organisers published new reconstructions of about twenty scrolls ("vctomo", Paganin
delta/beta 1000 with an unsharp mask, corrected geometry), stored as Zarr v3 with shards of `vc-delta3d` chunks.

Reading them. `ct3.py` fetches only the index at the end of a shard (checked against its CRC-32C) and the inner
chunks a cutout touches, over connections kept open, and decodes with the organisers' own codec package. A store
round trip (written with their encoder, read back through `CT3`) is one of the tests.

Coordinates. A new reconstruction is not in the frame of the old one: it is longer by about 0.3 % along the
scroll and shifted by a few tens of voxels. `dev/register.py` cuts cubes of 192 voxels on rings around the centre
line at twelve heights, measures the shift of each by phase correlation, and fits one affine map. PHerc0257: 47 of
49 cubes used, residual median 0.21 voxel, z scale 1.00281. PHerc0343: 67 cubes, 0.75. PHerc0211: 48 of 50, 0.39.
Check: for PHerc0306B the organisers published their own transform between the 2025 volume and the reconstruction
of 2 December; the fitted one differs from it by 0.59 / 0.19 / 0.28 voxel rms in z / y / x over a grid through the
whole scroll. For the volumes of 23 December no transform had been published when this was written.

Same reading. The PHerc0343 line was read on both reconstructions (surface carried over with `--move`).
Reader V3 marks 38.2 % of face A on the old one and 39.5 % on the new one, and its answers correlate at 0.969. On
a strip without established text (PHerc0257) the correlation is 0.94 and the marked share rises from 10.2 to
12.1 %. The CT is sharper by eye and by its mean gradient (21.6 against 30.8 grey levels per voxel on one cube);
the strokes the reader draws are as broad as before.

The fixed level broke. On the new PHerc0343 volume versions 0.1 and 0.2 named face B and graded it weak, with
the known letters in plain view on face A. The count was taken at d >= 5, and d is in units of the control face's
spread. That spread was 1.55 on the old volume and 2.12 on the new one (the back face answers a little more
often there: 11.8 against 15.5 % of it at .5), so the same letters fell just under the level: 20.7 % of the
paired points above +5 became 0.2 %. Nothing about the letters had changed.

The own level. The count is now taken at each direction's own 5 % level (`level_for`): the lowest level at
which at most 5 % of the marks would be expected without ink. Marks above it minus points below its negative, as
a share of the paired points, with the block bootstrap as before. Grades: clear when the interval lies above 5 %,
weak when above 0.5 %, none otherwise or when no such level exists. On the new PHerc0343 volume this gives face A
+23.1 % (+14.5 to +31.7) at level 3.0, clear. On every earlier known-text region the face and the grade are what
they were (six clear, PHerc0211 weak, the PHerc0826 region weak at +1.2 %, +0.7 to +1.8). On the ten whole strips
of PHerc0826 no grade is clear any more (two weak, eight none): the clouds are matched by decoys up to high levels.
The bootstrap interval is computed at the level chosen on the same data, so it is somewhat too narrow.

## Not done

- A shape criterion that tells strokes from soft areas, and a fit per window for large strips.
- The robustness table (bands, averaging, level) for the own-level count; a bootstrap that chooses the level anew
  in every draw.

- A mode that needs no surface (flatten a cube, find all faces, pair them). The geometry exists in our
  dense reader; it was not joined to this tool.
- A backbone without ink labels on a scan where one could work (DINOVOL on a 2.4 um scan).
- A control that cannot see the sheet's own written face: a reader with a shallower stack, or sheets isolated
  before reading.
- A graphics card. Everything ran on CPU threads.
- A held-out test. Every number above is from development data, and the design choices (last 32 features, four
  bands, mode rule, 6 voxel averaging, the own level and its two thresholds) were made while looking at these same regions.
