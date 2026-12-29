# PHerc0257: seven sheets with marks on one face only

Status: 29 December 2026. This is not a reading. It is a record of where a two-face reading of an unread scroll shows something that behaves like writing, how we checked it, and what we couldn't settle. Everything can be recomputed from public data with the files in this folder.

PHerc0257 is one of the scrolls on the 2027 Grand Prize list. We don't know of any published letters from it.

![sheet C, right part](pictures/sheet_C_right_part_readers.jpg)

*Sheet C, right part, about 2 cm wide. From the left: Reader V3, V4 and V5 on the front face, their mean, and Reader V5 on the back face of the same sheet. Every pixel comes from the scan and a public reader. Nothing is drawn in.*

![two rows of sheet C](pictures/sheet_C_two_rows_all_readers_agree.jpg)

*Two neighbouring rows of sheet C, levelled. Top: what Readers V3, V4 and V5 all mark on the front (geometric mean). Bottom: the same for the back.*

![two forms on sheet D](pictures/sheet_D_two_forms_all_readers_agree.jpg)

*One line on sheet D, levelled, same layout. The two round forms in the middle are each 2.6 to 3.0 mm wide.*

## The scroll

In the upper third of the scan the roll is squashed flat around a V-shaped core. Near the core each winding is two nearly flat limbs of about 2 cm, joined by tight folds. Lines of writing run around the roll, so one limb shows about nine letter positions of a line. The roll's axis is tilted about 12 degrees against the scan's z axis, so in a chart that uses z as vertical the lines slope by about 10 degrees, one way on one limb and the other way on the next.

## The sheets

The surfaces are in `surfaces/` (tifxyz, one node every 16 voxels, in the coordinates of the 2025 reconstruction `20250821151750`). They were traced automatically from the organisers' public surface prediction, on slabs of 2,304 and 3,456 planes. Nothing was traced by hand and no ink signal went into the tracing.

| sheet | surface | extent in the 2025 volume (x, y, z) | area | front face |
|---|---|---|---|---|
| A | `sheet_A_column`, `sheet_A_upper` | 3055-5029, 2694-5495, 11520-14975 | 8.3 cm2 | six rows over the height; the fullest has 9 to 10 marks over 18 mm |
| B | `sheet_B_column` | 3090-4635, 2725-5317, 11519-14976 | 5.9 cm2 | about nine rows, about 40 marks; one winding nearer the core than A |
| C | `sheet_C`, `sheet_C_second_trace` | 3192-4858, 3006-5212, 11528-14974 | 8.4 cm2 | five rows of bold strokes on its right limb and roof; the two lowest rows have 4 and 7 clear shapes |
| D | `sheet_D` | 3442-5115, 2994-4702, 13569-14973 | 1.5 cm2 | one line of about nine marks; two of them are round forms side by side |
| E | `sheet_E` | 3734-4597, 3572-4794, 12689-14978 | 2.1 cm2 | bold strokes in three rows |
| F | `sheet_F` | 2901-5316, 2580-6058, 12674-14975 | 5.1 cm2 | bold strokes on its left and middle part; the right part is cloudy on both faces |
| G | `sheet_G` | 2929-4691, 2722-5845, 12673-14056 | 2.6 cm2 | two rows of dots and one upright; no stroke shapes |

Sheets C to G were not picked by eye. `tools/census.py` ranks every traced sheet by its longest row of separate marks on one face. After 50 of the 307 sheets in the upper third, it had sheet A first, then the sheet just inside sheet C (rows of dots), then sheet C's right part. All 307 were then read in quick mode. One was too small to rank (under 0.3 cm2 with both faces found). Of the other 306, 41 graded clear, 81 weak and 184 none. Four clear sheets among the top 35 of the ranking had not been looked at before. All four (D to G) were read again in full, with Reader V4, and on the 2025 reconstruction; D and E also with Reader V5.

D to G are pieces of other windings. Measured from the roll's centre line, sheets D, F and G lie at about 9.5, 10.0 and 8.8 mm, farther out than sheet A (6.6 mm), and sheet E at about 2.8 mm, inside sheet C (5.1 mm). None of them touches A, B or C.

## Numbers

Excess of the front face over the back at the sheet's own 5% level (see the main README for what that means):

| sheet (surface) | reconstruction | excess (95% interval) | grade | Reader V3 >= 0.5, front / back |
|---|---|---|---|---|
| A upper | December 2026 | +9.6% (7.9 to 11.2) | clear | 11.6 / 1.8% |
| A upper | 2025 | +9.1% (7.6 to 10.7) | clear | 9.0 / 1.3% |
| A column | December 2026 | +2.0% (1.5 to 2.7) | weak | 10.5 / 3.5% |
| B column | December 2026 | +30.3% (27.5 to 33.4) | clear | 12.4 / 0.8% |
| C | December 2026 | +8.8% (7.1 to 10.5) | clear | 15.3 / 2.9% |
| C | 2025 | +8.2% (6.4 to 9.8) | clear | 11.8 / 2.8% |
| C, second trace (quick mode) | December 2026 | +13.6% (11.3 to 16.0) | clear | 17.0 / 3.0% |
| D | December 2026 | +14.8% (10.2 to 20.9) | clear | 14.3 / 1.9% |
| D | 2025 | +16.7% (11.3 to 21.7) | clear | 11.7 / 1.1% |
| E | December 2026 | +18.1% (14.1 to 22.7) | clear | 11.9 / 0.7% |
| E | 2025 | +14.5% (10.6 to 19.0) | clear | 8.9 / 0.4% |
| F | December 2026 | +9.3% (7.2 to 11.4) | clear | 8.7 / 1.3% |
| F | 2025 | +12.1% (9.6 to 14.3) | clear | 6.9 / 0.4% |
| G | December 2026 | +36.6% (31.4 to 41.1) | clear | 12.8 / 0.8% |
| G | 2025 | +19.7% (15.8 to 23.8) | clear | 8.9 / 0.7% |

The reports are in `reports/`. "A column" only gets a weak grade because a single direction is fitted to 8 cm2 of mixed content (see "Limits" in the main README). Its upper part on its own is clear.

## What we checked

1. The other face. On every sheet the marks are on one face. Reader V5 on sheet C marks 11.9% of the front and 1.7% of the back, on sheet D 12.8 and 2.2%, on sheet E 11.3 and 0.0%.
2. The other reconstruction. The surface was traced on the 2025 reconstruction and carried over to the December 2026 one with `registration_2025_to_2026.json`. Reader V3's maps on the two correlate at 0.941 on the front of sheet C, 0.927 on sheet A, and 0.964, 0.935, 0.956 and 0.931 on sheets D, E, F and G (`tools/compare_runs.py`). Pictures: `pictures/sheet_C_two_rows_2025_reconstruction.jpg`, `pictures/sheet_C_two_rows_2026_reconstruction.jpg`, `pictures/sheet_D_two_forms_2025_reconstruction.jpg` and `pictures/sheet_E_2025_reconstruction.jpg`.
3. Other readers. Share of sheet C's front / back marked at 0.5, and correlation with Reader V3 on the front: Reader V4 9.7 / 2.5%, 0.865; Reader V5 11.9 / 1.7%, 0.881; Argus V3 29.3 / 9.6%, 0.918; the two 9 µm readers (`ink_9um`, seeds 42 and 43) 29.5 / 20.2%, 0.537 and 26.5 / 14.5%, 0.586. V3, V4, V5 and Argus share training ancestry, so their agreement isn't independent evidence. The 9 µm readers were trained on different labels. They fire on both faces here and separate them badly, but the two rows stand out in them as well (`pictures/sheet_C_two_rows_other_readers.jpg`). On sheets D and E only V4 and V5 were run: sheet D, V4 10.9 / 1.6%, 0.886 and V5 12.8 / 2.2%, 0.912; sheet E, V4 9.6 / 0.4%, 0.863 and V5 11.3 / 0.0%, 0.884 (`pictures/sheet_D_two_forms_readers.jpg`, `pictures/sheet_E_all_readers_agree.jpg`). On sheets F and G only V4: 7.4 / 1.5%, 0.860 and 10.4 / 2.3%, 0.876.
4. The neighbours. On the right limb, the traced sheets on either side of sheet C read blank or nearly blank in the same search: +0.4% (none) 18 voxels outward, +4.3% (weak) 16 voxels inward.
5. More traces. Two traces of sheet C from different starting planes share 13,800 nodes, and 96.7% of those are within 3 voxels of each other. A third trace, started lower down, covers the fifth row again and shows the same shapes: +24.2% (17.7 to 30.2), clear. Above the first row the same sheet reads blank up to z 16,500 (+0.9%, none), which is what an upper margin would look like. Below z 12,600 its inner-left limb has more rows (+7.1%, 5.4 to 8.8, clear). Those three pieces are not in `surfaces/`.
6. Row spacing. Lines of writing lie in planes at right angles to the roll's axis. `tools/row_phase.py` fits that axis from the marks on one piece and profiles the marks along it. On sheet C's right part the rows repeat every 4.90 mm (autocorrelation +0.57), on sheet A every 4.80 mm. The upper rows of sheet C sit at the heights of sheet A's rows (profile correlation +0.83 at zero shift over 13.8 mm).
7. The shape of the sheet. A ring-shaped mark could be the rim of a blister or a flake. On sheets D and E we compared Reader V3's marks with the relief of the front face (the face found point by point, minus the smooth face the reader was given). Relief predicts the marks no better than chance: AUC 0.50 on sheet D and 0.55 on sheet E, where 0.5 means no relation. Depth sections through the ring on sheet D show no rim, dome or pit under it. The script for this check is not in the repository.
8. Letter shapes, tentatively. We are not papyrologists. On sheet C the fourth row has an omega-like shape and the fifth a nu. A shape in the second row could be part of an eta, a gamma or a tau. On sheet D two round forms sit side by side on one line: an oval ring, and a ring with a bar from its right side to the middle. They have the shapes of an omicron and a theta or a rounded epsilon. Reader V4 draws both thinner than V3 and V5 do, and on the 2025 reconstruction the bar is fainter. Sheets E and F have bold strokes we can't name, and sheet G only dots. There is no word. On sheets A and B we see what is probably ink, and no secure pair of letters.

## What is still open

- No ten letters and no word. Shapes can be counted, but letters can't yet be named with any confidence. The two lowest rows of sheet C are neighbouring lines with 4 and 7 clear shapes. Sheet D has two shaped forms next to each other and blobs on either side.
- Sheets D to G are single pieces and stand alone. No other trace of ours covers sheet D, so its line can't be followed further yet. The back face of sheet D has one soft blob beside the ring, on both reconstructions. Sheet E continues upward in the next slab, where it only grades weak (+4.6%, 2.7 to 7.3).
- The rows on sheet A don't pass a strict test. The plain CT has banding at the same slope, because the fibres run the way the writing runs. Stricter tests find rows beyond chance on sheet B (six separated strips, all orderings: p 0.001 and 0.016) and on sheet C (row scan of the full-resolution maps: tails of 0.001 at the two best angles), but not on sheet A.
- One patch of sheet C is doubtful. Around chart position x 3700-3850, y 2000-2100 (reading orientation) the two traces part by more than 6 voxels over about 1.4 x 0.9 mm, and marks show up on the back face there. Don't link anything across that patch. The shapes to its right are where both traces agree.
- Nothing is certain across a fold. The rows on the two sides of the tight south-east fold are half a line spacing out of step, and the sheets just inside it share the step of sheet C's right limb. That would fit a column of text that runs up the right limb, over the roof and down the next sheet, with the gap between columns at the fold. We built a joined surface round the corner to test this. Its far side shows rows of dots without letter shapes, and the geometry of the corner can't be settled from the scan. So this is a guess.
- The search covers the upper third only, and in quick mode. Of its 41 clear sheets we have looked at eight; the pictures of the others were not checked one by one. A first look at five other unread scrolls with the same tools (five or six large sheets each) showed soft blobs or nothing.

## Files

- `surfaces/NAME/{x,y,z}.tif, meta.json`: the traced surfaces.
- `registration_2025_to_2026.json`: 3 x 4 matrix (z, y, x) from the 2025 reconstruction to the December 2026 one.
- `centre_line.json`: the roll's centre line, used to orient the normals (from the organisers' open data; its `source` field names the file).
- `reports/NAME_YEAR.json`: the full counterface report for each run.
- `maps/NAME_YEAR/*.png`: the readers' maps at a quarter of the resolution (4 voxels per pixel, 0 to 255 for 0 to 1), in the surface's own grid. `reader-v3_a` is the front face, `reader-v3_b` the back, and so on; `both_faces_found` marks where the pair exists. Turn a map by half a turn to get reading orientation.
- `pictures/`: the pictures shown or named here, plus `sheet_A_column.jpg`, `sheet_B_column.jpg`, `sheet_A_two_lines_three_readers.jpg`, and `sheet_F.jpg` and `sheet_G.jpg` (Reader V3 on the front above, on the back below).
- `index.json`: which files belong to which sheet.

## Recompute

```
python -m counterface sheet \
  --volume https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0257/volumes/20261223202814-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0 \
  --move results/PHerc0257/registration_2025_to_2026.json \
  --surface results/PHerc0257/surfaces/sheet_C --centre results/PHerc0257/centre_line.json \
  --weights reader-v3.pth --out runs/sheet_C_2026 --threads 12 --um 9.362 --cache cache

python -m counterface sheet \
  --volume https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0 \
  --surface results/PHerc0257/surfaces/sheet_C --centre results/PHerc0257/centre_line.json \
  --weights reader-v3.pth --out runs/sheet_C_2025 --threads 12 --um 9.362 --cache cache

COUNTERFACE_RUNS=runs python tools/inkview.py sheet_C_2026 sheet_C.jpg stock_a,stock_b 2700 5024 0 3700
COUNTERFACE_RUNS=runs python tools/compare_runs.py sheet_C_2025 sheet_C_2026 compare.jpg
COUNTERFACE_RUNS=runs python tools/census.py sheet_ census.tsv
```

A whole sheet took 25 to 35 minutes on 12 CPU threads of a shared server, most of it fetching the scan around the sheet, and about 10 GB of memory. Add `--quick` to halve the reading time and `--no-slab` to keep the run folder small. The December 2026 volume needs the organisers' `vc-delta3d` codec (see the main README).

The maps of the other readers were made by feeding the same two face stacks to each public checkpoint through its own published inference code. That glue is not in this repository.
