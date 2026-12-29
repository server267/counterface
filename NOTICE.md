# Notices

Code. Everything under `counterface/`, `tests/` and `tools/` is released under the MIT licence (see `LICENSE`).
`counterface/reader_v3.py` is an inference-only implementation that follows the Vesuvius Challenge reference model
code (repository `ScrollPrize/villa`, MIT).

Pictures, maps, surfaces and reports. Everything under `results/` derives from
[Vesuvius Challenge open data](https://scrollprize.org/data) (CT scans, the organisers' surface predictions and
centre lines) and is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): attribution,
non-commercial use. The MIT licence does not cover these files.

Model weights. No weights are included. The tool loads the public Reader V3 checkpoint
(`domenicor046/reader-v3`, revision `aee1d64bced4eb35546348f3d276b9e2a0b99c46`, MIT) and checks its SHA-256.
The maps of other public readers shown under `results/PHerc0257/` were made with the unchanged checkpoints
`domenicor046/reader-v4` (MIT), `ruiconte/argus-v3` (MIT), `scrollprize/ink_9um` (MIT, seeds 42 and 43) and the
community "Reader V5" release of 22 December 2026 (code MIT, weights CC BY-NC 4.0, hub revision
`187f7bd61d9597a01e5e46740da8bcdc55d49b6c`).

Codec. The newer volume stores are read through the organisers' `vc-delta3d` package (MIT), which is not
included.
