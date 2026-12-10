# Kit comparison: A=oq15-base -> B=oq15-head

oq15-base: tree: C:/t/oq/OQ-15-kbase | sha: 6ca7a06ff9da21a7c82dcdd45bd5f3e34285ecff
oq15-head: tree: C:/t/oq/OQ-15-khead | sha: 6b9609bb1c26c8524605908a127afca1db30d534

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 58 -> 58 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 18 -> 18 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 16 -> 16 | 21 -> 21 | 0 | 0 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.79), urea_cycle_bands (x0.85), urea_cycle_cell (x0.79), urea_cycle_spine (x0.93)

sha256 of every checks.json, A then B:
- oq15-base artemisinin d01be008c8c670920cec86e62900f83e05139a39a62047a84c467452fb542976
- oq15-head artemisinin d01be008c8c670920cec86e62900f83e05139a39a62047a84c467452fb542976
- oq15-base biotin 4a2ff0ac3fe1b47a00f677a15d07d65759d63d6eceaaf33e13a02176895ef1a5
- oq15-head biotin 4a2ff0ac3fe1b47a00f677a15d07d65759d63d6eceaaf33e13a02176895ef1a5
- oq15-base irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq15-head irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq15-base urea_cycle f86fddeed6cce347c4e774f76dffa07bf7cc6b5f84b75331dda3bb56cf56f728
- oq15-head urea_cycle f86fddeed6cce347c4e774f76dffa07bf7cc6b5f84b75331dda3bb56cf56f728
