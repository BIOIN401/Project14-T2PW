# Kit comparison: A=oq61-kbase2 -> B=oq61-khead2

oq61-kbase2: tree: C:/t/oq/OQ-61-base | sha: 6b3b3a7105a64b173ec175cfb84631bccc72b569
oq61-khead2: tree: C:/t/oq/OQ-61 | sha: 281dfab811118cd6e4cdfa783355d198b9081e06

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 65 -> 65 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 17 -> 17 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 20 -> 20 | 20 -> 20 | 0 | 0 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.82), urea_cycle_bands (x0.82), urea_cycle_cell (x0.75), urea_cycle_spine (x0.93)

sha256 of every checks.json, A then B:
- oq61-kbase2 artemisinin ab41ffd824255dd57e8bac25e58a9c1a51ddec5eb50374b12607bf9166a29af9
- oq61-khead2 artemisinin ab41ffd824255dd57e8bac25e58a9c1a51ddec5eb50374b12607bf9166a29af9
- oq61-kbase2 biotin ea636615cce2a4fa1aa0af3e66eac0584d604ee1007a5c70a7746539c307b6eb
- oq61-khead2 biotin ea636615cce2a4fa1aa0af3e66eac0584d604ee1007a5c70a7746539c307b6eb
- oq61-kbase2 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq61-khead2 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq61-kbase2 urea_cycle 2541c0a1ba13e602c5e1c26e88bc0225676022cdbc7b7249e9a731310a5cf76c
- oq61-khead2 urea_cycle 2541c0a1ba13e602c5e1c26e88bc0225676022cdbc7b7249e9a731310a5cf76c
