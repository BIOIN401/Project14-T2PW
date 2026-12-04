# compare vis25-4 -> vis26-2

trees: A=C:/t/vr-r1 B=C:/t/vr-r2 ; inputs: A=d1203 B=d1203

Cells: `value` if equal, else `A -> B (delta)`.

## Totals (auto style)
| metric | A -> B |
|---|---|
| crossings | 32 |
| backward_products | 4 |
| products | 118 |
| pathways_auto | 9 |
| overlaps_n_of_36 | 1 |
| drawings | 36 |
| selfcheck_ok_n_of_36 | 36 |
| empty_cells_pct_mean | 55.2 -> 57.1 (+1.9) |
| jargon_hits | 0 |
| labels_truncated | 0 |
| currency_on_main_row | 1 |
| currency_named_main | 0 |
| duplicate_names | 42 |

## Per pathway, auto style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 | 0 | True | 0 | 2292 | 910 | 3597 | 0 | 0 | 29.39 -> 35.06 (+5.67) | 0 | 0 | 0 | 3 | 5 | 0 | 0 | 1100 |
| enterobactin | 4 | 0 | 11 | 58.2 | 0 | True | 0 | 2181 | 924 | 6176 | 0 | 0 | 51.35 -> 57.17 (+5.82) | 0 | 0 | 0 | 2 | 22 | 1 | 0 | 769 |
| lipid-a | 12 | 1 | 30 | 63.3 | 0 | True | 0 | 3040 | 2834 | 19677 | 0 | 0 | 192.35 -> 204.68 (+12.33) | 0 | 0 | 0 | 15 | 70 | 5 | 0 | 1102 |
| ceramide-sphingolipid | 2 | 3 | 16 | 56.1 | 0 | True | 0 | 2131 | 1152 | 5682 | 0 | 0 | 58.36 -> 81.97 (+23.61) | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 684 |
| chlorophyll | 1 | 0 | 20 | 66.5 | 0 | True | 0 | 4267 | 1424 | 5544 | 0 | 0 | 35.59 -> 42.24 (+6.65) | 0 | 0 | 0 | 6 | 18 | 0 | 0 | 379 |
| coenzyme-a | 3 | 0 | 11 | 45.5 | 0 | True | 0 | 2048 | 668 | 4592 | 0 | 0 | 43.38 -> 57.43 (+14.05) | 0 | 1 | 0 | 3 | 17 | 0 | 0 | 694 |
| sour-taste | 2 | 0 | 0 | 33.3 -> 50.0 (+16.7) | 0 | True | 0 | 497 -> 603 (+106) | 800 -> 974 (+174) | 2072 -> 3223 (+1151) | 0 | 0 | 29.1 -> 47.9 (+18.8) | 0 | 0 | 0 | 4 | 17 -> 13 (-4) | 0 -> 1 (+1) | 0 | 620 -> 619 (-1) |
| furochromone | 5 | 0 | 10 | 57.5 | 0 | True | 0 | 1800 | 608 | 3238 | 0 | 0 | 31.58 -> 37.33 (+5.75) | 0 | 0 | 0 | 0 | 19 | 1 | 0 | 384 |
| ent-item6 | 2 | 0 | 9 | 60.0 | 0 | True | 0 | 2113 | 852 | 5159 | 0 | 0 | 35.32 -> 41.32 (+6) | 0 | 0 | 0 | 2 | 25 | 1 | 0 | 554 |

## Per pathway, bands style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 | 0 | True | 0 | 2292 | 910 | 3597 | 0 | 0 | 29.39 -> 35.06 (+5.67) | 0 | 0 | 0 | 3 | 5 | 0 | 0 | 1100 |
| enterobactin | 6 | 0 | 11 | 55.0 | 0 | True | 0 | 1595 | 804 | 4757 | 0 | 0 | 52.01 -> 57.51 (+5.5) | 0 | 0 | 0 | 2 | 26 | 1 | 0 | 480 |
| lipid-a | 12 | 1 | 30 | 63.3 | 0 | True | 0 | 3040 | 2834 | 19677 | 0 | 0 | 192.35 -> 204.68 (+12.33) | 0 | 0 | 0 | 15 | 70 | 5 | 0 | 1102 |
| ceramide-sphingolipid | 2 | 3 | 16 | 56.1 | 0 | True | 0 | 2131 | 1152 | 5682 | 0 | 0 | 58.36 -> 81.97 (+23.61) | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 684 |
| chlorophyll | 1 | 0 | 20 | 66.5 | 0 | True | 0 | 4267 | 1424 | 5544 | 0 | 0 | 35.59 -> 42.24 (+6.65) | 0 | 0 | 0 | 6 | 18 | 0 | 0 | 379 |
| coenzyme-a | 10 | 0 | 11 | 50.0 | 0 | True | 0 | 2276 | 780 | 7408 | 0 | 0 | 80.52 -> 85.52 (+5) | 0 | 1 | 0 | 3 | 37 | 3 | 0 | 1197 |
| sour-taste | 1 -> 2 (+1) | 0 | 0 | 50.0 | 0 | True | 0 | 603 | 974 | 3211 -> 3223 (+12) | 1 -> 0 (-1) | 0 | 40.87 -> 47.9 (+7.03) | 0 | 0 | 0 | 4 | 12 -> 13 (+1) | 2 -> 1 (-1) | 0 | 597 -> 619 (+22) |
| furochromone | 5 | 0 | 10 | 57.5 | 0 | True | 0 | 1800 | 608 | 3238 | 0 | 0 | 31.58 -> 37.33 (+5.75) | 0 | 0 | 0 | 0 | 19 | 1 | 0 | 384 |
| ent-item6 | 4 | 0 | 9 | 47.2 | 0 | True | 0 | 1730 | 732 | 4262 | 0 | 0 | 43.52 -> 48.24 (+4.72) | 0 | 0 | 0 | 2 | 27 | 0 | 0 | 659 |

## Per pathway, cell style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.0 | 0 | True | 0 | 2870 | 870 | 5046 | 0 | 0 | 39.59 -> 45.19 (+5.6) | 0 | 0 | 0 | 3 | 7 | 0 | 0 | 1230 |
| enterobactin | 4 | 0 | 11 | 58.2 | 0 | True | 0 | 2181 | 924 | 6176 | 0 | 0 | 51.35 -> 57.17 (+5.82) | 0 | 0 | 0 | 2 | 22 | 1 | 0 | 769 |
| lipid-a | 12 | 1 | 30 | 67.8 | 0 | True | 0 | 3845 | 3964 | 30558 | 0 | 0 | 222.62 -> 235.39 (+12.77) | 0 | 0 | 0 | 15 | 74 | 3 | 0 | 2229 |
| ceramide-sphingolipid | 4 | 3 | 16 | 54.3 | 0 | True | 0 | 4080 | 854 | 8743 | 0 | 0 | 119.39 -> 142.82 (+23.43) | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 2123 |
| chlorophyll | 2 | 0 | 20 | 69.1 | 0 | True | 0 | 6031 | 1236 | 7499 | 0 | 0 | 92.9 -> 99.81 (+6.91) | 0 | 0 | 0 | 6 | 15 | 0 | 0 | 419 |
| coenzyme-a | 10 | 0 | 11 | 52.9 | 0 | True | 0 | 2619 | 900 | 8962 | 0 | 0 | 84.02 -> 89.31 (+5.29) | 0 | 1 | 0 | 3 | 37 | 3 | 0 | 1327 |
| sour-taste | 3 -> 5 (+2) | 0 | 0 | 19.0 -> 23.8 (+4.8) | 0 | True | 0 | 545 | 1252 | 5326 -> 5629 (+303) | 2 -> 0 (-2) | 0 | 64.24 -> 71.23 (+6.99) | 0 | 0 | 0 | 4 | 16 -> 17 (+1) | 2 -> 1 (-1) | 0 | 732 -> 722 (-10) |
| furochromone | 6 | 0 | 10 | 59.1 | 0 | True | 0 | 2055 | 706 | 4203 | 0 | 0 | 40.01 -> 45.92 (+5.91) | 0 | 0 | 0 | 0 | 20 | 1 | 0 | 534 |
| ent-item6 | 2 | 0 | 9 | 60.0 | 0 | True | 0 | 2113 | 852 | 5159 | 0 | 0 | 35.32 -> 41.32 (+6) | 0 | 0 | 0 | 2 | 25 | 1 | 0 | 554 |

## Per pathway, spine style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 5 | 0 | 11 | 40.0 | 1 | True | 0 | 1280 | 844 | 4609 | 3 | 0 | 77.72 -> 91.22 (+13.5) | 0 | 0 | 0 | 3 | 16 | 1 | 0 | 1239 |
| enterobactin | 9 | 0 | 11 | 51.1 | 0 | True | 0 | 1774 | 868 | 5398 | 0 | 0 | 66.05 -> 75.91 (+9.86) | 0 | 0 | 0 | 2 | 28 | 2 | 0 | 714 |
| lipid-a | 27 | 1 | 30 | 50.0 | 0 | True | 3 | 3030 | 1962 | 22467 | 0 | 2 | 252.43 -> 360.43 (+108) | 0 | 0 | 0 | 15 | 108 | 9 | 0 | 1112 |
| ceramide-sphingolipid | 2 | 1 | 16 | 20.0 | 0 | True | 0 | 1260 | 878 | 9133 | 0 | 0 | 68.77 -> 105.27 (+36.5) | 0 | 0 | 0 | 7 | 34 | 0 | 0 | 1829 |
| chlorophyll | 4 | 0 | 20 | 61.4 | 0 | True | 0 | 4265 | 1102 | 6362 | 0 | 0 | 67.57 -> 125.96 (+58.39) | 0 | 0 | 0 | 6 | 28 | 0 | 0 | 376 |
| coenzyme-a | 3 | 0 | 11 | 45.5 | 0 | True | 0 | 2048 | 668 | 4592 | 0 | 0 | 43.38 -> 57.43 (+14.05) | 0 | 1 | 0 | 3 | 17 | 0 | 0 | 694 |
| sour-taste | 2 -> 3 (+1) | 0 | 0 | 33.3 | 0 | True | 0 | 497 | 800 | 2072 | 0 | 0 | 29.1 -> 54.43 (+25.33) | 0 | 0 | 0 | 4 | 17 | 0 | 0 | 620 |
| furochromone | 8 | 0 | 10 | 47.2 | 0 | True | 0 | 1691 | 688 | 3621 | 0 | 0 | 41.24 -> 45.96 (+4.72) | 0 | 0 | 0 | 0 | 24 | 1 | 0 | 414 |
| ent-item6 | 3 | 0 | 9 | 45.0 | 0 | True | 1 | 1867 | 610 | 4079 | 0 | 0 | 56.01 -> 65.26 (+9.25) | 0 | 0 | 0 | 2 | 19 | 0 | 0 | 539 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit ~40 MP: lipid-a_auto (x0.76), lipid-a_bands (x0.76), lipid-a_cell (x0.57), lipid-a_spine (x0.91), chlorophyll_auto (x0.90), chlorophyll_bands (x0.90), chlorophyll_cell (x0.81)
