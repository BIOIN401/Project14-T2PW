# compare base1203 -> vis26-1

trees: A=C:/t/vis-m-base B=C:/t/vr-r2 ; inputs: A=d1203 B=d1203

Cells: `value` if equal, else `A -> B (delta)`.

## Totals (auto style)
| metric | A -> B |
|---|---|
| crossings | 70 -> 63 (-7) |
| backward_products | 24 -> 4 (-20) |
| products | 118 |
| pathways_auto | 9 |
| overlaps_n_of_36 | 1 |
| drawings | 36 |
| selfcheck_ok_n_of_36 | 36 |
| empty_cells_pct_mean | 50.8 -> 53.1 (+2.3) |
| jargon_hits | 14 -> 10 (-4) |
| labels_truncated | 6 |
| currency_on_main_row | 2 |
| currency_named_main | 2 |
| duplicate_names | 44 |

## Per pathway, auto style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 | 0 | True | 1 | 2929 | 1164 | 5720 | 2 | 0 | 38.14 -> 47.81 (+9.67) | 4 | 0 | 0 | 3 | 5 | 0 | 0 | 1120 |
| enterobactin | 7 | 0 | 11 | 52.7 | 0 | True | 0 | 2140 | 860 | 6547 | 1 | 1 | 63.09 -> 71.36 (+8.27) | 2 | 1 | 2 | 2 | 23 | 1 | 0 | 644 |
| lipid-a | 17 | 1 | 30 | 64.3 | 0 | True | 5 | 4145 | 2620 | 23630 | 4 | 1 | 215.76 -> 233.19 (+17.43) | 0 | 0 | 0 | 15 | 68 | 3 | 0 | 1268 |
| ceramide-sphingolipid | 7 | 3 | 16 | 55.6 | 0 | True | 0 | 2975 | 1168 | 7950 | 1 | 3 | 78.9 -> 105.46 (+26.56) | 0 | 0 | 0 | 7 | 19 | 0 | 0 | 934 |
| chlorophyll | 6 -> 5 (-1) | 9 -> 0 (-9) | 20 | 53.6 -> 66.8 (+13.2) | 0 | True | 0 | 3248 -> 6138 (+2890) | 1770 -> 1312 (-458) | 8707 -> 7979 (-728) | 1 | 0 | 58.91 -> 102.04 (+43.13) | 0 | 0 | 0 | 7 | 15 -> 14 (-1) | 0 | 0 | 902 -> 399 (-503) |
| coenzyme-a | 19 -> 13 (-6) | 5 -> 0 (-5) | 11 | 30.0 -> 46.7 (+16.7) | 0 | True | 0 | 1502 -> 2801 (+1299) | 836 -> 668 (-168) | 6798 -> 7273 (+475) | 0 | 0 | 95.6 -> 110.92 (+15.32) | 0 | 1 | 0 | 3 | 26 -> 23 (-3) | 3 | 0 | 669 -> 1069 (+400) |
| sour-taste | 0 | 0 | 0 | 37.5 | 0 | True | 0 | 1106 | 688 | 3092 | 5 | 0 | 31.18 -> 35.93 (+4.75) | 2 | 0 | 0 | 5 | 9 | 0 | 0 | 502 |
| furochromone | 7 -> 8 (+1) | 6 -> 0 (-6) | 10 | 42.9 -> 43.2 (+0.3) | 0 | True | 0 | 1352 -> 2181 (+829) | 1004 -> 638 (-366) | 6091 -> 5454 (-637) | 0 | 0 | 54.18 -> 65.93 (+11.75) | 4 -> 2 (-2) | 0 | 0 | 0 | 27 -> 24 (-3) | 1 | 0 | 584 |
| ent-item6 | 6 -> 5 (-1) | 0 | 9 | 63.6 -> 54.2 (-9.4) | 0 | True | 0 | 2195 -> 2351 (+156) | 860 -> 732 (-128) | 5668 -> 5476 (-192) | 1 -> 0 (-1) | 0 | 49.84 -> 56.97 (+7.13) | 2 -> 0 (-2) | 0 | 0 | 2 | 23 -> 21 (-2) | 0 | 0 | 554 |

## Per pathway, bands style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 2 -> 3 (+1) | 4 -> 0 (-4) | 11 | 46.0 -> 53.8 (+7.8) | 0 | True | 1 | 1711 -> 3107 (+1396) | 1240 -> 938 (-302) | 4804 -> 5544 (+740) | 2 | 0 | 46.61 -> 68.06 (+21.45) | 4 | 0 | 0 | 3 | 6 | 0 | 0 | 534 -> 1405 (+871) |
| enterobactin | 7 | 0 | 11 | 43.8 | 0 | True | 0 | 2296 | 732 | 6332 | 0 | 1 | 68.06 -> 73.44 (+5.38) | 0 | 1 | 2 | 2 | 24 | 1 | 0 | 624 |
| lipid-a | 17 | 1 | 30 | 64.3 | 0 | True | 5 | 4145 | 2620 | 23630 | 4 | 1 | 215.76 -> 233.19 (+17.43) | 0 | 0 | 0 | 15 | 68 | 3 | 0 | 1268 |
| ceramide-sphingolipid | 7 | 3 | 16 | 55.6 | 0 | True | 0 | 2975 | 1168 | 7950 | 1 | 3 | 78.9 -> 105.46 (+26.56) | 0 | 0 | 0 | 7 | 19 | 0 | 0 | 934 |
| chlorophyll | 6 -> 5 (-1) | 9 -> 0 (-9) | 20 | 53.6 -> 66.8 (+13.2) | 0 | True | 0 | 3248 -> 6138 (+2890) | 1770 -> 1312 (-458) | 8707 -> 7979 (-728) | 1 | 0 | 58.91 -> 102.04 (+43.13) | 0 | 0 | 0 | 7 | 15 -> 14 (-1) | 0 | 0 | 902 -> 399 (-503) |
| coenzyme-a | 18 | 0 | 11 | 45.0 | 0 | True | 0 | 2901 | 796 | 8542 | 0 | 0 | 114.28 -> 118.78 (+4.5) | 0 | 1 | 0 | 3 | 24 | 3 | 0 | 1327 |
| sour-taste | 0 | 0 | 0 | 37.5 | 0 | True | 0 | 1106 | 688 | 3092 | 5 | 0 | 31.18 -> 35.93 (+4.75) | 2 | 0 | 0 | 5 | 9 | 0 | 0 | 502 |
| furochromone | 7 -> 8 (+1) | 6 -> 0 (-6) | 10 | 42.9 -> 52.1 (+9.2) | 0 | True | 0 | 1352 -> 2381 (+1029) | 1004 -> 616 (-388) | 6091 -> 5454 (-637) | 0 | 0 | 54.18 -> 78.72 (+24.54) | 4 -> 2 (-2) | 0 | 0 | 0 | 27 -> 24 (-3) | 1 | 0 | 584 |
| ent-item6 | 5 | 0 | 9 | 54.2 | 0 | True | 0 | 2351 | 732 | 5476 | 0 | 0 | 51.55 -> 56.97 (+5.42) | 0 | 0 | 0 | 2 | 21 | 0 | 0 | 554 |

## Per pathway, cell style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 | 0 | True | 1 | 2929 | 1164 | 5720 | 2 | 0 | 38.14 -> 47.81 (+9.67) | 4 | 0 | 0 | 3 | 5 | 0 | 0 | 1120 |
| enterobactin | 7 | 0 | 11 | 52.7 | 0 | True | 0 | 2140 | 860 | 6547 | 1 | 1 | 63.09 -> 71.36 (+8.27) | 2 | 1 | 2 | 2 | 23 | 1 | 0 | 644 |
| lipid-a | 27 | 1 | 30 | 69.2 | 0 | True | 5 | 3989 | 3668 | 29440 | 4 | 1 | 264.88 -> 280.8 (+15.92) | 2 | 0 | 0 | 15 | 68 | 4 | 0 | 2069 |
| ceramide-sphingolipid | 7 | 3 | 16 | 63.6 | 0 | True | 0 | 4260 | 878 | 9144 | 1 | 3 | 135.79 -> 164.15 (+28.36) | 1 | 0 | 0 | 7 | 20 | 0 | 0 | 2252 |
| chlorophyll | 5 | 0 | 20 | 64.6 | 0 | True | 0 | 6310 | 1156 | 7849 | 1 | 0 | 118.5 -> 126.96 (+8.46) | 2 | 0 | 0 | 7 | 14 | 0 | 0 | 389 |
| coenzyme-a | 20 | 0 | 11 | 54.3 | 0 | True | 0 | 2745 | 924 | 9257 | 0 | 1 | 113.71 -> 122.14 (+8.43) | 2 | 1 | 0 | 3 | 28 | 2 | 0 | 1286 |
| sour-taste | 1 | 0 | 0 | 28.0 | 0 | True | 0 | 928 | 862 | 3882 | 6 | 0 | 42.26 -> 46.06 (+3.8) | 2 | 0 | 0 | 5 | 11 | 0 | 0 | 492 |
| furochromone | 8 | 0 | 10 | 43.2 | 0 | True | 0 | 2181 | 638 | 5454 | 0 | 0 | 60.61 -> 65.93 (+5.32) | 2 | 0 | 0 | 0 | 24 | 1 | 0 | 584 |
| ent-item6 | 6 | 0 | 9 | 63.6 | 0 | True | 0 | 2195 | 860 | 5668 | 1 | 0 | 49.84 -> 58.2 (+8.36) | 2 | 0 | 0 | 2 | 23 | 0 | 0 | 554 |

## Per pathway, spine style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 7 | 4 | 11 | 32.5 | 1 | True | 1 | 1581 | 844 | 5111 | 5 | 0 | 95.72 -> 124.47 (+28.75) | 0 | 0 | 0 | 3 | 11 | 0 | 0 | 545 |
| enterobactin | 13 | 0 | 11 | 46.2 | 0 | True | 0 | 2442 | 780 | 6424 | 0 | 1 | 84.9 -> 91.27 (+6.37) | 0 | 1 | 2 | 2 | 22 | 1 | 0 | 644 |
| lipid-a | 57 | 1 | 30 | 54.0 | 0 | True | 8 | 4143 | 1794 | 25921 | 7 | 4 | 347.34 -> 377.74 (+30.4) | 0 | 0 | 0 | 15 | 85 | 9 | 0 | 1613 |
| ceramide-sphingolipid | 27 | 8 | 16 | 31.1 | 0 | True | 0 | 1734 | 854 | 10400 | 1 | 1 | 152.8 -> 209.41 (+56.61) | 0 | 0 | 0 | 7 | 26 | 2 | 0 | 1497 |
| chlorophyll | 11 | 9 | 20 | 47.2 | 0 | True | 0 | 3131 | 1600 | 9522 | 1 | 0 | 81.29 -> 148.26 (+66.97) | 0 | 0 | 0 | 7 | 22 | 0 | 0 | 812 |
| coenzyme-a | 19 -> 13 (-6) | 5 -> 0 (-5) | 11 | 30.0 -> 46.7 (+16.7) | 0 | True | 0 | 1502 -> 2801 (+1299) | 836 -> 668 (-168) | 6798 -> 7273 (+475) | 0 | 0 | 95.6 -> 110.92 (+15.32) | 0 | 1 | 0 | 3 | 26 -> 23 (-3) | 3 | 0 | 669 -> 1069 (+400) |
| sour-taste | 11 | 0 | 0 | 33.3 | 0 | True | 2 | 556 | 824 | 2204 | 5 | 0 | 57.88 -> 69.21 (+11.33) | 8 | 0 | 0 | 5 | 13 | 2 | 0 | 265 |
| furochromone | 11 | 0 | 10 | 39.6 | 0 | True | 0 | 2251 | 688 | 5219 | 0 | 0 | 65.14 -> 70.1 (+4.96) | 2 | 0 | 0 | 0 | 20 | 1 | 0 | 604 |
| ent-item6 | 12 | 0 | 9 | 48.1 | 0 | True | 1 | 2531 | 624 | 5437 | 0 | 1 | 95.42 -> 101.98 (+6.56) | 0 | 0 | 0 | 2 | 18 | 1 | 0 | 574 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit ~40 MP: lipid-a_auto (x0.67), lipid-a_bands (x0.67), lipid-a_cell (x0.58), lipid-a_spine (x0.81), chlorophyll_auto (x0.77), chlorophyll_bands (x0.77), chlorophyll_cell (x0.82), chlorophyll_spine (x0.99)
