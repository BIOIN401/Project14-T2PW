# compare base1203 -> vis25-1

trees: A=C:/t/vis-m-base B=C:/t/vr-r1 ; inputs: A=d1203 B=d1203

Cells: `value` if equal, else `A -> B (delta)`.

## Totals (auto style)
| metric | A -> B |
|---|---|
| crossings | 70 -> 73 (+3) |
| backward_products | 24 |
| products | 118 |
| pathways_auto | 9 |
| overlaps_n_of_36 | 1 |
| drawings | 36 |
| selfcheck_ok_n_of_36 | 36 |
| empty_cells_pct_mean | 50.8 -> 53.2 (+2.4) |
| jargon_hits | 14 -> 0 (-14) |
| labels_truncated | 6 |
| currency_on_main_row | 2 |
| currency_named_main | 2 |
| duplicate_names | 44 |

## Per pathway, auto style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 -> 56.0 (-0.7) | 0 | True | 1 | 2929 -> 2951 (+22) | 1164 -> 870 (-294) | 5720 -> 5232 (-488) | 2 -> 1 (-1) | 0 | 38.14 -> 41.36 (+3.22) | 4 -> 0 (-4) | 0 | 0 | 3 | 5 -> 7 (+2) | 0 | 0 | 1120 -> 1310 (+190) |
| enterobactin | 7 | 0 | 11 | 52.7 | 0 | True | 0 | 2140 | 860 -> 836 (-24) | 6547 -> 6381 (-166) | 1 -> 0 (-1) | 1 -> 2 (+1) | 63.09 -> 62.36 (-0.73) | 2 -> 0 (-2) | 1 | 2 | 2 | 23 | 1 | 0 | 644 |
| lipid-a | 17 | 1 | 30 | 64.3 | 0 | True | 5 | 4145 | 2620 | 23630 | 4 -> 1 (-3) | 1 | 215.76 -> 212.76 (-3) | 0 | 0 | 0 | 15 | 68 | 3 | 0 | 1268 |
| ceramide-sphingolipid | 7 | 3 | 16 | 55.6 | 0 | True | 0 | 2975 | 1168 -> 1152 (-16) | 7950 -> 7940 (-10) | 1 | 3 | 78.9 -> 79.18 (+0.28) | 0 | 0 | 0 | 7 | 19 | 0 | 0 | 934 |
| chlorophyll | 6 | 9 | 20 | 53.6 | 0 | True | 0 | 3248 | 1770 | 8707 | 1 | 0 | 58.91 | 0 | 0 | 0 | 7 | 15 | 0 | 0 | 902 |
| coenzyme-a | 19 | 5 | 11 | 30.0 | 0 | True | 0 | 1502 | 836 | 6798 | 0 | 0 | 95.6 | 0 | 1 | 0 | 3 | 26 | 3 | 0 | 669 |
| sour-taste | 0 -> 3 (+3) | 0 | 0 | 37.5 -> 60.0 (+22.5) | 0 | True | 0 | 1106 -> 626 (-480) | 688 -> 902 (+214) | 3092 -> 3753 (+661) | 5 -> 0 (-5) | 0 | 31.18 -> 44.3 (+13.12) | 2 -> 0 (-2) | 0 | 0 | 5 | 9 -> 17 (+8) | 0 -> 2 (+2) | 0 | 502 -> 537 (+35) |
| furochromone | 7 | 6 | 10 | 42.9 | 0 | True | 0 | 1352 | 1004 | 6091 | 0 | 0 | 54.18 | 4 -> 0 (-4) | 0 | 0 | 0 | 27 | 1 | 0 | 584 |
| ent-item6 | 6 | 0 | 9 | 63.6 | 0 | True | 0 | 2195 | 860 -> 836 (-24) | 5668 -> 5488 (-180) | 1 -> 0 (-1) | 0 | 49.84 -> 49.28 (-0.56) | 2 -> 0 (-2) | 0 | 0 | 2 | 23 | 0 | 0 | 554 -> 544 (-10) |

## Per pathway, bands style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 2 -> 4 (+2) | 4 | 11 | 46.0 -> 54.0 (+8) | 0 | True | 1 | 1711 | 1240 -> 1212 (-28) | 4804 -> 4790 (-14) | 2 -> 1 (-1) | 0 | 46.61 -> 42.08 (-4.53) | 4 -> 0 (-4) | 0 | 0 | 3 | 6 -> 7 (+1) | 0 | 0 | 534 -> 905 (+371) |
| enterobactin | 7 | 0 | 11 | 43.8 -> 47.9 (+4.1) | 0 | True | 0 | 2296 | 732 -> 716 (-16) | 6332 -> 6246 (-86) | 0 | 1 -> 2 (+1) | 68.06 -> 68.59 (+0.53) | 0 | 1 | 2 | 2 | 24 | 1 | 0 | 624 -> 634 (+10) |
| lipid-a | 17 | 1 | 30 | 64.3 | 0 | True | 5 | 4145 | 2620 | 23630 | 4 -> 1 (-3) | 1 | 215.76 -> 212.76 (-3) | 0 | 0 | 0 | 15 | 68 | 3 | 0 | 1268 |
| ceramide-sphingolipid | 7 | 3 | 16 | 55.6 | 0 | True | 0 | 2975 | 1168 -> 1152 (-16) | 7950 -> 7940 (-10) | 1 | 3 | 78.9 -> 79.18 (+0.28) | 0 | 0 | 0 | 7 | 19 | 0 | 0 | 934 |
| chlorophyll | 6 | 9 | 20 | 53.6 | 0 | True | 0 | 3248 | 1770 | 8707 | 1 | 0 | 58.91 | 0 | 0 | 0 | 7 | 15 | 0 | 0 | 902 |
| coenzyme-a | 18 -> 21 (+3) | 0 -> 5 (+5) | 11 | 45.0 -> 40.7 (-4.3) | 0 | True | 0 | 2901 -> 1632 (-1269) | 796 -> 1040 (+244) | 8542 -> 8873 (+331) | 0 | 0 | 114.28 -> 114.25 (-0.03) | 0 | 1 | 0 | 3 | 24 -> 26 (+2) | 3 | 0 | 1327 -> 1307 (-20) |
| sour-taste | 0 -> 3 (+3) | 0 | 0 | 37.5 -> 60.0 (+22.5) | 0 | True | 0 | 1106 -> 626 (-480) | 688 -> 902 (+214) | 3092 -> 3753 (+661) | 5 -> 0 (-5) | 0 | 31.18 -> 44.3 (+13.12) | 2 -> 0 (-2) | 0 | 0 | 5 | 9 -> 17 (+8) | 0 -> 2 (+2) | 0 | 502 -> 537 (+35) |
| furochromone | 7 | 6 | 10 | 42.9 | 0 | True | 0 | 1352 | 1004 | 6091 | 0 | 0 | 54.18 | 4 -> 0 (-4) | 0 | 0 | 0 | 27 | 1 | 0 | 584 |
| ent-item6 | 5 | 0 | 9 | 54.2 -> 56.2 (+2) | 0 | True | 0 | 2351 | 732 -> 716 (-16) | 5476 -> 5446 (-30) | 0 | 0 | 51.55 -> 52.19 (+0.64) | 0 | 0 | 0 | 2 | 21 | 0 | 0 | 554 |

## Per pathway, cell style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 -> 56.0 (-0.7) | 0 | True | 1 | 2929 -> 2951 (+22) | 1164 -> 870 (-294) | 5720 -> 5232 (-488) | 2 -> 1 (-1) | 0 | 38.14 -> 41.36 (+3.22) | 4 -> 0 (-4) | 0 | 0 | 3 | 5 -> 7 (+2) | 0 | 0 | 1120 -> 1310 (+190) |
| enterobactin | 7 | 0 | 11 | 52.7 | 0 | True | 0 | 2140 | 860 -> 836 (-24) | 6547 -> 6381 (-166) | 1 -> 0 (-1) | 1 -> 2 (+1) | 63.09 -> 62.36 (-0.73) | 2 -> 0 (-2) | 1 | 2 | 2 | 23 | 1 | 0 | 644 |
| lipid-a | 27 | 1 | 30 | 69.2 | 0 | True | 5 | 3989 | 3668 | 29440 | 4 -> 1 (-3) | 1 | 264.88 -> 261.88 (-3) | 2 -> 0 (-2) | 0 | 0 | 15 | 68 | 4 | 0 | 2069 |
| ceramide-sphingolipid | 7 | 3 | 16 | 63.6 -> 66.4 (+2.8) | 0 | True | 0 | 4260 | 878 -> 854 (-24) | 9144 -> 9184 (+40) | 1 | 3 | 135.79 -> 140.07 (+4.28) | 1 -> 0 (-1) | 0 | 0 | 7 | 20 | 0 | 0 | 2252 |
| chlorophyll | 5 | 0 | 20 | 64.6 | 0 | True | 0 | 6310 | 1156 | 7849 | 1 | 0 | 118.5 | 2 -> 0 (-2) | 0 | 0 | 7 | 14 | 0 | 0 | 389 |
| coenzyme-a | 20 -> 22 (+2) | 0 | 11 | 54.3 -> 52.9 (-1.4) | 0 | True | 0 | 2745 | 924 -> 900 (-24) | 9257 -> 9147 (-110) | 0 | 1 | 113.71 -> 120.29 (+6.58) | 2 -> 0 (-2) | 1 | 0 | 3 | 28 | 2 | 0 | 1286 -> 1276 (-10) |
| sour-taste | 1 -> 10 (+9) | 0 | 0 | 28.0 -> 14.3 (-13.7) | 0 | True | 0 | 928 -> 572 (-356) | 862 -> 1316 (+454) | 3882 -> 6754 (+2872) | 6 -> 1 (-5) | 0 | 42.26 -> 110.31 (+68.05) | 2 -> 0 (-2) | 0 | 0 | 5 | 11 -> 15 (+4) | 0 -> 3 (+3) | 0 | 492 -> 760 (+268) |
| furochromone | 8 | 0 | 10 | 43.2 -> 37.5 (-5.7) | 0 | True | 0 | 2181 -> 2225 (+44) | 638 -> 714 (+76) | 5454 -> 5484 (+30) | 0 | 0 | 60.61 -> 57.67 (-2.94) | 2 -> 0 (-2) | 0 | 0 | 0 | 24 | 1 | 0 | 584 -> 574 (-10) |
| ent-item6 | 6 | 0 | 9 | 63.6 | 0 | True | 0 | 2195 | 860 -> 836 (-24) | 5668 -> 5488 (-180) | 1 -> 0 (-1) | 0 | 49.84 -> 49.28 (-0.56) | 2 -> 0 (-2) | 0 | 0 | 2 | 23 | 0 | 0 | 554 -> 544 (-10) |

## Per pathway, spine style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 7 | 4 | 11 | 32.5 | 1 | True | 1 | 1581 | 844 -> 820 (-24) | 5111 | 5 -> 4 (-1) | 0 | 95.72 -> 94.72 (-1) | 0 | 0 | 0 | 3 | 11 | 0 | 0 | 545 |
| enterobactin | 13 | 0 | 11 | 46.2 | 0 | True | 0 | 2442 | 780 | 6424 | 0 | 1 | 84.9 | 0 | 1 | 2 | 2 | 22 | 1 | 0 | 644 |
| lipid-a | 57 | 1 | 30 | 54.0 | 0 | True | 8 | 4143 | 1794 | 25921 | 7 | 4 | 347.34 | 0 | 0 | 0 | 15 | 85 | 9 | 0 | 1613 |
| ceramide-sphingolipid | 27 | 8 | 16 | 31.1 | 0 | True | 0 | 1734 | 854 | 10400 | 1 | 1 | 152.8 | 0 | 0 | 0 | 7 | 26 | 2 | 0 | 1497 |
| chlorophyll | 11 | 9 | 20 | 47.2 | 0 | True | 0 | 3131 | 1600 | 9522 | 1 | 0 | 81.29 | 0 | 0 | 0 | 7 | 22 | 0 | 0 | 812 |
| coenzyme-a | 19 | 5 | 11 | 30.0 | 0 | True | 0 | 1502 | 836 | 6798 | 0 | 0 | 95.6 | 0 | 1 | 0 | 3 | 26 | 3 | 0 | 669 |
| sour-taste | 11 | 0 | 0 | 33.3 -> 16.7 (-16.6) | 0 | True | 2 -> 0 (-2) | 556 -> 541 (-15) | 824 -> 776 (-48) | 2204 -> 2156 (-48) | 5 -> 3 (-2) | 0 | 57.88 -> 55.53 (-2.35) | 8 -> 0 (-8) | 0 | 0 | 5 | 13 | 2 | 0 | 265 |
| furochromone | 11 | 0 | 10 | 39.6 | 0 | True | 0 | 2251 | 688 | 5219 | 0 | 0 | 65.14 | 2 -> 0 (-2) | 0 | 0 | 0 | 20 | 1 | 0 | 604 |
| ent-item6 | 12 | 0 | 9 | 48.1 | 0 | True | 1 | 2531 | 624 | 5437 | 0 | 1 | 95.42 | 0 | 0 | 0 | 2 | 18 | 1 | 0 | 574 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit ~40 MP: lipid-a_auto (x0.67), lipid-a_bands (x0.67), lipid-a_cell (x0.58), lipid-a_spine (x0.81), chlorophyll_auto (x0.92), chlorophyll_bands (x0.92), chlorophyll_cell (x0.82), chlorophyll_spine (x0.99)
