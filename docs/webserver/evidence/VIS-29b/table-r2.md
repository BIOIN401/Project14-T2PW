# compare base1203 -> vis29b-3

trees: A=C:/t/vis-m-base B=C:/t/vr-r5b ; inputs: A=d1203 B=d1203

Cells: `value` if equal, else `A -> B (delta)`.

## Totals (auto style)
| metric | A -> B |
|---|---|
| crossings | 70 -> 67 (-3) |
| backward_products | 24 |
| products | 118 -> 117 (-1) |
| pathways_auto | 9 |
| overlaps_n_of_36 | 1 |
| drawings | 36 |
| selfcheck_ok_n_of_36 | 36 |
| empty_cells_pct_mean | 50.8 -> 50.5 (-0.3) |
| jargon_hits | 14 |
| labels_truncated | 6 -> 5 (-1) |
| currency_on_main_row | 2 |
| currency_named_main | 2 |
| duplicate_names | 44 |

## Per pathway, auto style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 | 0 | True | 1 | 2929 | 1164 | 5720 | 2 | 0 | 38.14 | 4 | 0 | 0 | 3 | 5 | 0 | 0 | 1120 |
| enterobactin | 7 | 0 | 11 | 52.7 | 0 | True | 0 | 2140 | 860 | 6547 | 1 | 1 | 63.09 | 2 | 1 | 2 | 2 | 23 | 1 | 0 | 644 |
| lipid-a | 17 -> 14 (-3) | 1 | 30 -> 29 (-1) | 64.3 -> 61.9 (-2.4) | 0 | True | 5 -> 4 (-1) | 4145 -> 4132 (-13) | 2620 -> 2464 (-156) | 23630 -> 22588 (-1042) | 4 -> 5 (+1) | 1 -> 2 (+1) | 215.76 -> 200.18 (-15.58) | 0 | 0 | 0 | 15 | 68 -> 63 (-5) | 3 | 0 | 1268 -> 1312 (+44) |
| ceramide-sphingolipid | 7 | 3 | 16 | 55.6 | 0 | True | 0 | 2975 | 1168 | 7950 | 1 | 3 | 78.9 | 0 | 0 | 0 | 7 | 19 | 0 | 0 | 934 |
| chlorophyll | 6 | 9 | 20 | 53.6 | 0 | True | 0 | 3248 | 1770 | 8707 | 1 | 0 | 58.91 | 0 | 0 | 0 | 7 | 15 | 0 | 0 | 902 |
| coenzyme-a | 19 | 5 | 11 | 30.0 | 0 | True | 0 | 1502 | 836 | 6798 | 0 | 0 | 95.6 | 0 | 1 | 0 | 3 | 26 | 3 | 0 | 669 |
| sour-taste | 0 | 0 | 0 | 37.5 | 0 | True | 0 | 1106 | 688 | 3092 | 5 | 0 | 31.18 | 2 | 0 | 0 | 5 | 9 | 0 | 0 | 502 |
| furochromone | 7 | 6 | 10 | 42.9 | 0 | True | 0 | 1352 | 1004 | 6091 | 0 | 0 | 54.18 | 4 | 0 | 0 | 0 | 27 | 1 | 0 | 584 |
| ent-item6 | 6 | 0 | 9 | 63.6 | 0 | True | 0 | 2195 | 860 | 5668 | 1 | 0 | 49.84 | 2 | 0 | 0 | 2 | 23 | 0 | 0 | 554 |

## Per pathway, bands style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 2 | 4 | 11 | 46.0 | 0 | True | 1 | 1711 | 1240 | 4804 | 2 | 0 | 46.61 | 4 | 0 | 0 | 3 | 6 | 0 | 0 | 534 |
| enterobactin | 7 | 0 | 11 | 43.8 | 0 | True | 0 | 2296 | 732 | 6332 | 0 | 1 | 68.06 | 0 | 1 | 2 | 2 | 24 | 1 | 0 | 624 |
| lipid-a | 17 -> 14 (-3) | 1 | 30 -> 29 (-1) | 64.3 -> 61.9 (-2.4) | 0 | True | 5 -> 4 (-1) | 4145 -> 4132 (-13) | 2620 -> 2464 (-156) | 23630 -> 22588 (-1042) | 4 -> 5 (+1) | 1 -> 2 (+1) | 215.76 -> 200.18 (-15.58) | 0 | 0 | 0 | 15 | 68 -> 63 (-5) | 3 | 0 | 1268 -> 1312 (+44) |
| ceramide-sphingolipid | 7 | 3 | 16 | 55.6 | 0 | True | 0 | 2975 | 1168 | 7950 | 1 | 3 | 78.9 | 0 | 0 | 0 | 7 | 19 | 0 | 0 | 934 |
| chlorophyll | 6 | 9 | 20 | 53.6 | 0 | True | 0 | 3248 | 1770 | 8707 | 1 | 0 | 58.91 | 0 | 0 | 0 | 7 | 15 | 0 | 0 | 902 |
| coenzyme-a | 18 | 0 | 11 | 45.0 | 0 | True | 0 | 2901 | 796 | 8542 | 0 | 0 | 114.28 | 0 | 1 | 0 | 3 | 24 | 3 | 0 | 1327 |
| sour-taste | 0 | 0 | 0 | 37.5 | 0 | True | 0 | 1106 | 688 | 3092 | 5 | 0 | 31.18 | 2 | 0 | 0 | 5 | 9 | 0 | 0 | 502 |
| furochromone | 7 | 6 | 10 | 42.9 | 0 | True | 0 | 1352 | 1004 | 6091 | 0 | 0 | 54.18 | 4 | 0 | 0 | 0 | 27 | 1 | 0 | 584 |
| ent-item6 | 5 | 0 | 9 | 54.2 | 0 | True | 0 | 2351 | 732 | 5476 | 0 | 0 | 51.55 | 0 | 0 | 0 | 2 | 21 | 0 | 0 | 554 |

## Per pathway, cell style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 | 0 | True | 1 | 2929 | 1164 | 5720 | 2 | 0 | 38.14 | 4 | 0 | 0 | 3 | 5 | 0 | 0 | 1120 |
| enterobactin | 7 | 0 | 11 | 52.7 | 0 | True | 0 | 2140 | 860 | 6547 | 1 | 1 | 63.09 | 2 | 1 | 2 | 2 | 23 | 1 | 0 | 644 |
| lipid-a | 27 -> 26 (-1) | 1 | 30 -> 29 (-1) | 69.2 | 0 | True | 5 -> 4 (-1) | 3989 -> 3976 (-13) | 3668 -> 3512 (-156) | 29440 -> 28328 (-1112) | 4 -> 5 (+1) | 1 -> 2 (+1) | 264.88 -> 255.16 (-9.72) | 2 | 0 | 0 | 15 | 68 -> 63 (-5) | 4 | 0 | 2069 |
| ceramide-sphingolipid | 7 | 3 | 16 | 63.6 | 0 | True | 0 | 4260 | 878 | 9144 | 1 | 3 | 135.79 | 1 | 0 | 0 | 7 | 20 | 0 | 0 | 2252 |
| chlorophyll | 5 | 0 | 20 | 64.6 | 0 | True | 0 | 6310 | 1156 | 7849 | 1 | 0 | 118.5 | 2 | 0 | 0 | 7 | 14 | 0 | 0 | 389 |
| coenzyme-a | 20 | 0 | 11 | 54.3 | 0 | True | 0 | 2745 | 924 | 9257 | 0 | 1 | 113.71 | 2 | 1 | 0 | 3 | 28 | 2 | 0 | 1286 |
| sour-taste | 1 | 0 | 0 | 28.0 | 0 | True | 0 | 928 | 862 | 3882 | 6 | 0 | 42.26 | 2 | 0 | 0 | 5 | 11 | 0 | 0 | 492 |
| furochromone | 8 | 0 | 10 | 43.2 | 0 | True | 0 | 2181 | 638 | 5454 | 0 | 0 | 60.61 | 2 | 0 | 0 | 0 | 24 | 1 | 0 | 584 |
| ent-item6 | 6 | 0 | 9 | 63.6 | 0 | True | 0 | 2195 | 860 | 5668 | 1 | 0 | 49.84 | 2 | 0 | 0 | 2 | 23 | 0 | 0 | 554 |

## Per pathway, spine style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 7 | 4 | 11 | 32.5 | 1 | True | 1 | 1581 | 844 | 5111 | 5 | 0 | 95.72 | 0 | 0 | 0 | 3 | 11 | 0 | 0 | 545 |
| enterobactin | 13 | 0 | 11 | 46.2 | 0 | True | 0 | 2442 | 780 | 6424 | 0 | 1 | 84.9 | 0 | 1 | 2 | 2 | 22 | 1 | 0 | 644 |
| lipid-a | 57 -> 51 (-6) | 1 | 30 -> 29 (-1) | 54.0 -> 55.6 (+1.6) | 0 | True | 8 -> 7 (-1) | 4143 -> 4130 (-13) | 1794 | 25921 -> 24564 (-1357) | 7 -> 8 (+1) | 4 -> 2 (-2) | 347.34 -> 323.13 (-24.21) | 0 | 0 | 0 | 15 | 85 -> 82 (-3) | 9 -> 8 (-1) | 0 | 1613 -> 1312 (-301) |
| ceramide-sphingolipid | 27 | 8 | 16 | 31.1 | 0 | True | 0 | 1734 | 854 | 10400 | 1 | 1 | 152.8 | 0 | 0 | 0 | 7 | 26 | 2 | 0 | 1497 |
| chlorophyll | 11 | 9 | 20 | 47.2 | 0 | True | 0 | 3131 | 1600 | 9522 | 1 | 0 | 81.29 | 0 | 0 | 0 | 7 | 22 | 0 | 0 | 812 |
| coenzyme-a | 19 | 5 | 11 | 30.0 | 0 | True | 0 | 1502 | 836 | 6798 | 0 | 0 | 95.6 | 0 | 1 | 0 | 3 | 26 | 3 | 0 | 669 |
| sour-taste | 11 | 0 | 0 | 33.3 | 0 | True | 2 | 556 | 824 | 2204 | 5 | 0 | 57.88 | 8 | 0 | 0 | 5 | 13 | 2 | 0 | 265 |
| furochromone | 11 | 0 | 10 | 39.6 | 0 | True | 0 | 2251 | 688 | 5219 | 0 | 0 | 65.14 | 2 | 0 | 0 | 0 | 20 | 1 | 0 | 604 |
| ent-item6 | 12 | 0 | 9 | 48.1 | 0 | True | 1 | 2531 | 624 | 5437 | 0 | 1 | 95.42 | 0 | 0 | 0 | 2 | 18 | 1 | 0 | 574 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit ~40 MP: lipid-a_auto (x0.67), lipid-a_bands (x0.67), lipid-a_cell (x0.58), lipid-a_spine (x0.81), chlorophyll_auto (x0.92), chlorophyll_bands (x0.92), chlorophyll_cell (x0.82), chlorophyll_spine (x0.99)
