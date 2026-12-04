# compare vis26-2 -> vis26-3

trees: A=C:/t/vr-r2 B=C:/t/vr-r2 ; inputs: A=d1203 B=d1203

Cells: `value` if equal, else `A -> B (delta)`.

## Totals (auto style)
| metric | A -> B |
|---|---|
| crossings | 32 -> 30 (-2) |
| backward_products | 4 |
| products | 118 |
| pathways_auto | 9 |
| overlaps_n_of_36 | 1 |
| drawings | 36 |
| selfcheck_ok_n_of_36 | 36 |
| empty_cells_pct_mean | 57.1 |
| jargon_hits | 0 |
| labels_truncated | 0 |
| currency_on_main_row | 1 |
| currency_named_main | 0 |
| duplicate_names | 42 |

## Per pathway, auto style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 | 0 | True | 0 | 2292 | 910 | 3597 | 0 | 0 | 35.06 | 0 | 0 | 0 | 3 | 5 | 0 | 0 | 1100 |
| enterobactin | 4 | 0 | 11 | 58.2 | 0 | True | 0 | 2181 | 924 | 6176 | 0 | 0 | 57.17 | 0 | 0 | 0 | 2 | 22 | 1 | 0 | 769 |
| lipid-a | 12 | 1 | 30 | 63.3 | 0 | True | 0 | 3040 | 2834 | 19677 | 0 | 0 | 204.68 | 0 | 0 | 0 | 15 | 70 | 5 | 0 | 1102 |
| ceramide-sphingolipid | 2 | 3 | 16 | 56.1 | 0 | True | 0 | 2131 | 1152 | 5682 | 0 | 0 | 81.97 | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 684 |
| chlorophyll | 1 | 0 | 20 | 66.5 | 0 | True | 0 | 4267 | 1424 | 5544 | 0 | 0 | 42.24 | 0 | 0 | 0 | 6 | 18 | 0 | 0 | 379 |
| coenzyme-a | 3 | 0 | 11 | 45.5 | 0 | True | 0 | 2048 | 668 | 4592 | 0 | 0 | 57.43 | 0 | 1 | 0 | 3 | 17 | 0 | 0 | 694 |
| sour-taste | 2 -> 0 (-2) | 0 | 0 | 50.0 | 0 | True | 0 | 603 | 974 | 3223 -> 3208 (-15) | 0 | 0 | 47.9 -> 37.87 (-10.03) | 0 | 0 | 0 | 4 | 13 -> 14 (+1) | 1 | 0 | 619 -> 609 (-10) |
| furochromone | 5 | 0 | 10 | 57.5 | 0 | True | 0 | 1800 | 608 | 3238 | 0 | 0 | 37.33 | 0 | 0 | 0 | 0 | 19 | 1 | 0 | 384 |
| ent-item6 | 2 | 0 | 9 | 60.0 | 0 | True | 0 | 2113 | 852 | 5159 | 0 | 0 | 41.32 | 0 | 0 | 0 | 2 | 25 | 1 | 0 | 554 |

## Per pathway, bands style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.7 | 0 | True | 0 | 2292 | 910 | 3597 | 0 | 0 | 35.06 | 0 | 0 | 0 | 3 | 5 | 0 | 0 | 1100 |
| enterobactin | 6 | 0 | 11 | 55.0 | 0 | True | 0 | 1595 | 804 | 4757 | 0 | 0 | 57.51 | 0 | 0 | 0 | 2 | 26 | 1 | 0 | 480 |
| lipid-a | 12 | 1 | 30 | 63.3 | 0 | True | 0 | 3040 | 2834 | 19677 | 0 | 0 | 204.68 | 0 | 0 | 0 | 15 | 70 | 5 | 0 | 1102 |
| ceramide-sphingolipid | 2 | 3 | 16 | 56.1 | 0 | True | 0 | 2131 | 1152 | 5682 | 0 | 0 | 81.97 | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 684 |
| chlorophyll | 1 | 0 | 20 | 66.5 | 0 | True | 0 | 4267 | 1424 | 5544 | 0 | 0 | 42.24 | 0 | 0 | 0 | 6 | 18 | 0 | 0 | 379 |
| coenzyme-a | 10 | 0 | 11 | 50.0 | 0 | True | 0 | 2276 | 780 | 7408 | 0 | 0 | 85.52 | 0 | 1 | 0 | 3 | 37 | 3 | 0 | 1197 |
| sour-taste | 2 -> 0 (-2) | 0 | 0 | 50.0 | 0 | True | 0 | 603 | 974 | 3223 -> 3208 (-15) | 0 | 0 | 47.9 -> 37.87 (-10.03) | 0 | 0 | 0 | 4 | 13 -> 14 (+1) | 1 | 0 | 619 -> 609 (-10) |
| furochromone | 5 | 0 | 10 | 57.5 | 0 | True | 0 | 1800 | 608 | 3238 | 0 | 0 | 37.33 | 0 | 0 | 0 | 0 | 19 | 1 | 0 | 384 |
| ent-item6 | 4 | 0 | 9 | 47.2 | 0 | True | 0 | 1730 | 732 | 4262 | 0 | 0 | 48.24 | 0 | 0 | 0 | 2 | 27 | 0 | 0 | 659 |

## Per pathway, cell style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 11 | 56.0 | 0 | True | 0 | 2870 | 870 | 5046 | 0 | 0 | 45.19 | 0 | 0 | 0 | 3 | 7 | 0 | 0 | 1230 |
| enterobactin | 4 | 0 | 11 | 58.2 | 0 | True | 0 | 2181 | 924 | 6176 | 0 | 0 | 57.17 | 0 | 0 | 0 | 2 | 22 | 1 | 0 | 769 |
| lipid-a | 12 | 1 | 30 | 67.8 | 0 | True | 0 | 3845 | 3964 | 30558 | 0 | 0 | 235.39 | 0 | 0 | 0 | 15 | 74 | 3 | 0 | 2229 |
| ceramide-sphingolipid | 4 | 3 | 16 | 54.3 | 0 | True | 0 | 4080 | 854 | 8743 | 0 | 0 | 142.82 | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 2123 |
| chlorophyll | 2 | 0 | 20 | 69.1 | 0 | True | 0 | 6031 | 1236 | 7499 | 0 | 0 | 99.81 | 0 | 0 | 0 | 6 | 15 | 0 | 0 | 419 |
| coenzyme-a | 10 | 0 | 11 | 52.9 | 0 | True | 0 | 2619 | 900 | 8962 | 0 | 0 | 89.31 | 0 | 1 | 0 | 3 | 37 | 3 | 0 | 1327 |
| sour-taste | 5 | 0 | 0 | 23.8 | 0 | True | 0 | 545 | 1252 | 5629 | 0 | 0 | 71.23 | 0 | 0 | 0 | 4 | 17 | 1 | 0 | 722 |
| furochromone | 6 | 0 | 10 | 59.1 | 0 | True | 0 | 2055 | 706 | 4203 | 0 | 0 | 45.92 | 0 | 0 | 0 | 0 | 20 | 1 | 0 | 534 |
| ent-item6 | 2 | 0 | 9 | 60.0 | 0 | True | 0 | 2113 | 852 | 5159 | 0 | 0 | 41.32 | 0 | 0 | 0 | 2 | 25 | 1 | 0 | 554 |

## Per pathway, spine style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 5 | 0 | 11 | 40.0 | 1 | True | 0 | 1280 | 844 | 4609 | 3 | 0 | 91.22 | 0 | 0 | 0 | 3 | 16 | 1 | 0 | 1239 |
| enterobactin | 9 | 0 | 11 | 51.1 | 0 | True | 0 | 1774 | 868 | 5398 | 0 | 0 | 75.91 | 0 | 0 | 0 | 2 | 28 | 2 | 0 | 714 |
| lipid-a | 27 | 1 | 30 | 50.0 | 0 | True | 3 | 3030 | 1962 | 22467 | 0 | 2 | 360.43 | 0 | 0 | 0 | 15 | 108 | 9 | 0 | 1112 |
| ceramide-sphingolipid | 2 | 1 | 16 | 20.0 | 0 | True | 0 | 1260 | 878 | 9133 | 0 | 0 | 105.27 | 0 | 0 | 0 | 7 | 34 | 0 | 0 | 1829 |
| chlorophyll | 4 | 0 | 20 | 61.4 | 0 | True | 0 | 4265 | 1102 | 6362 | 0 | 0 | 125.96 | 0 | 0 | 0 | 6 | 28 | 0 | 0 | 376 |
| coenzyme-a | 3 | 0 | 11 | 45.5 | 0 | True | 0 | 2048 | 668 | 4592 | 0 | 0 | 57.43 | 0 | 1 | 0 | 3 | 17 | 0 | 0 | 694 |
| sour-taste | 3 -> 1 (-2) | 0 | 0 | 33.3 | 0 | True | 0 | 497 | 800 | 2072 -> 3096 (+1024) | 0 -> 1 (+1) | 0 | 54.43 -> 65.47 (+11.04) | 0 | 0 | 0 | 4 | 17 -> 24 (+7) | 0 -> 1 (+1) | 0 | 620 -> 637 (+17) |
| furochromone | 8 | 0 | 10 | 47.2 | 0 | True | 0 | 1691 | 688 | 3621 | 0 | 0 | 45.96 | 0 | 0 | 0 | 0 | 24 | 1 | 0 | 414 |
| ent-item6 | 3 | 0 | 9 | 45.0 | 0 | True | 1 | 1867 | 610 | 4079 | 0 | 0 | 65.26 | 0 | 0 | 0 | 2 | 19 | 0 | 0 | 539 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit ~40 MP: lipid-a_auto (x0.76), lipid-a_bands (x0.76), lipid-a_cell (x0.57), lipid-a_spine (x0.91), chlorophyll_auto (x0.90), chlorophyll_bands (x0.90), chlorophyll_cell (x0.81)
