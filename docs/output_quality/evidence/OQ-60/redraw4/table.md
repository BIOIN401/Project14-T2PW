# compare oq60-rbase3 -> oq60-rhead3

trees: A=C:/t/oq/int B=C:/t/oq/OQ-60 ; inputs: A=d1203 B=d1203

Cells: `value` if equal, else `A -> B (delta)`.

## Totals (auto style)
| metric | A -> B |
|---|---|
| crossings | 40 |
| backward_products | 5 |
| products | 118 |
| pathways_auto | 9 |
| overlaps_n_of_36 | 0 |
| drawings | 36 |
| selfcheck_ok_n_of_36 | 36 |
| empty_cells_pct_mean | 54.5 |
| jargon_hits | 0 |
| labels_truncated | 0 |
| currency_on_main_row | 1 |
| currency_named_main | 0 |
| duplicate_names | 42 |

## Per pathway, auto style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 0 | 1 | 11 | 58.3 | 0 | True | 0 | 2355 | 910 | 2542 | 0 | 0 | 28.81 | 0 | 0 | 0 | 3 | 4 | 0 | 0 | 227 |
| enterobactin | 11 | 0 | 11 | 61.1 | 0 | True | 0 | 1628 | 1116 | 7502 | 1 | 0 | 88.61 | 0 | 0 | 0 | 2 | 50 | 0 | 0 | 672 |
| lipid-a | 14 | 1 | 30 | 63.3 | 0 | True | 0 | 3142 | 2920 | 22378 | 0 | 0 | 231.09 | 0 | 0 | 0 | 15 | 82 | 4 | 0 | 1328 |
| ceramide-sphingolipid | 2 | 3 | 16 | 56.1 | 0 | True | 0 | 2131 | 1152 | 5682 | 0 | 0 | 81.97 | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 684 |
| chlorophyll | 1 | 0 | 20 | 48.3 | 0 | True | 0 | 2332 | 1922 | 8183 | 0 | 0 | 45.7 | 0 | 0 | 0 | 6 | 21 | 0 | 0 | 2737 |
| coenzyme-a | 3 | 0 | 11 | 43.2 | 0 | True | 0 | 2051 | 668 | 4876 | 0 | 0 | 58.77 | 0 | 1 | 0 | 3 | 20 | 0 | 0 | 694 |
| sour-taste | 0 | 0 | 0 | 50.0 | 0 | True | 0 | 603 | 974 | 3208 | 0 | 0 | 41.87 | 0 | 0 | 0 | 4 | 14 | 1 | 0 | 609 |
| furochromone | 5 | 0 | 10 | 57.5 | 0 | True | 0 | 1800 | 608 | 3238 | 0 | 0 | 41.33 | 0 | 0 | 0 | 0 | 19 | 1 | 0 | 384 |
| ent-item6 | 4 | 0 | 9 | 52.7 | 0 | True | 0 | 2113 | 996 | 6176 | 1 | 0 | 59.62 | 0 | 0 | 0 | 2 | 30 | 1 | 0 | 554 |

## Per pathway, bands style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 0 | 1 | 11 | 58.3 | 0 | True | 0 | 2355 | 910 | 2542 | 0 | 0 | 28.81 | 0 | 0 | 0 | 3 | 4 | 0 | 0 | 227 |
| enterobactin | 11 | 0 | 11 | 61.1 | 0 | True | 0 | 1628 | 1116 | 7502 | 1 | 0 | 88.61 | 0 | 0 | 0 | 2 | 50 | 0 | 0 | 672 |
| lipid-a | 14 | 1 | 30 | 63.3 | 0 | True | 0 | 3142 | 2920 | 22378 | 0 | 0 | 231.09 | 0 | 0 | 0 | 15 | 82 | 4 | 0 | 1328 |
| ceramide-sphingolipid | 2 | 3 | 16 | 56.1 | 0 | True | 0 | 2131 | 1152 | 5682 | 0 | 0 | 81.97 | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 684 |
| chlorophyll | 1 | 0 | 20 | 48.3 | 0 | True | 0 | 2332 | 1922 | 8183 | 0 | 0 | 45.7 | 0 | 0 | 0 | 6 | 21 | 0 | 0 | 2737 |
| coenzyme-a | 10 | 0 | 11 | 50.0 | 0 | True | 0 | 2276 | 780 | 7665 | 0 | 0 | 98.03 | 0 | 1 | 0 | 3 | 37 | 3 | 0 | 1197 |
| sour-taste | 0 | 0 | 0 | 50.0 | 0 | True | 0 | 603 | 974 | 3208 | 0 | 0 | 41.87 | 0 | 0 | 0 | 4 | 14 | 1 | 0 | 609 |
| furochromone | 5 | 0 | 10 | 57.5 | 0 | True | 0 | 1800 | 608 | 3238 | 0 | 0 | 41.33 | 0 | 0 | 0 | 0 | 19 | 1 | 0 | 384 |
| ent-item6 | 6 | 0 | 9 | 62.0 | 0 | True | 0 | 1806 | 876 | 5339 | 1 | 0 | 60.88 | 0 | 0 | 0 | 2 | 35 | 0 | 0 | 639 |

## Per pathway, cell style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 0 | 1 | 11 | 57.5 | 0 | True | 0 | 3004 | 870 | 3842 | 0 | 0 | 40.43 | 0 | 0 | 0 | 3 | 12 | 0 | 0 | 314 |
| enterobactin | 9 | 0 | 11 | 57.1 | 0 | True | 0 | 2181 | 1212 | 9038 | 1 | 0 | 95.79 | 0 | 0 | 0 | 2 | 49 | 2 | 0 | 769 |
| lipid-a | 19 | 1 | 30 | 68.1 | 0 | True | 0 | 3872 | 4050 | 31952 | 1 | 0 | 279.21 | 0 | 0 | 0 | 15 | 80 | 5 | 0 | 2319 |
| ceramide-sphingolipid | 4 | 3 | 16 | 54.3 | 0 | True | 0 | 4080 | 854 | 8743 | 0 | 0 | 142.82 | 0 | 0 | 0 | 7 | 21 | 0 | 0 | 2123 |
| chlorophyll | 2 | 0 | 20 | 69.1 | 0 | True | 0 | 6031 | 1236 | 7499 | 0 | 0 | 99.81 | 0 | 0 | 0 | 6 | 15 | 0 | 0 | 419 |
| coenzyme-a | 10 | 0 | 11 | 50.0 | 0 | True | 0 | 2619 | 900 | 9279 | 0 | 0 | 101.66 | 0 | 1 | 0 | 3 | 37 | 3 | 0 | 1327 |
| sour-taste | 0 | 0 | 0 | 19.0 | 0 | True | 0 | 545 | 1252 | 4549 | 0 | 0 | 49.59 | 0 | 0 | 0 | 4 | 17 | 1 | 0 | 732 |
| furochromone | 6 | 0 | 10 | 59.1 | 0 | True | 0 | 2055 | 706 | 4203 | 0 | 0 | 49.92 | 0 | 0 | 0 | 0 | 20 | 1 | 0 | 534 |
| ent-item6 | 4 | 0 | 9 | 52.7 | 0 | True | 0 | 2113 | 996 | 6176 | 1 | 0 | 59.62 | 0 | 0 | 0 | 2 | 30 | 1 | 0 | 554 |

## Per pathway, spine style
| pathway | crossings | backward_products | products | empty_cells_pct | node_overlaps | selfcheck_ok | labels_truncated | W | H | edge_length | edges_through_labels | arrow_pileups | layout_score | jargon_hits | currency_on_main_row | currency_named_main | duplicate_names | bends | near_parallel | grazes | longest_edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 0 | 1 | 11 | 40.5 | 0 | True | 0 | 1345 | 1078 | 4432 | 0 | 0 | 43.41 | 0 | 0 | 0 | 3 | 11 | 0 | 0 | 1439 |
| enterobactin | 17 | 0 | 11 | 41.7 | 0 | True | 0 | 1935 | 1126 | 9786 | 1 | 0 | 149.74 | 0 | 0 | 0 | 2 | 36 | 3 | 0 | 900 |
| lipid-a | 27 | 1 | 30 | 62.5 | 0 | True | 3 | 3481 | 3080 | 36735 | 3 | 2 | 530.22 | 0 | 0 | 0 | 15 | 119 | 15 | 0 | 1366 |
| ceramide-sphingolipid | 2 | 1 | 16 | 14.3 | 0 | True | 0 | 1276 | 956 | 9919 | 0 | 0 | 110.77 | 0 | 0 | 0 | 7 | 34 | 0 | 0 | 1749 |
| chlorophyll | 1 | 0 | 20 | 41.7 | 0 | True | 0 | 2307 | 1916 | 9931 | 0 | 0 | 113.53 | 0 | 0 | 0 | 6 | 26 | 0 | 0 | 2927 |
| coenzyme-a | 3 | 0 | 11 | 43.2 | 0 | True | 0 | 2051 | 668 | 4876 | 0 | 0 | 58.77 | 0 | 1 | 0 | 3 | 20 | 0 | 0 | 694 |
| sour-taste | 1 | 0 | 0 | 33.3 | 0 | True | 0 | 510 | 928 | 1844 | 0 | 0 | 44.29 | 0 | 0 | 0 | 4 | 10 | 0 | 0 | 387 |
| furochromone | 4 | 0 | 10 | 47.2 | 0 | True | 0 | 1707 | 616 | 4002 | 0 | 0 | 41.42 | 0 | 0 | 0 | 0 | 24 | 1 | 0 | 427 |
| ent-item6 | 5 | 0 | 9 | 50.0 | 0 | True | 1 | 1921 | 954 | 5922 | 1 | 0 | 78.34 | 0 | 0 | 0 | 2 | 26 | 0 | 0 | 717 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit ~40 MP: lipid-a_auto (x0.73), lipid-a_bands (x0.73), lipid-a_cell (x0.56), lipid-a_spine (x0.68), chlorophyll_cell (x0.81)
