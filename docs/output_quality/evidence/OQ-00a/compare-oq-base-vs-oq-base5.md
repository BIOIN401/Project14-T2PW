# Kit comparison: A=oq-base -> B=oq-base5

oq-base: tree: C:/t/oq/OQ-00a | sha: 2ab0f09a24086f44aed56ac2b9c0354135afc8bb
oq-base5: tree: C:/t/oq/OQ-00a | sha: 12155915fe006682ae4556e103cce2beb8643ed6

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | differs | 58 -> 57 | 8 -> 8 | 1 | 0 |
| biotin | differs | 9 -> 9 | 18 -> 18 | 1 | 1 |
| irinotecan | differs | 41 -> 39 | 14 -> 14 | 2 | 0 |
| urea_cycle | differs | 21 -> 19 | 22 -> 20 | 10 | 6 |

## artemisinin

Counts per check that moved: invariants:place_label error 1 -> 0

Only in A (gone in B) (1):
- [error] invariants:place_label: state 'glandular trichome state': place 'glandular trichomes' is not stated in the data, not database-backed and not marked as a default


## biotin

Counts per check that moved: none

Only in A (gone in B) (1):
- [error] names: compound row 5: displayed name 'glycogen' is not the paper's name 'biotin' and not a name or synonym of its mapped record ('Biotin', 'Coenzyme R', 'D-Biotin', 'Vitamin H')

Only in B (new) (1):
- [error] names: compound row 5: displayed name 'glycogen' is a database name, not the paper's name 'biotin', and not a name or synonym its mapped record carries ('Biotin', 'Coenzyme R', 'D-Biotin', 'Vitamin H')


## irinotecan

Counts per check that moved: invariants:place_gap error 2 -> 0

Only in A (gone in B) (2):
- [error] invariants:place_gap: molecule irinotecan (CPT-11): used in 'liver' but made only in 'bile' and 'gut lumen', and no transport brings it
- [error] invariants:place_gap: sbml molecule irinotecan (CPT-11): used in 'blood' but made only in 'bile' and 'gut lumen', and no transport brings it


## urea_cycle

Counts per check that moved: invariants:near_duplicate_names warning 2 -> 0; invariants:place_label error 1 -> 0; model_vs_drawing error 0 -> 2; names error 7 -> 4

Only in A (gone in B) (10):
- [warning] invariants:near_duplicate_names: entities: 'Adenosine diphosphate' and 'Adenosine triphosphate' differ by one or two letters: one molecule written two ways?
- [warning] invariants:near_duplicate_names: sbml species: 'Adenosine diphosphate' and 'Adenosine triphosphate' differ by one or two letters: one molecule written two ways?
- [error] invariants:place_label: state 'liver tissue': place 'liver' is not stated in the data, not database-backed and not marked as a default
- [error] names: compound row 1: displayed name 'Hydrogen carbonate' is not the paper's name 'bicarbonate' and not a name or synonym of its mapped record ('bicarbonate')
- [error] names: compound row 12: displayed name 'Adenosine diphosphate' is not the paper's name 'ADP' and not a name or synonym of its mapped record ("Adenosine 5'-diphosphate", 'ADP')
- [error] names: compound row 2: displayed name 'Adenosine triphosphate' is not the paper's name 'ATP' and not a name or synonym of its mapped record ("Adenosine 5'-triphosphate", 'ATP')
- [error] names: compound row 25: displayed name 'Argininosuccinic acid' is not the paper's name 'argininosuccinate' and not a name or synonym of its mapped record ('ASA', 'argininosuccinate')
- [error] names: compound row 26: displayed name 'Water' is not the paper's name 'H2O' and not a name or synonym of its mapped record ('H2O')
- [error] names: compound row 7: displayed name 'Fumaric acid' is not the paper's name 'fumarate' and not a name or synonym of its mapped record ('Fumarat', 'fumarate')
- [error] names: compound row 9: displayed name 'N-Acetyl-L-glutamic acid' is not the paper's name 'N-acetylglutamate' and not a name or synonym of its mapped record ('N-acetylglutamate', 'NAcGlu')

Only in B (new) (6):
- [error] model_vs_drawing: reaction #11 'CPS1 reaction': activator 'SIRT5 complex' is stated on the step but is in no drawn step, no regulation link and no named not-drawn list
- [error] model_vs_drawing: reaction #15 'ARG1 reaction': inhibitor 'galectin-12 complex' is stated on the step but is in no drawn step, no regulation link and no named not-drawn list
- [error] names: compound row 1: displayed name 'Hydrogen carbonate' is a database name, not the paper's name 'bicarbonate', and not a name or synonym its mapped record carries ('Bicarbonate', 'bicarbonate')
- [error] names: compound row 25: displayed name 'Argininosuccinic acid' is a database name, not the paper's name 'argininosuccinate', and not a name or synonym its mapped record carries ('ASA', 'argininosuccinate')
- [error] names: compound row 7: displayed name 'Fumaric acid' is a database name, not the paper's name 'fumarate', and not a name or synonym its mapped record carries ('Fumarat', 'fumarate')
- [error] names: compound row 9: displayed name 'N-Acetyl-L-glutamic acid' is a database name, not the paper's name 'N-acetylglutamate', and not a name or synonym its mapped record carries ('N-acetylglutamate', 'NAcGlu')


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.81), urea_cycle_bands (x0.87), urea_cycle_cell (x0.81)

sha256 of every checks.json, A then B:
- oq-base artemisinin 44aa077bcac0218e1564583ee04bee276f2d3c508ba9dd9ae746bd03cb44b414
- oq-base5 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base biotin 02ed27fe1a47125430fb9e8a15618db09222f2aa8d312d5f74c0fa34c8361b9a
- oq-base5 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base irinotecan d57fbbeda29f34abc8f88515855682e041bd9acadee23f2190902e43a19110e4
- oq-base5 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base urea_cycle ce97c05b9a841352ec7af4a6f8c5764b324e62abfeaf5730a8a93416d060ab1b
- oq-base5 urea_cycle cb5c7194a230c5e05085fc9392725894e7f84d0fa42889a9cecc3ce2a3eb665d
