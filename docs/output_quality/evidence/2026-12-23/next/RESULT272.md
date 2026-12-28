# Job 272 result (coder). Commit dd0381ab on slim/fetch-j272, from 975ddb73

## Cause
write_outputs draws first; out/overview.py:391 puts the chain picture before the map, then out/describe.py
write_description (old line 387) put the WHOLE description before the first '<div class="scroll">'.
Shown on the old pages: chain picture top 731 to 5039 px in a 1366 x 768 window, 0 of 12 on the first screen (measures.json).

## Change
out/describe.py only (+12 -3, 396 lines): text cut at "Branches and separate pieces" (else "Where it stops").
Head plus one line before the chain picture (the map when there is none), rest before </body>. tests/unit/test_j272.py new.

## Marks the coder can count
- Sentences of description.md on the page: 6340 sentences, 213 pages of 217 rows, each once, same order, 0 lost, 0 doubled (check.py).
  4 rows have no page and still have none. With the two sections cut out, each page equals the saved page byte for byte.
- pathway.svg, overview.svg, pathway.sbml, pathway.json against the saved rows: 0 changed. description.md old against new: 0 changed bytes.
- Full write_outputs on the 12 reading rows, old tree and new tree (full.py): every file equals the one the checks read.
- Chain picture top, new pages: 335 to 666 px; 12 of 12 inside the first screen (viewport 1342 x 676 inside the 768 window; sc_p_14 at 666 shows only its heading).
- Words before the first picture, 213 pages: old median 221 (62 to 2234), new median 85 (40 to 212).
- Unit tests: 728 passed, 0 surviving processes.

## Pages
The other 217 pictures were not redrawn: build.py copies j264/out/old and runs write_description of each tree on it
(old tree = git archive of 975ddb73 in j272/oldtree).
Read folder C:/t/slimfetch/j272read: r01..r12 each X and Y (first.png 1366 x 768, page_N.png = whole page in slices),
stop/s01..s12 = new side only, own order, scratch/ empty. Key: C:/t/slimfetch/j272/key.json. Made by shots.py.
The stop pages are the same images as one side of the r pages, so whoever reads both can match them:
use a separate reader for "Where does this pathway stop?", or ask it first.
The screenshots are in the dark theme (headless Edge follows the machine). Both sides alike.

## Not done
- No ERRORS.md row: the brief gives no number.
- slim/README.md line 25 still says the description is "on top of pathway.html"; not a file of this job.
- The two reading marks are not run.

## Fix after review (notes 1, 5, 6)
The line now reads "Branches and where it stops: see below the full map." (164 pages) or "Where it stops: see below the full map." (49),
"see below." with no map. check2.py on all 217 rows: on 213 pages one line differs from dd0381ab and nothing else, 0 other files changed,
the line is true on every page. Unit tests 728 passed, 0 surviving. README line 25 in its own commit. The read folder was not remade.
