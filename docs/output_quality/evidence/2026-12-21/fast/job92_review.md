# Job 92 review: APPROVE WITH CONDITIONS (fix 1 to 4 before the merge and before the live run)
Diff 50130930..acacc995. t2pw_slim +154 -24, tests +108 -0. Files under 400 lines (agent.py 387), no `t2pw` import, no environment read.
Unit tests 420 passed, 0 survivors. Merges into 53459393 with no conflict (tree 032c589f). There 419 pass in a scratch copy; the one failure (test_lookups) needs the repo's data/ folder, which the copy lacks. No model call, no hold row, no .env.

## Reproduced
Old replies: 44 rows, 0 elements or statuses differ. No link valid: 76 of 83 solid loop steps dashed. Every true link: 11 of 83. Go lists: 45 of 63 off caught, 6 of 39 good lost. All as the coder says.

## Main point
A link holds only when the two steps already share a compound by element or KEGG id. So the named step can only take steps away, never save one. On every set I ran, plain code ("shares a main compound with a solid step that belongs") equals a perfect model. The gain over job 88 comes from the strict id rule, not from the model.

## Findings
1. HIGH, scope.py:109-117, agent.py:215-230. The link must be written exactly. I sent one true step through the real loop code in 23 spellings: 3 held, 20 were dashed. Dashed: "step r1", "r1:", 1, ["r1"], "joins": "r1", null, no compound, compound as an object, Rhea's form of the name, "subject" in a file with steps. One step with the field and one without: both dashed.
   Fix: drop the name test. Try the step the model named first, then any solid step that belongs and shares a main compound by element or id. Say "found by code, not named by the model". Scratch version: mkfix.py, scope.py +16 -22.
   | Links never valid | as built | with the fix |
   |---|---|---|
   | replay, loop end / with the finished runs' KEGG ids | 76 / 76 of 83 | 9 / 6 of 83 |
   | go lists, file's names used | 63 of 63 off caught, 34 of 39 good lost | 45 and 6 |
   | go lists, Rhea's names kept | 63 of 63 off caught, 40 of 43 good lost | 55 and 16 |
   With true links the fix gives the same go list numbers, and 9 / 6 of 83 on the replay (as built 11 / 13).
2. HIGH, scope.py:111-117, agent.py:230. 16 of 44 files start with no solid step. There the first reply must say exactly "subject". If it says null or the pathway's name, the whole chain is dashed. With no valid link 9 of 44 pathways end with no solid step, so an empty SBML. Fix (in mkfix.py): when nothing solid is there to join and no step is a first step, judge by job 88. With it: 0 of 44.
3. HIGH, agent.txt rules 2 and 8 contradict each other. Rule 2: use the result's names. Rule 8: use the list's name. Tested: a step that closes a gap and takes both names from the list fails the source check (agent_ground.py:138) and is possible. A quoted step with one renamed compound fails the quote check (line 115). Fix in rule 8: only a step with an id renames, and only the one shared compound; a quoted step keeps the quote's names.
4. MEDIUM, scope.py:134-138. A step with only currency or hub compounds can never link (glutamine synthetase). Fix: leave it to job 88, which does not judge it. One condition, in mkfix.py.
5. MEDIUM, scope.py:53-55 and 155. A loop step with a quote is solid with no check that it belongs, and the model's reason for it is thrown away. 6 of 89 new solid loop steps are of this kind. Fix now: show the words for every step in run["links"], and add "no link found" when none holds. Do not dash: the paper backs it.
6. LOW, schema.py:150. "step" and "compound" have no length limit. 900 letters gave a 1037-letter reason in the SBML, outside the "own words" mark. Cut both at 80. drawing.py:141 cuts at 300 and can lose the closing quote.
7. LOW, scope.py:112. "subject" is taken on trust for every step of a reply while the file has no solid step. In a file with solid steps it does not work as an escape. Accept, and count it in the live run.

## The other questions
- The 5 real steps lost: the fix with ids saves 3 (plasmalogen, glutamine, one pterine). UDP-galactose and the Rhea pterine step stay lost. Letting hubs join saves the pterine step but go lists fall from 45 to 32 caught. Do not.
- Order: right. A link to a step that turns possible fails at the next merge and at the run's end. Two steps that link only to each other are dashed. A compound can become a hub late (5 uses) and break older links.
- Escaping: a script tag and "]]>" in the reason come out escaped in both outputs. SBML valid.
- Prompt: 791 letters longer, one more object per step, clear apart from finding 3. The new text names no pathway, but older examples do: agent.txt lines 22, 25 and 27 use hypotaurine, hsa00232 and caffeine metabolism, and set32 has rows on both. Not from this job; replace them now, as the prompt changes anyway. In saved replies gemma filled "source" in 2035 of 2044 steps, so it will likely write the field. Whether it writes it well is unknown.
- What can go: _key, the name test and two imports (in the fix). If the live run shows the named step adds nothing, _anchor, Step.rid and the index step in _apply can go too, about 35 lines. Keep "why".

## Conditions
1. Findings 1 to 4 fixed, with unit tests for the bad spellings and for an empty file. Three tests in test_scope_links.py must change: they expect a shared compound to be dashed.
2. Finding 5's words shown, finding 6's limits set. Rerun the 44 rows with links never valid: about 9 of 83 dashed, no pathway empty.
3. Live run: count exact links, steps "found by code", and "subject". Add a row that starts empty (120 or 208). Pterine alone does not test finding 2.

## Limits
The fix was found on these same rows. The ids are copied from finished runs, not looked up again. A null link from an honest model no longer dashes a step that shares a compound.
Product owner: may a step stay solid when code finds the link and the model did not name it? I advise yes.
