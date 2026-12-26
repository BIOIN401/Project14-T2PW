# Job 232 review. Head 437cc1fc, base 2ef53b8d

**Verdict: APPROVE AFTER NAMED REPAIRS** (three, about 6 lines, all tried in a scratch copy). One rule question for the product owner.

No step disappears and none is drawn twice. But 8 steps in 5 rows stand in the block although they do join a confirmed step.

## What I ran (all through bounded_run.py, 0 surviving processes)

| Check | Script | Result |
|---|---|---|
| Own count of the rule | count.py, 214 rows | 286 steps, 76 rows; same set as groups() in every row |
| Own replay, all 76 rows, both trees | replay.py, check.py | json, sbml, overview, description: 0 changed bytes. Steps drawn: same set, each once, in all 117 views. Every input and output there. Canvas and block sizes fit |
| Own replay, 25 rows without (seed 7, not the coder's list) | same | 0 changed bytes in all six files |
| My new files against the coder's | cmp | equal in the 73 rows whose folder names match |
| Regulations | regs.py | 149 molecule links kept; 17 on block steps, 4 of them with a raw id for a name (finding 1) |
| Failure cases on literal inputs | failp.py, failb.py | one broken svg with no word (finding 3) |
| Unit tests | wrapper | 700 passed, 0 surviving |
| Browser | edge.mjs, headless Edge, g_17 and dev24_106 | see below |

No solid or known step can change: pathway.json and the SBML are byte equal. Solid steps gained 0, lost 0.

## Findings that block

### 1. A protein in the block is named by its internal id
`out/apart.py`, `_Marked.name`, used by `_extra`. `_Text.name` knows compounds only, so a protein falls through to its id.
- On the picture, 3 steps in 3 rows: fresh24_222 r4 (p11 for Ptc7p, p12 for Coq8p), g_47 r5 (p16 for NLP7), set32_s_omega3 r15 (p9 for insulin).
  The old picture shows the names. An element loses its name.
- In the hover, 162 of 286 block steps in 58 of 76 rows: "p2 (!) flagged: ...".
- The coder's checks (1,546 flags, none missing) looked for the flag, not for whose it is.
- Fix: `return self.prot[cid].name if cid in self.prot else super().name(cid) + ...`. Scratch copy: 0 raw ids left in 8 rows.

### 2. Eight steps in five rows do join a confirmed step
`out/drawing.py`, `groups(q, ...)`. q has already lost the dashed steps the 40-step limit leaves out, so a link through one of them is not seen.
The brief's rule says "not through other dashed steps". The block then says "No main molecule leads from these to a confirmed step", which is untrue.

| Row | In the block | Path to a confirmed step (the middle ones are dashed and left out) |
|---|---|---|
| g_85 | t3 | r8, then r1 (stated) |
| g_85 | r11 | r53, r15, r22, r20, then r1 (stated) |
| pb36_12 | r5 | r49, r61, r66, then r9 (stated) |
| pb36_21 | r1 | r22, r36, then r63 (filled) |
| set32_s_omega3 | r6 | r41, then r31 (filled) |
| set32_s_omega3 | r9 | r41, then r31 (filled) |
| set32_s_omega3 | r10 | r43, then r19 (filled) |
| w04 | t3 | r58, then r2 (stated) |

Fix: read the rule over every step, keep the drawn ones:
`groups(pw, steps, pw.transports)`, then drop from each group what q does not draw.
Scratch copy: block 286 to 278 steps, 76 to 75 rows; steps drawn still the same set, each once.

### 3. A control character in an enzyme name breaks pathway.svg, and nothing is said
`out/apart.py`, `_extra`: the "enzymes:" line takes `t.prot[e].name` uncleaned.
- Input: an apart step whose enzyme name holds \x1c (the PDF gamma that model.clean was written for).
- New tree: problems [], svg "not well-formed". Old tree: svg fine.
- 0 of 214 saved rows hold such a name today, so no saved picture is broken.
- Fix: clean() where `_Marked` builds self.prot. Scratch copy: svg well-formed.

## For the product owner: molecules such as NAD, AMP, UMP, GTP

The brief says side and currency molecules join nothing, and the code does that. In pathways about those molecules the result reads wrong.
27 block steps in 7 rows show, in one of their own two boxes, a molecule a confirmed step also turns over:

| Row | Block steps | Example |
|---|---|---|
| dev24_106 (nicotinate and nicotinamide) | all 8 | r12 NAD to NADP; confirmed r22 is the same change |
| dev24_116 (adenosine nucleotide degradation) | 7 of 8 | r15 AMP to IMP; confirmed r16 and r17 take AMP |
| g_87 (uridine) | 6 of 9 | r3 UMP to UDP; confirmed r15 makes UMP |
| g_47 (adenosine) | 3 of 10 | r24 cyclic AMP to AMP; confirmed r19 takes AMP |
| g_80 (riboflavine) | 1 of 1 | r5 takes GTP; so does confirmed r12 |
| set32_s_folate | 1 of 3 | r2 SAM to SAH; confirmed r14 makes SAM |
| fresh24_214 (nitrogen) | 1 of 3 | r4 N2 to ammonia; confirmed r9 and r10 make ammonia |

Two ways. (a) Keep the rule and make the sentence true, for example "At most a side molecule such as ATP or NAD is shared with a confirmed step."
(b) Join by the existing `_Text.link`, which keeps such a molecule when a side of the step has nothing else: 42 more steps in 14 rows go back to the
main drawing (278 to 236). I did not judge those 42 one by one. I would take (a) now and test (b) as its own job.

## The points asked

**377 against 286.** The coder's account is half right.
377 minus 143 the drawing leaves out is 234, and all 234 are in the block. Then 46 transports, which the brief's script never counted.
Then 6 reactions the brief counted as joined through a left-out dashed step (six of the eight in finding 2). Total 286.
Currency molecules account for none of it. RESULT.md names them as a cause and does not name the transports or the six.

**g_4.** Confirmed: 36.5 to 43.0 s in my pass. Layout by layout: the third wrap takes 8.4 s with the old steps and 15.8 s with the new; the
first two are equal within about 1 s. The new drawing also takes the third wrap (score 949) where the old took the second (1038).
The mark is missed on this row. It does not matter in use: the 76 rows together take 715 s against 892 s before.
In my single pass dev24_112 (+3.1) and set32_s_folate (+2.1) were also over; g_14, whose files are byte equal, moved by 2.4 s, so that is noise.

**A failure of the split.** It is said, not hidden: a warning "Drawing: steps not set apart: ..." goes to notes.md. Not to pathway.json (saved before the drawing, as for every drawing warning) and not to the finishing message.
Nothing on the picture says so, but the picture is then the full old one. Good enough. Finding 3 is the case where nothing is said.

**Browser.** g_17 (one view) and dev24_106 (two views), headless Edge, no console errors.
- The block sits right under the drawing. Switching to the other view and back by real clicks moves it with the view and the page size follows.
- Zoom 50 and 200 percent: block and drawing scale together.
- Hover on a block step's words shows its text; on a main step it lights the lines as before.
- Hover between the words of a block step shows the pathway's name, and no lines light up. overview.svg is the same. A note.
- In a dark browser the drawing is dark and the block is light. Readable. The coder says so.

**Lines.** t2pw_slim +256 -28, net 228. tests +77. drawing.py is at 397 of 400. The repairs add about 1 line there.
What could go (read, not built):
- `_extra` writes the renderer's hover text again, word for word. `render.build(dm)` already gives each step's `tip`. About 15 to 20 lines.
- `under` splits the views and rewrites the size attributes as `_post` in drawing.py does. One function doing both saves about 15 lines.
- `groups` and `lines` are fair as they are. Neither cut is worth holding the merge.

**Rules.** Files under 400 lines, no t2pw import, no environment read, no mocks in the tests, no names or ids added, only the brief's files.
The coder's fail.py swaps a function in a scratch script. It is not in the repo.

## Regulation links, a note

In 6 rows (fresh24_222, g_18, g_4, g_47, g_62, g_96) a molecule stands in the block and also in the main drawing, at the end of a regulation line, with no step on it.
The link is kept. Not a fault.

## Mark 3

Left out, as asked. If any of g_85, pb36_12, pb36_21, set32_s_omega3, w04, fresh24_222 or g_47 is among the 12 rows, its new picture changes with repairs 1 and 2.
Changing the block's sentence changes all of them.

## Not checked

Mark 3. Hold rows. Any live run. The 42 steps of way (b). Browsers other than Edge. The three repairs were tried on 8 rows, not all 76.
