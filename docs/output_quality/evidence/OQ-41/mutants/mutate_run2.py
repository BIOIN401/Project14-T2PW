"""OQ-41 mutants. Runs INSIDE one queue lock. One scratch copy of a COMMITTED tree (git archive): each mutant is one literal replacement in
one file, the tests are run, the file is put back byte for byte. The worktree is never touched.
usage: mutate_run.py <scratch tree> <report json> [mutant names...]"""
import hashlib
import json
import os
import re
import subprocess
import sys

PY = "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe"
BR = "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/docs/pwml_recovery_sprint/evidence/bounded_run.py"
LOGS = "C:/t/vis-runs/logs/oq"
tree, report = sys.argv[1], sys.argv[2]
only = set(sys.argv[3:])
RX = "src/t2pw/service/final_payload_reactions.py"
ST = "src/t2pw/service/final_payload_stages.py"

# name -> (file, old, new, the test(s) that must fail)
M = {
    "item1_no_merge": (RX, "            if len(cl) > 1:\n                self.merge_group(", "            if len(cl) > 99:\n                self.merge_group(", "test_item1_same_anchor"),
    "item1_quotes_lost": (RX, '                    quotes.append({"reaction": v.name, "quote": q})', "                    pass", "test_item1_same_anchor"),
    "item1_name_first_copy": (RX, "        best = max(group, key=score)", "        best = group[0]", "test_item1_same_anchor"),
    "item2_no_merge_of_unanchored": (RX, '        if self.same_set(a.mi, b.mi) and self.same_set(a.mo, b.mo):\n            return "mains"', "        if False:\n            return \"mains\"", "test_item2_unanchored"),
    "item3_keep_every_enzyme": (RX, "        named = [a for a in acts if self.named_in(a, quotes)]", "        named = list(acts)", "test_item3_an_enzyme_no_copys"),
    "item3_no_mismatch_flag": (RX, "        wrong = [a for a in named if differs(a)]", "        wrong = []", "test_item3_an_enzyme_whose_ec"),
    "item3_no_alternatives": (RX, "for g in groups.values() if len(g) > 1]\n        if alts:", "for g in groups.values() if len(g) > 9]\n        if alts:", "test_item3_enzymes_of_one_class"),
    "item3_slash_not_spelled_out": (RX, 'm.group(1) + m.group(3) for m in _SLASH.finditer(q)', '"" for m in []', "test_item3_a_slash"),
    "item6_no_flag": (RX, "if kept.anchor and not co and not self.in_anchor(kept, n):", "if False:", "test_item6_a_participant_of_one_copy"),
    "item6_anchor_not_read": (RX, "if kept.anchor and not co and not self.in_anchor(kept, n):", "if kept.anchor and not co:", "test_item1_same_anchor"),
    "item4_cycle_is_a_lump": (RX, "if not mid or any(self.same(x, y) for x in Q.mo for y in P.mi):", "if not mid:", "test_item4_a_cycle"),
    "item4_other_state_removed": (RX, "                    if P.place != L.place:\n", "                    if False:\n", "test_item4_parts_in_a_state"),
    "item4_enzymes_not_checked": (RX, "                    if not among:\n", "                    if False:\n", "test_item4_a_lump_whose_enzymes"),
    "item5_never_removed": (RX, "            if Y is not None and same:\n", "            if False:\n", "test_item5_a_variant_with_both"),
    "item5_one_molecule_enough": (RX, "            if side and all(any(self.run.match(self.run.mol(m), p) for p in side) for m in mains):", "            if side and any(any(self.run.match(self.run.mol(m), p) for p in side) for m in mains):", "test_item5_a_step_that_fits"),
    "item5_other_state_removed": (RX, "hit = (Y, s[2], \"anchor\", Y.place == X.place)", "hit = (Y, s[2], \"anchor\", True)", "test_item5_the_correct_copy_in_a_state"),
    "item7_transporters_not_unioned": (RX, '                        kept.setdefault("transporters", []).append(copy.deepcopy(x))', "                        pass", "test_item7"),
    "item7_no_transport_merge": (RX, "            if len(g) < 2:\n                continue\n            kept_i, kept", "            if True:\n                continue\n            kept_i, kept", "test_item7"),
    "item8_never_reversible": (RX, "        if proof:\n            kept = self.merge_group([a, b]", "        if False:\n            kept = self.merge_group([a, b]", "test_item8_a_step_the_paper_states_reversible"),
    "item8_always_reversible": (RX, "        proof = self.states_reversible(a, b)\n", "        proof = 'mutant'\n", "test_item8_not_stated_reversible"),
    "nothing_silent_no_record": (RX, "        self.quarantine.append(rec)\n", "        pass\n", "accounted"),
    "nothing_silent_no_report": (RX, "        (self.merged if kept else self.removed).append(ent)\n", "        pass\n", "accounted"),
    "refs_order_lump_not_expanded": (RX, "if isinstance(x, str) and x in self.expand and x not in self.alive:", "if False:", "test_references_to_a_removed_row"),
    "refs_withheld_not_rewritten": (RX, "                    e[field] = self.final_name(e[field])", "                    pass", "test_every_reference_to_a_merged_row"),
    "refs_compartments_dup_kept": (RX, "                    if e[\"reaction\"] in seen:\n                        continue", "                    if False:\n                        continue", "test_every_reference_to_a_merged_row"),
    "refs_shared_name_moved": (RX, "n not in seen and n not in self.alive:", "n not in seen:", "test_a_name_a_surviving_row"),
    "flag_added_twice": (RX, "    if isinstance(fl, list) and flag not in fl:", "    if isinstance(fl, list):", "test_idempotent"),
    "switch_ignored": (RX, 'os.environ.get(CONSOLIDATION_SWITCH, "").strip().casefold() in ("1", "true", "yes", "on")', 'os.environ.get(CONSOLIDATION_SWITCH, "").strip().casefold() in ("0",)', "test_the_switch_turns_it_off"),
    "failure_not_restored": (RX, "        payload.clear()\n        payload.update(snapshot)\n        return {\"error\"", "        return {\"error\"", "test_a_failure_restores"),
    # the handed-on OQ-40 item: "count the remembered gap on the first reuse only" in each of the three places
    "oq40_once_mol": (RX, "            self.chebi.gaps += self._mols[key].gap\n            return self._mols[key]", "            self.chebi.gaps += self._mols[key].gap\n            self._mols[key].gap = 0\n            return self._mols[key]", "test_a_name_lookup_that_goes_unanswered"),
    "oq40_once_memo": (RX, "        self.chebi.gaps += store[key][1]\n        return store[key][0]", "        self.chebi.gaps += store[key][1]\n        store[key] = (store[key][0], 0)\n        return store[key][0]", "test_a_gap_met_inside_a_remembered_match"),
    "oq40_once_family": (RX, "            self.gaps += lost\n            return fam", "            self.gaps += lost\n            self._fam[cid] = (fam, 0)\n            return fam", "test_a_gap_met_inside_a_remembered_family"),
    "placeholder_is_its_own_place": (RX, '            self._memo[i] = ("p", self.M._norm(s.get("species")), pl.key if pl else ("state", i))', '            self._memo[i] = ("auto", i) if self.M.is_placeholder(s) else ("p", self.M._norm(s.get("species")), pl.key if pl else ("state", i))', "test_a_placeholder_state_is_the_generic"),
    "item8_flag_hides_missing_quote": (RX, '**({"no_quote_backs_this_direction": nq} if nq else {})', '', "test_item8_two_directions_stay_both"),
    "rev_true_against_none_kept_apart": (RX, "(a.rev is not None and b.rev is not None and a.rev != b.rev)", "(a.rev != b.rev)", "test_item2_a_copy_that_states_reversible"),
    "rev_true_against_false_merged": (RX, "(a.rev is not None and b.rev is not None and a.rev != b.rev)", "False", "test_item2_a_copy_that_states_reversible"),
    "rev_merged_step_silent": (RX, 'rx["reversible"], rx["direction"] = True, "<>"\n        self.changes', 'pass\n        self.changes', "test_item2_a_copy_that_states_reversible"),
    "pending_no_transports": (RX, "if ka != kb and all(self.places.compatible(x, y)", "if False and all(self.places.compatible(x, y)", "test_the_pending_state_merge_report_lists_transports"),
    "item5b_no_name_fallback": (RX, "agrees = fit is not None or self.covers(Y.outs, X.mi + X.mo) or self.covers(Y.ins, X.mi + X.mo)", "agrees = fit is not None", "test_item5b_a_variant_that_contradicts"),
    "item5b_off": (RX, "            if hit is None and anchoring_enabled():", "            if False:", "test_item5b_a_variant_that_contradicts"),
    "item5b_removes_without_copy": (RX, "            if Y is not None and same:\n", "            if same:\n", "test_item5b_without_a_correct_copy"),
    "default_on": (RX, 'os.environ.get(CONSOLIDATION_SWITCH, "").strip().casefold() in ("1", "true", "yes", "on")', 'os.environ.get(CONSOLIDATION_SWITCH, "").strip().casefold() not in ("0", "false", "no", "off")', "test_the_stage_is_off_in_code"),
    "rv_irreversible_not_stripped": (RX, '_REVERSIBLE_WORDS.search(_NOT_REVERSIBLE.sub(" ", str(text or "")))', '_REVERSIBLE_WORDS.search(str(text or ""))', "test_item8_a_quote_that_says_irreversible"),
    "rv_paper_only_not_a_kept_row_key": (RX, "(not v.anchor, v.paper_only, bool(", "(not v.anchor, 0, bool(", "test_item6_the_copy_with_the_stray"),
    "rv_strip_own_off": (RX, "        if not (kept.anchor and comp and len(cl) > 1):\n            return\n", "        return\n", "test_item6_the_kept_copys_own"),
    "rv_strip_ignores_other_copies": (RX, "if any(self.same(n, m) for o in cl if o is not kept for m in o.ins + o.outs):\n                continue", "if False:\n                continue", "test_item6_a_stray_participant_that_another"),
    "rv_slots_not_closed": (RX, '                    e["slot"] -= 1', "                    pass", "test_item6_the_kept_copys_own"),
    "rv_mismatch_actor_lost": (RX, '"rhea_id": comp.get("rhea_id"), "actor": copy.deepcopy(a)}', '"rhea_id": comp.get("rhea_id")}', "test_item3"),
    "rv_unnamed_enzyme_actor_lost": (RX, '"enzyme": self.M._actor_name(a), "actor": copy.deepcopy(a)}', '"enzyme": self.M._actor_name(a)}', "test_item3"),
    "rv_merge_notes_not_rewritten": (RX, 'for key in ("deferred", "flagged"):', "for key in ():", "final_payload_merge"),
    "rv2_via_list_not_rewritten": (RX, "elif isinstance(via, list):", "elif False:", "test_a_via_list"),
    "rv2_transport_name_ignores_states": (RX, "key=lambda x: (same_states(x), sum(", "key=lambda x: (0, sum(", "test_item7"),
    "rv2_anchoring_rounds_not_reported": (RX, 'report.setdefault("anchoring_rounds", []).append(', "[].append(", "test_the_anchoring_that_runs_again"),
    "not_registered": (ST, 'STAGES.append(("reaction_consolidation", consolidate_reactions))', "pass", "test_it_is_registered"),
}

os.makedirs(os.path.join(LOGS, "oq41-mut2"), exist_ok=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def run(name):
    out = f"{LOGS}/oq41-mut2/{name}.log"
    cmd = [PY, BR, "--label", f"oq41-mut2-{name}", "--timeout", "240", "--json", f"{LOGS}/oq41-mut2/{name}.json", "--", PY, "-u",
           f"{tree}/docs/pwml_recovery_sprint/evidence/pinned_pytest.py", "--expect-tree", tree, "--pin-verdict", f"{LOGS}/oq41-mut2/{name}.pin.json", "-q",
           f"--basetemp=C:/t/bt/oq41-mut2-{name}", "-p", "no:cacheprovider", "tests/test_oq_41_consolidation.py", "tests/test_oq_40_rhea_anchoring.py"]
    env = dict(os.environ, PYTHONPATH=f"{tree}/src", T2PW_OFFLINE_CURATOR="1")
    r = subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    open(out, "w", encoding="utf-8").write(r.stdout + "\n--stderr--\n" + r.stderr)
    failed = sorted(set(re.findall(r"^FAILED (\S+)", r.stdout, re.M)))
    tail = re.findall(r"(\d+ (?:failed|passed)[^\n]*?) in [\d.]+s", r.stdout)
    surv = re.findall(r"FINAL SURVIVING COUNT\s*:\s*(\d+)", r.stdout)
    return failed, (tail[-1] if tail else "?"), surv


results = []
for name, (rel, old, new, expect) in M.items():
    if only and name not in only and "head" not in only:
        continue
    path = os.path.join(tree, rel)
    orig = open(path, "rb").read()
    text = orig.decode("utf-8")
    if "\r\n" in text:  # a git archive of this repo has CRLF line ends
        old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
    if text.count(old) != 1:
        results.append({"mutant": name, "error": f"old text occurs {text.count(old)} times"})
        print("ERROR", name, "old text occurs", text.count(old), "times", flush=True)
        continue
    try:
        open(path, "wb").write(text.replace(old, new).encode("utf-8"))
        failed, tail, surv = run(name)
    finally:
        open(path, "wb").write(orig)
    assert sha(open(path, "rb").read()) == sha(orig)
    hit = [f for f in failed if expect and expect in f]
    status = "KILLED" if failed else "SURVIVED"
    results.append({"mutant": name, "status": status, "expected_test": expect, "expected_test_failed": bool(hit), "failed": failed, "summary": tail, "surviving_procs": surv})
    print(f"{status:9} {name:34} {tail:28} expected={expect} hit={bool(hit)} failed={len(failed)}", flush=True)
failed, tail, surv = run("head")
results.append({"mutant": "head (unmutated)", "failed": failed, "summary": tail, "surviving_procs": surv})
print("HEAD", tail, "failed", failed, "survivors", surv, flush=True)
json.dump(results, open(report, "w", encoding="utf-8"), indent=1)
print("DONE", len(results), flush=True)
