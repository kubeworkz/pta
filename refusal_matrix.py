#!/usr/bin/env python3
"""Exercise the gate's own refusals, so a claim pattern or a count cannot silently regress.

`check_measurement_commit.py` is only worth its refusals. Each one was written against a message
that broke it once: a rising step called a fall, an old ratio quoted for this step, "ten falls" for
nine. This script recomposes a message that must pass, then breaks one thing at a time and requires
the refusal -- and the right refusal, not merely some refusal.

Nothing here is hardcoded to one step: the fixture is composed from the record, and the claim
patterns, direction words and counts are read out of the gate itself, so a step 22 run exercises
step 22 and a claim added later is covered the moment it is listed in CLAIMS.

The fixture message states every number the gate requires in its own sentence. Nothing is appended
to satisfy a quote: a number the gate newly requires must be phrased here, or the run reports the
fixture as missing it rather than dressing the message to pass. The gate's other leg -- the
docstring table and the held-phase slot block -- is broken the same way, one row or one slot line
at a time, since those are what a commit restates and what a step edit can quietly get wrong.

    python refusal_matrix.py                 # exit 0 every case behaved, 1 a case regressed

A claim the gate checks but the fixture never states is reported as uncovered rather than passed:
an unexercised pattern is the thing this script exists to find.
"""

import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "check_measurement_commit", os.path.join(HERE, "check_measurement_commit.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

NUMBERS = {value: word for word, value in C.WORDS.items()}


def facts_for(step=None, record=None):
    """The gate's facts for the last recorded step (or an earlier one), as main() builds them."""
    record = record or C.load(os.path.join(HERE, C.RECORD))
    if step is not None:
        record = dict(record, epochs=[entry for entry in record["epochs"] if entry["step"] <= step])
    with open(os.path.join(HERE, C.SOURCE), encoding="utf-8") as handle:
        epochs = C.epochs_constant(handle.read())
    facts = C.derive(record, epochs)
    facts["record"] = record
    return facts


def plural(n, tail):
    """A count the way the prose writes it: "one step left", "two steps left"."""
    return "%s step%s %s" % (NUMBERS.get(n, str(n)), "" if n == 1 else "s", tail)


def compose(facts):
    """A message that quotes every number the gate wants, in every sentence shape it reads."""
    entry = facts["entry"]
    step, previous = facts["step"], facts["step"] - 1
    verb = C.direction(facts)
    across = "above" if verb == "rises" else "below"
    change = abs(100 * (1 - facts["ratio"] / facts["ratio_prev"]))
    lines = [
        "Step %d at beta %.3f and lr %s." % (step, entry["beta"], "%g" % entry["lr"]),
        "The ratio %s to %.3f, %.1f%% %s step %d's %.3f."
        % (verb, facts["ratio"], change, across, previous, facts["ratio_prev"]),
        "The gain of %+.6f against %+.6f predicted is %.1f%% off step %d's, the prediction %.1f%%."
        % (facts["gain"], facts["prediction"], abs(100 * (1 - facts["gain"] / facts["gain_prev"])),
           previous, abs(100 * (1 - facts["prediction"] / facts["prediction_prev"]))),
        "The objective goes %.6f in at beta %.3f and climbs to %.6f."
        % (entry["objective_total"], entry["beta"], entry["own_beta"]["objective_total"]),
        "|g_rho| %.3e is %.1f%% below step %d's, the step touched %d of 22500 pixels, %.1f%% fewer"
        % (entry["gradient_norm"], 100 * (1 - entry["gradient_norm"] / facts["gradient_prev"]),
           previous, entry["density_changed_pixels"],
           100 * (1 - entry["density_changed_pixels"] / facts["pixels_prev"])),
        "than step %d's, fraction_grey %.3f against %.3f, %.0f s and %.1f s in the record, map step%d.npz."
        % (previous, entry["density"]["fraction_grey"], facts["grey_first"], entry["seconds"],
           facts["record"]["seconds_total"], previous),
        "The held spread was %.2f-%.2f over pixels %d."
        % (facts["spread_low"], facts["spread_high"], facts["pixels_first"]),
    ]
    claims = "The record holds %d steps, %s steps measured at the held beta, %s held steps, %s falls, %s, %s." % (
        len(facts["steps"]), NUMBERS[len(facts["held"])], NUMBERS[len(facts["held"])],
        NUMBERS[len(facts["falls"])], plural(facts["remaining"], "left"),
        plural(facts["remaining"], "in all"))
    if facts.get("spread_rise_count") is not None:
        claims = claims.replace(
            "held steps", "held steps, %s rising-beta steps"
            % NUMBERS[facts["spread_rise_count"]])
    lines.append(claims)
    return " ".join(lines)


def table_for(facts):
    """The docstring table's expected cells for the recorded steps, as main() builds them."""
    return {
        entry["step"]: (round(entry["beta"], 3), round(entry["first_order_prediction"], 6),
                        round(entry["own_beta"]["objective_total"] - entry["objective_total"], 6),
                        round((entry["own_beta"]["objective_total"] - entry["objective_total"])
                              / entry["first_order_prediction"], 3),
                        float("%.3e" % entry["gradient_norm"]))
        for entry in facts["record"]["epochs"]}


def doc_failures(text, facts):
    """What main() would collect from the docstring: its table rows and its slot block."""
    failures = []
    C.table_checks(text, dict(facts, table=table_for(facts)), failures)
    C.slot_checks(text, facts, failures)
    return failures


def row_match(source, step):
    """The docstring table row for a step."""
    for match in C.TABLE_ROW.finditer(source):
        if int(match.group(1)) == step:
            return match
    raise AssertionError("the docstring table has no row for step %d" % step)


def swap(source, match, group, value):
    """The source with one captured cell of one table row replaced."""
    start, end = match.span(group)
    return source[:start] + value + source[end:]


def stated(facts):
    """The count sentences the fixture writes, each with the number it means."""
    word = lambda n: NUMBERS.get(n, str(n))
    phrases = [("held steps", "%s held steps" % word(len(facts["held"])), len(facts["held"])),
               ("steps measured", "%s steps measured" % word(len(facts["held"])), len(facts["held"])),
               ("falls", "%s falls" % word(len(facts["falls"])), len(facts["falls"])),
               ("steps left", plural(facts["remaining"], "left"), facts["remaining"]),
               ("steps in all", plural(facts["remaining"], "in all"), facts["remaining"]),
               ("record holdings", "holds %d steps" % len(facts["steps"]), len(facts["steps"]))]
    if facts.get("spread_rise_count") is not None:
        phrases.append(("rising-beta steps",
                        "%s rising-beta steps" % word(facts["spread_rise_count"]),
                        facts["spread_rise_count"]))
    return phrases


def checks(text, facts):
    failures = []
    C.number_checks(text, facts, failures, where="message", required=True)
    return failures


def replace_once(text, old, new):
    assert text.count(old) == 1, "fixture should state %r exactly once" % old
    return text.replace(old, new)


def scored_record(record, scoring):
    """A record whose last entry carries a no-step scoring pass, with the total that implies."""
    entries = [dict(entry) for entry in record["epochs"]]
    entries[-1]["seconds_scoring"] = scoring
    return resummed(record, entries)


def resummed(record, entries):
    """The record with these entries and the total they imply."""
    return dict(record, epochs=entries,
                seconds_total=sum(float(entry.get("seconds", 0.0))
                                  + float(entry.get("seconds_scoring", 0.0))
                                  for entry in entries))


def total_case(label, record, expect, needle=None):
    """Run the gate's total check on one record and require the answer it earns."""
    failures = []
    C.total_checks(record, failures)
    return report(label, "pass" if not failures else "refuse", expect, " | ".join(failures), needle)


def history_case(label, record, previous, expect, needle=None):
    """Run the gate's scoring-pass check on one record and require the answer it earns."""
    failures = []
    C.history_checks(record, previous, failures)
    return report(label, "pass" if not failures else "refuse", expect, " | ".join(failures), needle)


_DRIVER = None


def driver():
    """`meep/epoch_schedule.py` loaded with its solver imports stubbed out.

    Only the recording side runs here -- `fit_own_beta` and `write_record` -- and neither
    touches a solver, but the module imports Meep, numpy and the probe modules when it is
    loaded. Stubbing them keeps the recording side checkable on the host, where the conda
    environment with Meep is not: exercising it only in that environment is how a driver that
    stopped writing `seconds_scoring` went unnoticed. The stubs are inserted into
    `sys.modules` only, never written to disk, and the module itself is only read.
    """
    global _DRIVER
    if _DRIVER is None:
        for name in ("adjoint_probe", "epoch1", "grad_check", "meep", "meep.adjoint"):
            sys.modules.setdefault(name, types.ModuleType(name))
        spec = importlib.util.spec_from_file_location(
            "epoch_schedule_driver", os.path.join(HERE, "meep", "epoch_schedule.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _DRIVER = module
    return _DRIVER


def record_case(label, seen, ok):
    """One recording-side case: what the driver did, and whether it is what it should do."""
    RESULTS.append((label, ok))
    print("%s %-44s -> %-6s %s" % ("OK  " if ok else "MISS", label,
                                    "pass" if ok else "miss", seen))
    return ok


def recording_cases(record):
    """`fit_own_beta` stores the pass it times, and `write_record` sums it into the total.

    This file otherwise only calls `total_checks`: a driver that stopped storing
    `seconds_scoring`, or one whose `write_record` carried a total instead of deriving it
    again, would leave every case here passing. The entries are the real record's, so the
    steps are the ones the schedule writes -- step 25 already carries the pass the record
    was fixed with, so the untimed case strips it from its copy, since what that call must
    not add is the key and not a value the entry it copies may already hold. The records
    after that are synthetic, the way the gate's cases are. Every sum is exact by construction (10.0 + 2.5), so the cases compare
    them with `==`, not the gate's 1e-9 relative bound.
    """
    D = driver()
    entry = dict(record["epochs"][-1])
    step, seconds = entry["step"], 246.450966

    filled = {"epochs": [dict(entry)], "seconds_total": 0.0}
    D.fit_own_beta(filled, step, 5.0, entry["own_beta"]["objective_total"],
                   {"step": step}, seconds=seconds)
    got = filled["epochs"][0].get("seconds_scoring")
    record_case("fit_own_beta stores the pass it times",
                "seconds_scoring %r s on step %d" % (got, step), got == seconds)

    untimed = {key: value for key, value in entry.items() if key != "seconds_scoring"}
    live = {"epochs": [dict(untimed)], "seconds_total": 0.0}
    D.fit_own_beta(live, step, 5.0, 3.5, {"step": step})
    got = "seconds_scoring" in live["epochs"][0]
    record_case("fit_own_beta without a timed pass stores none",
                "seconds_scoring present: %s" % got, not got)

    missing = {"epochs": [dict(entry)], "seconds_total": 0.0}
    ok = D.fit_own_beta(missing, step + 1, 5.0, 3.5, {}, seconds=seconds)
    record_case("fit_own_beta on an absent step reports it",
                "returned %s, %d entries" % (ok, len(missing["epochs"])),
                not ok and len(missing["epochs"]) == 1)

    def written(record, append=False):
        return D.write_record(path, record, append)

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "record.json"

        # A total that was carried would survive this record's 999.0 or its stale sum; only
        # deriving it again from the entry's step and scoring seconds leaves 12.5 s.
        got = written({"epochs": [{"step": 1, "seconds": 10.0, "seconds_scoring": 2.5}],
                       "seconds_total": 999.0})
        stored = json.loads(path.read_text())
        record_case("write_record derives the total again",
                    "total %.6f s, carried 999.0" % stored["seconds_total"],
                    stored["seconds_total"] == 12.5
                    and got["seconds_total"] == 12.5)

        # The step that loses its scoring pass must lose its seconds with it: a total that is
        # only added to cannot go down, so a stepless entry derives 10.0 s and not the 12.5 s the
        # scored one did. Written to a file of its own, since a plain write over a scored record is
        # refused (the next case).
        bare = Path(temp) / "bare.json"
        D.write_record(bare, {"epochs": [{"step": 1, "seconds": 10.0}],
                              "seconds_total": 12.5}, False)
        stored = json.loads(bare.read_text())
        record_case("write_record drops a step's pass with its seconds",
                    "total %.6f s, was 12.5" % stored["seconds_total"],
                    stored["seconds_total"] == 10.0)

        # `--append` merges another run's step instead of replacing the record with this run's
        # steps, and the merged total covers both entries' step and scoring seconds.
        path.write_text(json.dumps({"epochs": [{"step": 1, "seconds": 10.0}],
                                     "seconds_total": 10.0}))
        written({"epochs": [{"step": 2, "seconds": 20.0, "seconds_scoring": 5.0}]},
                append=True)
        stored = json.loads(path.read_text())
        record_case("append merges the other run's step and sums it",
                    "steps %s, total %.6f s"
                    % ([e["step"] for e in stored["epochs"]], stored["seconds_total"]),
                    [e["step"] for e in stored["epochs"]] == [1, 2]
                    and stored["seconds_total"] == 35.0)

        # A scored step is not erased by an append that recomputed it without a pass: the write is
        # refused before it happens, so the file keeps 2.5 s it scored on step 1 and the 12.5 s
        # total, rather than the 10.0 s the stepless entry alone would derive.
        path.write_text(json.dumps({"epochs": [{"step": 1, "seconds": 10.0,
                                                "seconds_scoring": 2.5}],
                                    "seconds_total": 12.5}))
        try:
            written({"epochs": [{"step": 1, "seconds": 10.0}]}, append=True)
            refused = "no refusal"
        except SystemExit as stop:
            refused = str(stop)
        stored = json.loads(path.read_text())
        record_case("append over a scored step is refused",
                    "%s; file still total %.6f s"
                    % (refused[:52], stored["seconds_total"]),
                    "scoring pass" in refused and stored["seconds_total"] == 12.5
                    and [e.get("seconds_scoring") for e in stored["epochs"]] == [2.5])

        # A plain write replaces the record rather than merging into it, so the same 2.5 s pass is
        # lost by a different route: refused before the write, with the scored file left alone.
        try:
            written({"epochs": [{"step": 1, "seconds": 10.0}]})
            refused = "no refusal"
        except SystemExit as stop:
            refused = str(stop)
        stored = json.loads(path.read_text())
        record_case("plain write over a scored record is refused",
                    "%s; file still total %.6f s"
                    % (refused[:52], stored["seconds_total"]),
                    "refusing to overwrite" in refused and stored["seconds_total"] == 12.5
                    and [e.get("seconds_scoring") for e in stored["epochs"]] == [2.5])
        written({"epochs": [{"step": 2, "seconds": 20.0}]}, append=True)
        stored = json.loads(path.read_text())
        record_case("append beside a scored step keeps its pass",
                    "steps %s, total %.6f s"
                    % ([e["step"] for e in stored["epochs"]], stored["seconds_total"]),
                    stored["seconds_total"] == 32.5
                    and [e.get("seconds_scoring") for e in stored["epochs"]] == [2.5, None])

        # The write only refuses when it gets there, which for a full plan is after every earlier
        # step has been recomputed and saved. The same question is asked of the plan before the
        # first solve, so a rerun stops with the record as it was rather than half rewritten.
        try:
            D.check_append_plan([1, 2], {"epochs": [{"step": 1, "seconds": 10.0,
                                                    "seconds_scoring": 2.5}]}, path)
            refused = "no refusal"
        except SystemExit as stop:
            refused = str(stop)
        record_case("append plan over a scored step refused first",
                    refused[:52],
                    "refusing to start" in refused and "2.500000" in refused)
        D.check_append_plan([2, 3], {"epochs": [{"step": 1, "seconds": 10.0,
                                                "seconds_scoring": 2.5}]}, path)
        record_case("append plan over unscored steps is allowed", "pass", True)

        # The check has to reach the dry run: its return used to sit above the append block, so
        # `--dry-run --append` printed the schedule and exited 0 over a plan that would drop a
        # stored pass -- the moment a rerun is decided, and the worst one to stay silent about.
        # `main` is run for real, on a 2x2 stub checkpoint whose name gives the starting step.
        D.e1.PERIODS = 1.0
        D.ap.parse_task = lambda name: (name, 0)
        D.mp.__version__ = "stub"
        checkpoint = Path(temp) / "epoch_00.npz"
        np.savez(checkpoint, density=np.zeros((2, 2)))
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                D.main(["--dry-run", "--append", "--json", str(path), "--epochs", "2",
                        "--checkpoint", str(checkpoint)])
            refused = "no refusal"
        except SystemExit as stop:
            refused = str(stop)
        shown = [line for line in printed.getvalue().splitlines()
                 if line.startswith("  step ")]
        record_case("dry run prints the plan, then refuses it",
                    "%d step line(s), %s" % (len(shown), refused[:38]),
                    len(shown) == 2 and "refusing to start" in refused
                    and "2.500000" in refused)

        # The plain write is refused before the solves as well, so a dry run of a run that would
        # overwrite the scored record says so instead of listing steps that replace it.
        before = json.loads(path.read_text())["seconds_total"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                D.main(["--dry-run", "--json", str(path), "--epochs", "2",
                        "--checkpoint", str(checkpoint)])
            refused = "no refusal"
        except SystemExit as stop:
            refused = str(stop)
        record_case("dry run of a plain overwrite is refused",
                    "%s; file still total %.6f s" % (refused[:40], before),
                    "refusing to overwrite" in refused
                    and json.loads(path.read_text())["seconds_total"] == before)


RESULTS = []


def report(label, got, expect, reason, needle):
    right = expect == "pass" or (needle is not None and needle in reason)
    ok = got == expect and right
    RESULTS.append((label, ok))
    print("%s %-44s -> %-6s %s" % ("OK  " if ok else "MISS", label, got, reason[:86]))
    return ok


def run(label, text, facts, expect, needle=None):
    failures = checks(text, facts)
    return report(label, "pass" if not failures else "refuse", expect, " | ".join(failures), needle)


def run_doc(label, source, facts, expect, needle=None):
    failures = doc_failures(source, facts)
    return report(label, "pass" if not failures else "refuse", expect, " | ".join(failures), needle)


def main():
    facts = facts_for()
    step, previous = facts["step"], facts["step"] - 1
    verb = C.direction(facts)
    opposite = "falls" if verb == "rises" else "rises"
    across = "above" if verb == "rises" else "below"
    other_across = "below" if across == "above" else "above"
    change = abs(100 * (1 - facts["ratio"] / facts["ratio_prev"]))
    base = compose(facts)
    with open(os.path.join(HERE, C.SOURCE), encoding="utf-8") as handle:
        source = handle.read()
    print("fixture: step %d, ratio %s to %.3f (%+.4f against step %d)\n"
          % (step, verb, facts["ratio"], facts["ratio"] - facts["ratio_prev"], previous))

    # Every quote the gate requires has to be phrased by the fixture itself: a newly required
    # number must be written into a sentence, not pasted on to satisfy the substring search.
    quoted = C.quoted_numbers(facts)
    missing = [label for label, string in quoted if C.norm(string) not in C.norm(base)]
    report("fixture states every required quote", "pass" if not missing else "missing", "pass",
           ", ".join(missing) or "all %d quoted" % len(quoted), None)

    run("composed message", base, facts, "pass")
    run("ratio direction reversed", replace_once(base, "ratio %s to" % verb, "ratio %s to" % opposite),
        facts, "refuse", "ratio says")
    run("ratio quoted for another step",
        replace_once(base, "%s to %.3f" % (verb, facts["ratio"]), "%s to %.3f" % (verb, facts["ratio_prev"])),
        facts, "refuse", "does not quote ratio")
    run("ratio rounded to two figures",
        replace_once(base, "%s to %.3f" % (verb, facts["ratio"]), "%s to %.2f" % (verb, facts["ratio"])),
        facts, "refuse", "ratio says")
    run("comparison direction reversed",
        replace_once(base, "%.1f%% %s step" % (change, across), "%.1f%% %s step" % (change, other_across)),
        facts, "refuse", "change against the previous step says")
    run("percentage of the previous step",
        replace_once(base, "%.1f%% %s step" % (change, across),
                     "%.1f%% %s step" % (abs(100 * (1 - facts["ratio_prev"] / facts["ratio_prev"])) or 1.0, across)),
        facts, "refuse", "change against the previous step says")

    # Every claim shape the gate knows, taken from CLAIMS rather than listed here: bumping the count
    # in the fixture must be refused by that claim's own name.
    for pattern, label, want in C.CLAIMS:
        hit = None
        for match in re.finditer(pattern, base):
            if C.number(match.group(1)) is not None:  # "the ratio falls" is prose, not a count
                hit = match
                break
        if hit is None:
            RESULTS.append(("claim %r uncovered" % label, False))
            print("MISS claim %-36r -> the fixture never states it" % label)
            continue
        value = C.number(hit.group(1))
        bumped = base[:hit.start(1)] + str(value + 1) + base[hit.end(1):]
        run("claim %r says %d not %d" % (label, value + 1, value), bumped, facts, "refuse",
            "for %s" % label)
        if value > 0:
            shrunk = base[:hit.start(1)] + str(value - 1) + base[hit.end(1):]
            run("claim %r says %d not %d" % (label, value - 1, value), shrunk, facts, "refuse",
                "for %s" % label)
        else:
            # At zero remaining there is no one-lower count to write, so a "value - 1" case would
            # be skipped exactly where the count is smallest and the remaining claims are the only
            # ones left. The word form is how the prose writes one, so a claim of one against none
            # is exercised here under the claim's own label instead of dropping the case silently.
            worded = base[:hit.start(1)] + "one" + base[hit.end(1):]
            run("claim %r says one, not none" % label, worded, facts, "refuse", "for %s" % label)

    # A claim deleted from CLAIMS would leave its sentence unchecked and unreported, so the shapes
    # this fixture deliberately states are required to be matched by some pattern, with the value
    # that pattern derives.
    for label, phrase, value in stated(facts):
        if phrase not in base:
            RESULTS.append(("shape %r" % label, False))
            print("MISS %-44s -> the fixture never states %r" % (label, phrase))
            continue
        covered = [want(facts) for pattern, _, want in C.CLAIMS
                   if re.search(pattern, phrase) and C.number(re.search(pattern, phrase).group(1)) == value]
        ok = bool(covered)
        RESULTS.append(("shape %r" % label, ok))
        print("%s %-44s -> %-6s the fixture states %r and a pattern reads it as %s"
              % ("OK  " if ok else "MISS", label, "covered" if ok else "unread", phrase,
                 covered or "nothing"))

    # The gate's other leg is the docstring: its table restates every recorded step and its slot
    # block restates the held run. Both are broken here one cell or one slot line at a time, with
    # every value taken from the record, so the case follows the step rather than a fixed number.
    run_doc("docstring as committed", source, facts, "pass")
    row = row_match(source, step)
    run_doc("table row %d's measured value off" % step,
            swap(source, row, 4, "%.6f" % (float(row.group(4)) + 0.001)), facts, "refuse",
            "docstring table row %d: " % step)
    run_doc("table row %d's ratio off" % step,
            swap(source, row, 5, "%.3f" % (float(row.group(5)) + 0.001)), facts, "refuse",
            "docstring table row %d: " % step)
    run_doc("table row beyond the record",
            swap(source, row, 1, str(step + 1)), facts, "refuse",
            "docstring table row %d is not in the record" % (step + 1))
    run_doc("table row deleted", source.replace(row.group(0) + "\n", "", 1), facts, "refuse",
            "docstring table has")

    first, last = facts["held"][0], facts["held"][-1]
    if facts["ratio"] != facts["ratio_last"]:  # vacuous while the last step is the held run's last
        run_doc("ratio slot pairs this step's ratio with the held run's last step",
                replace_once(source, "%.3f at step %d" % (facts["ratio_last"], last),
                             "%.3f at step %d" % (facts["ratio"], last)),
                facts, "refuse", "slot 'ratio'")
    run_doc("ratio slot's fall range off",
            replace_once(source, "%.1f%%-%.1f%%" % (facts["fall_min"], facts["fall_max"]),
                         "%.1f%%-%.1f%%" % (facts["fall_min"], facts["fall_max"] + 0.5)),
            facts, "refuse", "slot 'ratio'")
    run_doc("spread slot's held range off",
            replace_once(source, "%.2f-%.2f" % (facts["spread_low"], facts["spread_high"]),
                         "%.2f-%.2f" % (facts["spread_low"] - 0.01, facts["spread_high"])),
            facts, "refuse", "slot 'spread'")
    # The count in the spread slot is prose, so it needs the slot's own count check: "ten
    # rising-beta steps" sat there while the record held nine before step 24's commit found it.
    run_doc("spread slot's rising-beta count off",
            replace_once(source, "%s rising-beta steps" % NUMBERS[facts["spread_rise_count"]],
                         "%s rising-beta steps" % NUMBERS[facts["spread_rise_count"] + 1]),
            facts, "refuse", "slot 'spread'")
    gain_rate = abs(100 * (1 - facts["gain"] / facts["gain_prev"]))
    prediction_rate = abs(100 * (1 - facts["prediction"] / facts["prediction_prev"]))
    run_doc("mechanism slot's gain rate off",
            replace_once(source, "%.1f%% against" % gain_rate, "%.1f%% against" % (gain_rate + 0.1)),
            facts, "refuse", "slot 'mechanism'")
    run_doc("mechanism slot's prediction rate off",
            replace_once(source, "%.1f%% on step" % prediction_rate,
                         "%.1f%% on step" % (prediction_rate + 0.1)),
            facts, "refuse", "slot 'mechanism'")
    run_doc("mechanism slot's pixel count off",
            replace_once(source, "%d -> %d" % (facts["pixels_first"],
                                               facts["entry"]["density_changed_pixels"]),
                         "%d -> %d" % (facts["pixels_first"] + 1,
                                       facts["entry"]["density_changed_pixels"])),
            facts, "refuse", "slot 'mechanism'")
    run_doc("climb slot's start objective off",
            replace_once(source, "objective %.6f -> %.6f" % (
                             facts["objective_start"], facts["entry"]["own_beta"]["objective_total"]),
                         "objective %.6f -> %.6f" % (
                             facts["objective_start"] + 0.001,
                             facts["entry"]["own_beta"]["objective_total"])),
            facts, "refuse", "slot 'climb'")
    left = plural(facts["remaining"], "left")
    run_doc("remaining slot count bumped",
            replace_once(source, left, plural(facts["remaining"] + 1, "left")),
            facts, "refuse", "slot 'remaining'")
    run_doc("remaining slot line deleted",
            re.sub(r"^ {4}remaining\s{2,}.*\n", "", source, count=1, flags=re.MULTILINE),
            facts, "refuse", "slot block has no 'remaining' line")
    # A line that is there but has lost its count reads as prose and passed until the slot required
    # the phrase: at zero remaining "nothing scheduled" was the whole claim, and nothing read it.
    run_doc("remaining slot's count dropped from the line",
            replace_once(source, left, "nothing scheduled"),
            facts, "refuse", "slot 'remaining'")

    # seconds_total is derived from the entries beside it: each entry's step time plus the
    # seconds_scoring a `--epochs 0` pass recorded on that row. Nothing else here exercises that
    # rule -- the closed epoch-1 record predates it, holding no seconds_scoring and a total
    # 222.07 s above its entries -- so the fixture gives one entry a scoring pass and sums it in.
    # The total is then broken the ways a write goes wrong: the pass left out of the sum, the pass
    # dropped from the entry while the total keeps it, and the pass drifting. The drift is 1 ms,
    # below the prose's rounding and well above the float-order tolerance, so it is refused for a
    # reason of substance rather than noise. Drift is required in both directions: a sum that only
    # added scoring passes could not go the second way, and one that only subtracted could not
    # go the first.
    record = facts["record"]
    step_seconds = sum(float(entry.get("seconds", 0.0)) for entry in record["epochs"])
    scoring = round(0.37 * record["epochs"][-1]["seconds"], 6)
    scored = scored_record(record, scoring)
    total_case("total summed from steps and the scoring pass", scored, "pass")
    total_case("scoring pass recorded, total without it",
               dict(scored, seconds_total=step_seconds), "refuse", "seconds_total is")
    total_case("scoring pass dropped from the entry, total with it",
               dict(scored, epochs=[dict(entry) for entry in record["epochs"]]),
               "refuse", "seconds_total is")
    drifted = [dict(entry) for entry in scored["epochs"]]
    drifted[-1]["seconds_scoring"] = scoring + 0.001
    total_case("scoring pass drifted up by 1 ms", dict(scored, epochs=drifted), "refuse",
               "seconds_total is")
    drifted[-1]["seconds_scoring"] = scoring - 0.001
    total_case("scoring pass drifted down by 1 ms", dict(scored, epochs=drifted), "refuse",
               "seconds_total is")
    total_case("total summed in the entries' reverse order",
               dict(scored, seconds_total=sum(float(entry.get("seconds", 0.0))
                                              + float(entry.get("seconds_scoring", 0.0))
                                              for entry in reversed(scored["epochs"]))),
               "pass")
    total_case("record with no numeric seconds_total",
               dict(scored, seconds_total="30464.191330"), "refuse", "no numeric seconds_total")

    # `total_checks` cannot see a scoring pass: it sums the passes the entries still hold, and
    # an append derives that sum again, so a rerun that replaces step 25's entry with its
    # stepless one drops 222.07 s and the total is a smaller number that still holds. HEAD's
    # copy still says the step was scored, and that is what `history_checks` compares.
    stepless = [dict(entry) for entry in record["epochs"]]
    for entry in stepless:
        if entry["step"] == step:
            entry.pop("seconds_scoring", None)
    rerun = resummed(record, stepless)
    total_case("appended plan's step without its scoring pass", rerun, "pass")
    history_case("record HEAD holds, unchanged", record, record, "pass")
    history_case("appended plan drops step %d's scoring pass" % step, rerun, record, "refuse",
                 "step %d's scoring pass" % step)
    restated = [dict(entry) for entry in record["epochs"]]
    for entry in restated:
        if entry["step"] == step:
            entry["seconds_scoring"] += 0.001
    history_case("scoring pass's seconds restated by 1 ms",
                 resummed(record, restated), record, "pass")
    gone = [dict(entry) for entry in record["epochs"] if entry["step"] != step]
    erased = resummed(record, gone)
    total_case("appended plan's last recorded step dropped", erased, "pass")
    history_case("appended plan drops step %d entirely" % step, erased, record, "refuse",
                 "step %d is gone" % step)
    history_case("no record at HEAD", erased, None, "pass")

    # The rule's other side is the driver that writes the field, and the gate is only half of
    # it: a `fit_own_beta` that stopped storing its timing, or a `write_record` that carried
    # a total instead of deriving one, would leave every case above passing.
    recording_cases(record)

    # Direction is a fact about two numbers, not a word to be trusted: both answers, from hand-made
    # facts, so this holds even in a stretch where every recorded step moves the same way.
    for label, ratio, ratio_prev, want in [
            ("direction with the ratio up", 0.500, 0.400, "rises"),
            ("direction with the ratio down", 0.300, 0.400, "falls"),
            ("direction with the ratio level", 0.400, 0.400, "falls")]:
        got = C.direction({"ratio": ratio, "ratio_prev": ratio_prev})
        ok = got == want
        RESULTS.append((label, ok))
        print("%s %-44s -> %-6s want %r" % ("OK  " if ok else "MISS", label, got, want))

    failed = [label for label, ok in RESULTS if not ok]
    print("\n%d/%d cases behaved%s" % (len(RESULTS) - len(failed), len(RESULTS),
                                       "" if not failed else "; regressed: " + ", ".join(failed)))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
