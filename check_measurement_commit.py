#!/usr/bin/env python3
"""Gate a measurement commit on the numbers it quotes, then push it only if they hold.

`meep/epoch_schedule.py` carries a table and a held-phase slot block that restate the record,
and the commit message restates them again. Recomputing those numbers by hand is what let
"ten falls" through a push: ten held ratios contain nine falls, because the first ratio is the
starting point rather than a fall. This script recomputes every quoted number from the record,
derives the counts arithmetically instead of matching literal text, and refuses on any
mismatch. It also refuses a record whose stored `seconds_total` is not its own entries' step
and recorded scoring seconds, so the total cannot drift from the entries it is derived from.

It also refuses a record that has lost a scoring pass HEAD's copy records. The total
is derived again from the entries, which is what an append does, so a rerun of a
plan that replaces a scored step with a stepless one re-derived a total 222.07 s
smaller while every total check held. The pass is compared with HEAD's copy, which
is the only place a step's scoring is written down.

It also owns the push. `--push` runs `git push` itself after the last check passes, so no
trailing command in a shell chain -- `echo $?`, an `|| true`, a second `&&` -- can carry a run
past a failure. Without `--push` it only reports.

    python check_measurement_commit.py                    # docstring, working tree, HEAD's message
    python check_measurement_commit.py --push             # the same, then push if, and only if, clean
    python check_measurement_commit.py --message-file m   # check a message before it is committed
    python check_measurement_commit.py --step 19          # check an older step than the last

`refusal_matrix.py` breaks one claim at a time and requires this script to refuse it, so a pattern,
a direction word or a count cannot regress unnoticed.

Exit status: 0 every check held (and the push, if asked, succeeded); 1 a check failed and
nothing was pushed; 2 the push itself failed.
"""

import argparse
import ast
import json
import re
import subprocess
import sys

RECORD = "meep/epoch_schedule_epoch01_10px.json"
SOURCE = "meep/epoch_schedule.py"

WORDS = dict(zip(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four "
    "twenty-five".split(),
    list(range(1, 26))))


# The counts read back the other way (9 -> "nine"), for slot prose that writes them as words.
NUMBERS = {value: word for word, value in WORDS.items()}


def count_phrase(n, tail):
    """A count the way the slot prose writes it: "one step left", "0 steps left"."""
    return "%s step%s %s" % (NUMBERS.get(n, n), "" if n == 1 else "s", tail)


def norm(text):
    """Collapse whitespace and price exponents so "1.563e-02" and "1.563e-2" compare equal."""
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"e([+-])0*(\d)", r"e\1\2", text)


def number(token):
    """The value of a count token, whether written as a word or a numeral."""
    token = token.lower()
    if token.isdigit():
        return int(token)
    return WORDS.get(token)


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def previous_record(path):
    """HEAD's copy of the record, or None when HEAD holds none to compare against."""
    shown = subprocess.run(["git", "show", "HEAD:%s" % path.replace("\\", "/")],
                           capture_output=True, text=True)
    if shown.returncode != 0:
        return None
    try:
        return json.loads(shown.stdout)
    except json.JSONDecodeError:
        return None


def runs(entries):
    """Maximal runs of steps sharing beta and lr, longest first."""
    found, start = [], 0
    for index in range(1, len(entries) + 1):
        if index == len(entries) or (entries[index]["beta"], entries[index]["lr"]) != (
                entries[start]["beta"], entries[start]["lr"]):
            found.append(entries[start:index])
            start = index
    return sorted(found, key=lambda run: (-len(run), run[0]["step"]))


def derive(record, epochs):
    """Everything the prose could quote, computed from the record alone."""
    entries = sorted(record["epochs"], key=lambda entry: entry["step"])
    step = entries[-1]["step"]
    gain = {entry["step"]: entry["own_beta"]["objective_total"] - entry["objective_total"]
            for entry in entries}
    ratio = {s: gain[s] / by_step(entries)[s]["first_order_prediction"] for s in gain}
    held_run = runs(entries)[0]
    held = [entry["step"] for entry in held_run]
    falls = [(s, 100 * (1 - ratio[s] / ratio[s - 1])) for s in held[1:] if ratio[s] < ratio[s - 1]]
    facts = {
        "steps": [entry["step"] for entry in entries],
        "step": step,
        "entry": entries[-1],
        "gain": gain[step],
        "prediction": entries[-1]["first_order_prediction"],
        "ratio": ratio[step],
        "held": held,
        "falls": falls,
        "remaining": epochs - step,
    }
    if len(held) > 1:
        facts["ratio_first"] = ratio[held[0]]
        # The slot block's endpoints are the held run's, not the latest step's: once the anneal
        # starts those are different ratios, and pairing this step's with the held run's last
        # step would be a number no step ever had.
        facts["ratio_last"] = ratio[held[-1]]
        facts["fall_min"] = min(pct for _, pct in falls)
        facts["fall_max"] = max(pct for _, pct in falls)
        first = by_step(entries)[held[0]]
        facts["held_start"] = held[0]
        facts["pixels_first"] = first["density_changed_pixels"]
        facts["grey_first"] = first["density"]["fraction_grey"]
        facts["objective_start"] = first["own_beta"]["objective_total"]
        facts["gradient_start"] = first["gradient_norm"]
        compared = held[1:] or held
        facts["spread_low"] = min(ratio[s] for s in compared)
        facts["spread_high"] = max(ratio[s] for s in compared)
        earlier = [s for s in (entry["step"] for entry in entries) if s < held[0]]
        facts["spread_rise_count"] = len(earlier)
        facts["spread_rise_low"] = min(ratio[s] for s in earlier) if earlier else None
        facts["spread_rise_high"] = max(ratio[s] for s in earlier) if earlier else None
    if step - 1 in ratio:
        facts["ratio_prev"] = ratio[step - 1]
        facts["gain_prev"] = gain[step - 1]
        facts["prediction_prev"] = by_step(entries)[step - 1]["first_order_prediction"]
        facts["pixels_prev"] = by_step(entries)[step - 1]["density_changed_pixels"]
        facts["gradient_prev"] = by_step(entries)[step - 1]["gradient_norm"]
    return facts


def by_step(entries):
    return {entry["step"]: entry for entry in entries}


def arithmetic(node, known):
    """Evaluate a module-level constant expression made of numbers and other constants."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in known:
        return known[node.id]
    if isinstance(node, ast.BinOp):
        left, right = arithmetic(node.left, known), arithmetic(node.right, known)
        return {ast.Add: left.__add__, ast.Sub: left.__sub__,
                ast.Mult: left.__mul__, ast.Div: left.__truediv__}[type(node.op)](right)
    raise KeyError(ast.dump(node))


def epochs_constant(source_text):
    """The schedule's step budget, read from the module without importing the driver."""
    known = {}
    for node in ast.parse(source_text).body:
        if not isinstance(node, ast.Assign):
            continue
        target, value = node.targets[0], node.value
        if isinstance(target, ast.Name):
            pairs = [(target.id, value)]
        elif isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) \
                and len(target.elts) == len(value.elts):
            pairs = [(t.id, v) for t, v in zip(target.elts, value.elts) if isinstance(t, ast.Name)]
        else:
            continue
        for name, expression in pairs:
            try:
                known[name] = arithmetic(expression, known)
            except KeyError:
                known.pop(name, None)
    if not isinstance(known.get("EPOCHS"), (int, float)):
        raise SystemExit("%s has no module-level EPOCHS that resolves to a number, so the "
                         "remaining steps cannot be derived" % SOURCE)
    return int(known["EPOCHS"])


def total_checks(record, failures):
    """The stored total must be the entries' step and recorded scoring seconds, summed.

    `write_record` derives `seconds_total` that way on every write: each entry's `seconds`,
    plus `seconds_scoring` where a `--epochs 0` pass scored that row's map without taking a
    step. A total that is anything else did not come from the entries beside it. It is step
    time plus those scoring passes, not a run's wall clock -- setup, printing and anything
    done outside a step are not counted. The closed epoch-1 record predates this accounting
    and sits 222.07 s above its entries, one four-solve map-scoring pass it never recorded --
    reported here rather than repaired, because it is what that run measured. The tolerance is
    float summation order, nothing else.
    """
    entries = record.get("epochs", [])
    if not isinstance(record.get("seconds_total"), (int, float)):
        failures.append("record has no numeric seconds_total to check against its entries")
        return 0
    total = float(record["seconds_total"])
    summed = sum(float(entry.get("seconds", 0.0)) + float(entry.get("seconds_scoring", 0.0))
                 for entry in entries)
    if abs(total - summed) > 1e-9 * max(1.0, abs(summed)):
        failures.append("seconds_total is %.6f s, the %d entries' steps and recorded scorings "
                        "sum to %.6f s (off by %+.6f s)"
                        % (total, len(entries), summed, total - summed))
    return len(entries)


def history_checks(record, previous, failures):
    """A scoring pass an earlier committed record holds must still be on its step.

    `total_checks` cannot see this: it sums the passes the entries hold, and an append derives
    that sum from the entries again. Appending a rerun of the 25-step plan replaced step 25's
    entry with the rerun's stepless one, and 222.07 s of a `--epochs 0` pass went with it: the
    total came out 222.07 s smaller and every total check held, because the pass was never a
    number the entries stored, only a thing the record had. HEAD's copy still says the step was
    scored, so the pass is compared with that. A step that is gone, or one that no longer
    carries `seconds_scoring`, is refused here; seconds that changed are the record's to
    restate, and a record HEAD does not hold has nothing that could have been dropped.
    """
    if previous is None:
        return 0
    was = {entry["step"]: float(entry["seconds_scoring"])
           for entry in previous.get("epochs", []) if "seconds_scoring" in entry}
    now = {entry["step"]: entry for entry in record.get("epochs", [])}
    total = record.get("seconds_total")
    shown = "%.6f s" % total if isinstance(total, (int, float)) else "not a number"
    for step in sorted(was):
        entry = now.get(step)
        if entry is None:
            failures.append("step %d is gone from the record, and its scoring pass of %.6f s "
                            "with it: the total is %s, derived from the entries that remain"
                            % (step, was[step], shown))
        elif "seconds_scoring" not in entry:
            failures.append("step %d's scoring pass of %.6f s is gone from its entry: the "
                            "total is %s, derived without it" % (step, was[step], shown))
    return len(was)


TABLE_ROW = re.compile(
    r"^ +(\d+)\s+([\d.]+)\s+([+-][\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.e-]+)$", re.MULTILINE)


def table_checks(source_text, facts, failures):
    rows = TABLE_ROW.findall(source_text)
    checked, record = 0, facts["table"]
    for row in rows:
        step, beta, predicted, measured, ratio, gradient = row
        step = int(step)
        want = record.get(step)
        if want is None:
            failures.append("docstring table row %d is not in the record" % step)
            continue
        got = (float(beta), float(predicted), float(measured), float(ratio), float(gradient))
        if any(abs(a - b) > 5e-9 * max(1, abs(a)) for a, b in zip(got, want)):
            failures.append("docstring table row %d: %r, record gives %r" % (step, got, want))
        checked += 1
    if checked != len(record):
        failures.append("docstring table has %d rows, record has %d" % (checked, len(record)))
    return checked


def slots(source_text):
    block, current = {}, None
    for line in source_text.splitlines():
        match = re.match(r"^ {4}(ratio|spread|mechanism|climb|remaining)\s{2,}(.*)$", line)
        if match:
            current = match.group(1)
            block[current] = match.group(2)
        elif current and re.match(r"^ {12,}\S", line):
            block[current] += " " + line.strip()
        else:
            current = None
    return {name: norm(text) for name, text in block.items()}


def quoted_numbers(facts):
    """The strings a step's prose must restate, each formatted as the prose writes it."""
    step, entry = facts["step"], facts["entry"]
    quoted = [
        ("ratio", "%.3f" % facts["ratio"]),
        ("ratio change", "%.1f%%" % abs(100 * (1 - facts["ratio"] / facts["ratio_prev"]))),
        ("gain", "%+.6f" % facts["gain"]),
        ("prediction", "%+.6f" % facts["prediction"]),
        ("gain rate", "%.1f%%" % abs(100 * (1 - facts["gain"] / facts["gain_prev"]))),
        ("prediction rate", "%.1f%%" % abs(100 * (1 - facts["prediction"] / facts["prediction_prev"]))),
        ("objective in", "%.6f" % entry["objective_total"]),
        ("objective out", "%.6f" % entry["own_beta"]["objective_total"]),
        ("pixels", str(entry["density_changed_pixels"])),
        ("pixel drop", "%.1f%%" % (100 * (1 - entry["density_changed_pixels"] / facts["pixels_prev"]))),
        ("gradient", "%.3e" % entry["gradient_norm"]),
        ("gradient drop", "%.1f%%" % (100 * (1 - entry["gradient_norm"] / facts["gradient_prev"]))),
        ("grey", "%.3f" % entry["density"]["fraction_grey"]),
        ("seconds total", "%.1f s" % facts["record"]["seconds_total"]),
        ("step seconds", "%.0f s" % entry["seconds"]),
        ("source map", "step%d.npz" % (step - 1)),
        ("beta", "beta %.3f" % entry["beta"]),
        ("lr", "lr %s" % ("%g" % entry["lr"])),
    ]
    if len(facts["held"]) > 1:
        quoted += [
            ("spread", "%.2f-%.2f" % (facts["spread_low"], facts["spread_high"])),
            ("pixels before", str(facts["pixels_first"])),
            ("grey before", "%.3f" % facts["grey_first"]),
        ]
    return quoted


def slot_checks(source_text, facts, failures):
    block = slots(source_text)
    if not block:
        failures.append("no held-phase slot block found in %s" % SOURCE)
        return
    first, last = facts["held"][0], facts["held"][-1]
    want = {
        "ratio": ["%.3f at step %d" % (facts["ratio_first"], first),
                  "%.3f at step %d" % (facts["ratio_last"], last),
                  "%.1f%%-%.1f%%" % (facts["fall_min"], facts["fall_max"])],
        "spread": ["%.2f-%.2f" % (facts["spread_low"], facts["spread_high"]),
                   "%.3f-%.3f" % (facts["spread_rise_low"], facts["spread_rise_high"])
                   if facts["spread_rise_low"] is not None else "%.2f-%.2f" % (0, 0),
                   # the rising-beta count is prose in this slot, and it sat at "ten" for nine steps
                   "%s rising-beta steps" % NUMBERS.get(facts.get("spread_rise_count"), "")
                   if facts.get("spread_rise_count") else ""],
        "mechanism": ["%.1f%% against %.1f%% on step" % (
                          abs(100 * (1 - facts["gain"] / facts["gain_prev"])),
                          abs(100 * (1 - facts["prediction"] / facts["prediction_prev"]))),
                      str(facts["pixels_first"]), str(facts["entry"]["density_changed_pixels"]),
                      "%.3f" % facts["grey_first"], "%.3f" % facts["entry"]["density"]["fraction_grey"],
                      "%.1f%% a step" % (100 * (1 - facts["entry"]["density_changed_pixels"] / facts["pixels_prev"]))],
        "climb": ["%.6f" % facts["objective_start"], "%.6f" % facts["entry"]["own_beta"]["objective_total"],
                  "%.3e" % facts["gradient_start"], "%.3e" % facts["entry"]["gradient_norm"]],
        # The line has to be there and state the count: a deleted remaining line dropped its counts
        # out of the check without saying so, and at zero remaining an emptied line ("nothing
        # scheduled") left no token for the count claims to read, so the smallest count was the one
        # nothing checked.
        "remaining": [count_phrase(facts["remaining"], "left")],
    }
    for name, strings in want.items():
        if name not in block:
            failures.append("slot block has no %r line" % name)
            continue
        for string in strings:
            if norm(string) not in norm(block[name]):
                failures.append("slot %r does not quote %r" % (name, string))
    count_checks(block.get("remaining", ""), facts, failures, where="slot 'remaining'")
    count_checks(block.get("ratio", ""), facts, failures, where="slot 'ratio'")
    count_checks(block.get("spread", ""), facts, failures, where="slot 'spread'")


# Each claim names a count word (or numeral) beside a keyword, and the count the record
# derives for it. Adding a phrase here is how a new kind of claim becomes checkable.
# A count word is hyphenated from twenty-one up (WORDS already holds them), so the token is
# [\w-]+, not \w+: "twenty-one steps in all" read as "one" until step 21 needed it.
CLAIMS = [
    (r"([\w-]+|\d+)\s+falls\b", "falls", lambda f: len(f["falls"])),
    (r"([\w-]+|\d+)\s+steps\s+measured", "steps measured", lambda f: len(f["held"])),
    (r"([\w-]+|\d+)\s+held\s+steps?\b", "held steps", lambda f: len(f["held"])),
    # singular at the last step: the slot block writes "one step left", and a plural-only
    # pattern would leave that count unmatched exactly when it is smallest.
    (r"([\w-]+|\d+)\s+steps?\s+in\s+all", "steps in all", lambda f: f["remaining"]),
    (r"([\w-]+|\d+)\s+steps?\s+left", "steps left", lambda f: f["remaining"]),
    (r"(?:records?|holds)\s+([\w-]+|\d+)\s+steps", "recorded steps", lambda f: len(f["steps"])),
    (r"([\w-]+|\d+)\s+rising-beta\s+steps", "rising-beta steps", lambda f: f["spread_rise_count"]),
]


def count_checks(text, facts, failures, where):
    text = norm(text)
    for pattern, label, want in CLAIMS:
        for token in re.findall(pattern, text):
            value, expected = number(token), want(facts)
            if value is None:  # prose, not a count claim: "the ratio falls" is not "ten falls"
                continue
            if value != expected:
                failures.append("%s: says %r for %s, the record gives %d (steps %s)" % (
                    where, token, label, expected, facts["held"] if "held" in label or "measured" in label else facts["steps"]))


# A presence check cannot see a wrong-but-plausible value: "ratio falls to 0.355" quotes a real
# ratio, just not this step's. These claims read the value out of the sentence and compare it.
# Direction is a fact too: once the anneal starts the ratio can rise, so a step that rises and says
# "falls" is refused, and the word is recomputed from the two ratios rather than taken on trust.
def direction(facts):
    """The verb the ratio's own two values earn."""
    return "rises" if facts["ratio"] > facts["ratio_prev"] else "falls"


POSITIONAL = [
    (r"ratio (falls|rises) to (\d+(?:\.\d+)?)", "ratio",
     lambda f: (direction(f), "%.3f" % f["ratio"])),
    (r"(\d+(?:\.\d+)?)% (below|above) step (\d+)'s (\d+(?:\.\d+)?)", "change against the previous step",
     lambda f: ("%.1f" % abs(100 * (1 - f["ratio"] / f["ratio_prev"])),
                "below" if direction(f) == "falls" else "above", str(f["step"] - 1),
                "%.3f" % f["ratio_prev"])),
    (r"gain of ([+-]\d+(?:\.\d+)?) against ([+-]\d+(?:\.\d+)?) predicted", "gain and prediction",
     lambda f: ("%+.6f" % f["gain"], "%+.6f" % f["prediction"])),
    (r"touched (\d+) of (\d+) pixels", "pixels touched", lambda f: (str(f["entry"]["density_changed_pixels"]), "22500")),
    # the decimal point is required: without it "2e767" would be scraped out of a commit hash
    (r"\\|g_rho\\|[^.]*?(\d+\.\d+e[-+]?\d+)", "gradient", lambda f: ("%.3e" % f["entry"]["gradient_norm"],)),
    (r"climbs to (\d+(?:\.\d+)?)", "objective after the step", lambda f: ("%.6f" % f["entry"]["own_beta"]["objective_total"],)),
]


def positional_checks(text, facts, failures, where):
    body = norm(text)
    for pattern, label, want in POSITIONAL:
        matches = re.findall(pattern, body)
        if not matches:
            failures.append("%s: no %s claim to check" % (where, label))
            continue
        expected = want(facts)
        for match in matches:
            got = match if isinstance(match, tuple) else (match,)
            if tuple(norm(value) for value in got) != tuple(norm(value) for value in expected):
                failures.append("%s: %s says %r, the record gives %r" % (where, label, got, expected))


def number_checks(text, facts, failures, where, required):
    body = norm(text)
    for label, string in quoted_numbers(facts):
        if norm(string) not in body:
            failures.append("%s: does not quote %s %r" % (where, label, string))
    if required:
        positional_checks(text, facts, failures, where)
        count_checks(text, facts, failures, where=where)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", default=RECORD)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--message-file", help="check this message instead of HEAD's")
    parser.add_argument("--step", type=int, help="check this step instead of the last in the record")
    parser.add_argument("--push", action="store_true", help="push after the checks pass")
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--force-with-lease", action="store_true",
                        help="push with --force-with-lease=<branch>:<current remote head>")
    return parser.parse_args(argv)


def head_message(message_file):
    if message_file:
        with open(message_file, encoding="utf-8") as handle:
            return handle.read()
    return subprocess.run(["git", "log", "-1", "--format=%B"], capture_output=True,
                          text=True, check=True).stdout


def run_push(args):
    """Push after the checks passed, and prove the remote landed on this commit."""
    command = ["git", "push"]
    if args.force_with_lease:
        remote_head = subprocess.run(["git", "ls-remote", args.remote, "-h",
                                      "refs/heads/%s" % args.branch],
                                     capture_output=True, text=True, check=True).stdout.split()[0]
        command.append("--force-with-lease=%s:%s" % (args.branch, remote_head))
    command += [args.remote, args.branch]
    print("pushing: %s" % " ".join(command))
    pushed = subprocess.run(command)
    if pushed.returncode != 0:
        print("FAIL push exited %d" % pushed.returncode)
        return 2
    remote_head = subprocess.run(["git", "ls-remote", args.remote, "-h",
                                  "refs/heads/%s" % args.branch],
                                 capture_output=True, text=True, check=True).stdout.split()[0]
    local = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                           check=True).stdout.strip()
    if remote_head != local:
        print("FAIL remote %s is %s, local HEAD is %s" % (args.branch, remote_head, local))
        return 2
    print("ok   remote %s == local HEAD %s" % (args.branch, local[:12]))
    return 0


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    loaded = load(args.record)
    record = loaded
    with open(args.source, encoding="utf-8") as handle:
        source_text = handle.read()
    entries = sorted(record["epochs"], key=lambda entry: entry["step"])
    if args.step is not None:
        if args.step not in by_step(entries):
            raise SystemExit("step %d is not in the record" % args.step)
        record = dict(record, epochs=[entry for entry in entries if entry["step"] <= args.step])
    facts = derive(record, epochs_constant(source_text))
    facts["record"] = record
    facts["table"] = {
        entry["step"]: (round(entry["beta"], 3), round(entry["first_order_prediction"], 6),
                        round(entry["own_beta"]["objective_total"] - entry["objective_total"], 6),
                        round((entry["own_beta"]["objective_total"] - entry["objective_total"])
                              / entry["first_order_prediction"], 3),
                        float("%.3e" % entry["gradient_norm"]))
        for entry in record["epochs"]}
    failures = []

    # Checked on the record as it is on disk, before `--step` narrows it to the steps one
    # message can quote: the total covers every entry the record holds, not a prefix of them.
    entries_checked = total_checks(loaded, failures)
    print("record total: checked against %d entries' step and scoring seconds" % entries_checked)
    rows = table_checks(source_text, dict(facts), failures)
    print("ok   docstring table: %d rows rebuilt from the record" % rows
          if not failures else "docstring table: see failures")

    # After the table's own line, so a dropped pass is not reported as a table failure: the
    # docstring can be right about every row while the record has lost 222.07 s.
    previous = previous_record(args.record)
    if previous is None:
        print("ok   history: HEAD holds no copy of %s to compare against" % args.record)
    else:
        kept = history_checks(loaded, previous, failures)
        print("ok   history: %d scoring pass(es) HEAD holds are still on their steps" % kept)
    number_checks(head_message(args.message_file), facts, failures, where="commit message", required=True)
    print("commit message: %d numbers and %d kinds of count recomputed" % (
        len(quoted_numbers(facts)), len(CLAIMS)))
    slot_checks(source_text, facts, failures)
    print("docstring slots: ratio, spread, mechanism, climb, remaining checked")
    count_pattern = re.compile(r"([\w-]+|\d+)\s+steps\s+are\s+measured\s+\(steps (\d+)-(\d+)\)")
    match = count_pattern.search(norm(source_text))
    if not match:
        failures.append("docstring has no '<n> steps are measured (steps A-B)' count line")
    else:
        if number(match.group(1)) != len(facts["steps"]):
            failures.append("docstring says %r steps are measured, the record holds %d"
                            % (match.group(1), len(facts["steps"])))
        if (int(match.group(2)), int(match.group(3))) != (facts["steps"][0], facts["step"]):
            failures.append("docstring count line spans steps %s-%s, the record spans %d-%d"
                            % (match.group(2), match.group(3), facts["steps"][0], facts["step"]))

    if failures:
        print("\nREFUSED: %d check(s) failed -- nothing was pushed." % len(failures))
        for failure in failures:
            print("  - %s" % failure)
        return 1
    print("\nstep %d: ratio %.3f, %d held steps, %d falls, %d steps left"
          % (facts["step"], facts["ratio"], len(facts["held"]), len(facts["falls"]), facts["remaining"]))
    if args.push:
        return run_push(args)
    print("ok   every check held (no push asked for)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
