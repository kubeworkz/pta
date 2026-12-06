"""The process-variation margin has to be arithmetic, not vibes.

Each test pins one link in the chain: ``lambda/Q`` linewidth, ``lambda*dn/n_g`` resonance
shift, the Lorentzian drop penalty at the window, the heater power for a given shift, and the
quadrature sum the report divides by the linewidth. The last one pins the finding itself --
the nominal design survives a shuttle only because the trimmers exist -- so a change to the
sensitivities cannot quietly turn a 2.5 mW trim budget into a comfortable one.

The doc tests read what `docs/compact-model.md` quotes straight out of the document -- §5.7's
budget row, the π per 2.5 mW that §6 and §12 call the efficiency, and §12's margin -- and
compare it with the configuration field, `variation.HEATER_MW_PER_PI` and `metrics.evaluate`
on the shipped config, so a change to a sensitivity, a tolerance or the nominal fails there
instead of leaving the doc claiming a number nothing produces -- the same contract
`test_metrics.py` holds the ENOB and TOPS/W to.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from conftest import COMPACT_MODEL, CONFIG_PATH, ROOT, doc_section
from pta import metrics, variation
from pta.cli import main
from pta.config import AcceleratorConfig, load_config

PROCESS_PATH = ROOT / "configs" / "process.yaml"

# The claims §12 makes in prose. Parsing them instead of restating them is what makes the
# test a drift guard: it fails whether the model or the sentence moves.
_QUADRATURE = re.compile(
    r"add in quadrature: \*\*(?P<sigma>[-\d.]+) nm, (?P<linewidths>[-\d.]+) linewidths at 1σ"
    r"\*\*; worst-case sum (?P<worst>[-\d.]+) nm"
)
#: The yardstick: a linewidth in pm, and how many of them a comb step spans.
_YARDSTICK = re.compile(
    r"has a \*\*(?P<fwhm>[-\d.]+) pm\*\* linewidth, so a 5 nm comb step is "
    r"\*\*(?P<grid>[-\d.]+) linewidths\*\*"
)
#: The per-unit table, one row per row name, in the order §12 lists them.
_PER_UNIT = {
    "width": re.compile(
        r"\| 1 nm of waveguide width \| (?P<shift>[-\d.]+ nm|[-\d.]+ pm) \| (?P<linewidths>[-\d.]+) \|"
    ),
    "t_sin": re.compile(
        r"\| 1 nm of SiN thickness \| (?P<shift>[-\d.]+ nm|[-\d.]+ pm) \| (?P<linewidths>[-\d.]+) \|"
    ),
    "t_tfln": re.compile(
        r"\| 1 nm of TFLN thickness \| (?P<shift>[-\d.]+ nm|[-\d.]+ pm) \| (?P<linewidths>[-\d.]+) \|"
    ),
    "index": re.compile(
        r"\| 1e-3 uniform effective index \| (?P<shift>[-\d.]+ nm|[-\d.]+ pm) \| (?P<linewidths>[-\d.]+) \|"
    ),
    "temperature": re.compile(
        r"\| 1 K of die temperature \| (?P<shift>[-\d.]+ nm|[-\d.]+ pm) \| (?P<linewidths>[-\d.]+) \|"
    ),
}
_WIDTH_SHARE = re.compile(r"Width dominates, (?P<linewidths>[-\d.]+) of the [-]?[\d.]+ linewidths")
_TRIM = re.compile(
    r"(?P<median>[-\d.]+) mW \(median\) and (?P<p99>[-\d.]+) mW at the 99th percentile, "
    r"against the (?P<budget>[-\d.]+) mW per trimmer"
)
#: §5.7's knob table prints the budget and the heater count in its value column.
_BUDGET_ROW = re.compile(
    r"\| `trim_budget_mw` \| (?P<budget>[-\d.]+) per trimmer, "
    r"`2NK \+ 3N = (?P<heaters>\d+)` heaters \|"
)
#: The efficiency is the *other* 2.5 mW: "a nominal π per 2.5 mW", never the budget.
_MW_PER_PI = re.compile(
    r"π`?\s*(?:of\s+)?(?:phase\s+)?per\s*`?(?P<mw>[-\d.]+)\s*mW`?"
)
# Anchored to the bullet: "tuned:" alone also matches inside "untuned:".
_UNTUNED = re.compile(r"^- untuned: \*\*(?P<percent>[-\d.]+) %\*\*", re.M)
_TUNED = re.compile(r"^- tuned: \*\*(?P<percent>[-\d.]+) %\*\*", re.M)


def _pm_or_nm(value: str) -> float:
    """The table mixes units for readability; a pinned test needs one."""
    if value.endswith(" pm"):
        return float(value[:-3]) * 1e-3
    if value.endswith(" nm"):
        return float(value[:-3])
    return float(value)


def _documented_margin() -> dict[str, dict[str, float]]:
    """The numbers §12 states, parsed from the doc's own sentences."""
    text = COMPACT_MODEL.read_text(encoding="utf-8")
    assert "## 12. Process variation" in text, "§12 is where the margin is quoted"
    section = text[text.index("## 12. Process variation") :]

    # The prose is wrapped, so a sentence can break anywhere: match against one long line.
    single = re.sub(r"\s+", " ", section)
    found: dict[str, dict[str, float]] = {}
    for label, pattern in (
        ("yardstick", _YARDSTICK),
        ("quadrature", _QUADRATURE),
        ("width_share", _WIDTH_SHARE),
        ("trim", _TRIM),
        *((name, pattern) for name, pattern in _PER_UNIT.items()),
    ):
        match = pattern.search(single)
        assert match is not None, f"§12 no longer states the {label} numbers: {pattern.pattern!r}"
        found[label] = {name: _pm_or_nm(value) for name, value in match.groupdict().items()}
    # The two bullets are anchored to their line start, so they read the raw section.
    for label, pattern in (("untuned", _UNTUNED), ("tuned", _TUNED)):
        match = pattern.search(section)
        assert match is not None, f"§12 no longer states the {label} numbers: {pattern.pattern!r}"
        found[label] = {name: float(value) for name, value in match.groupdict().items()}
    return found


def test_linewidth_is_the_ring_q(cfg):
    fwhm = variation.fwhm_nm(cfg)
    np.testing.assert_allclose(
        fwhm, np.asarray(cfg.wavelengths_um) * 1e3 / cfg.ring_q, rtol=0.0, atol=0.0
    )
    # Q = 20000 at 1550 nm is a 77.5 pm channel: far narrower than the 5 nm line spacing.
    assert fwhm[1] == pytest.approx(0.0775, abs=1e-4)


def test_resonance_shift_is_lambda_times_the_index_change_over_the_group_index(cfg):
    shift = variation.detuning_nm(cfg, np.array([1e-3]))
    np.testing.assert_allclose(
        shift[0],
        np.asarray(cfg.wavelengths_um) * 1e3 * 1e-3 / variation.N_GROUP,
        rtol=0.0,
        atol=0.0,
    )
    # Doubling the index change doubles the shift, on every line.
    np.testing.assert_allclose(variation.detuning_nm(cfg, np.array([2e-3]))[0], 2 * shift[0])


def test_the_window_costs_about_one_db(cfg):
    fwhm = variation.fwhm_nm(cfg)
    penalty = variation.drop_penalty_db(variation.WINDOW_FWHM * fwhm, fwhm)
    np.testing.assert_allclose(penalty, 0.969, atol=1e-3)
    # Half a linewidth is the 3 dB point, which is why the window is a quarter of one.
    assert variation.drop_penalty_db(0.5 * fwhm, fwhm)[0] == pytest.approx(3.0103, abs=1e-3)


def test_tuning_power_scales_with_shift_and_with_efficiency(cfg):
    fwhm = variation.fwhm_nm(cfg)
    one = variation.tuning_power_mw(cfg, variation.WINDOW_FWHM * fwhm)
    two = variation.tuning_power_mw(cfg, 2.0 * variation.WINDOW_FWHM * fwhm)
    np.testing.assert_allclose(two, 2.0 * one, rtol=1e-12)
    # A trimmer at 80 % of the nominal pi per 2.5 mW needs 1/0.8 of the power.
    weak = variation.tuning_power_mw(cfg, variation.WINDOW_FWHM * fwhm, 0.8)
    np.testing.assert_allclose(weak, one / 0.8, rtol=1e-12)
    # One linewidth of pull is a few mW at Q = 20000, i.e. within a trimmer's range.
    assert 0.0 < variation.tuning_power_mw(cfg, fwhm)[0] < 10.0


def test_width_dominates_and_the_knobs_add_in_quadrature(cfg):
    report = variation.report(cfg)
    per_knob = report["detuning"]["per_knob_nm"]
    assert max(per_knob, key=per_knob.get) == "wg_width"
    values = list(per_knob.values())
    rss = report["detuning"]["rss_sigma_nm"]
    assert max(values) < rss < sum(values)
    assert rss == pytest.approx(float(np.sqrt(np.sum(np.square(values)))), rel=1e-12)
    # The 10 nm width sigma is the one to attack first: it is more than half the total.
    assert per_knob["wg_width"] > 0.5 * rss


def test_a_nominal_design_needs_the_trimmers_and_the_report_says_so(cfg):
    nominal = variation.report(cfg)
    assert nominal["yield"]["pre_tuning"] < 0.05, "no untrimmed ring survives 10 nm of width error"
    assert nominal["yield"]["post_tuning"] > 0.9, "the trimmers are what make it manufacturable"
    assert nominal["tuning"]["p50_mw"] < nominal["tuning"]["p99_mw"]

    perfect = variation.report(
        cfg,
        variation=variation.Variation(
            t_sin_nm=0.0,
            t_tfln_nm=0.0,
            wg_width_nm=0.0,
            index=0.0,
            laser_grid_nm=0.0,
            temperature_k=0.0,
        ),
    )
    assert perfect["detuning"]["rss_sigma_nm"] == 0.0
    assert perfect["tuning"]["p99_mw"] == 0.0
    assert perfect["tuning"]["headroom"] is None, "nothing to trim is not infinite JSON"
    assert perfect["yield"]["pre_tuning"] == 1.0
    assert perfect["yield"]["post_tuning"] == 1.0
    assert perfect["yield"]["z_pre_tuning"] is None
    assert perfect["yield"]["z_post_tuning"] is None


def test_yield_and_percentiles_are_the_closed_form(cfg):
    """No draws: the yield is `2*Phi(t) - 1` and the percentiles are multiples of sigma."""
    report = variation.report(cfg)
    sigma = report["detuning"]["sigma_nm"]
    per_nm = report["tuning"]["mw_per_nm"]
    fwhm = report["fwhm_nm"]

    # sigma is the worst line's own sigma, and the window is a quarter of its linewidth.
    assert report["detuning"]["sigma_over_fwhm"] == pytest.approx(
        sigma / fwhm[-1], rel=1e-12
    )
    window = variation.WINDOW_FWHM * fwhm[-1]
    expected = 2.0 * 0.5 * (1.0 + math.erf((window / sigma) / math.sqrt(2.0))) - 1.0
    assert report["yield"]["pre_tuning"] == pytest.approx(expected, abs=1e-15)
    assert report["yield"]["z_pre_tuning"] == pytest.approx(window / sigma, rel=1e-12)

    assert report["tuning"]["p50_mw"] == pytest.approx(
        variation.Z_P50_FOLDED * sigma * per_nm, rel=1e-12
    )
    assert report["tuning"]["p99_mw"] == pytest.approx(
        variation.Z_P99 * sigma * per_nm, rel=1e-12
    )
    # 2.576 sigma is where a folded normal leaves 1 % outside, by definition.
    assert 2.0 * variation.folded_fraction(variation.Z_P99) - 1.0 == pytest.approx(
        0.98, abs=2e-3
    )

    # The trim budget is derated by the efficiency 1 sigma, not sampled.
    assert report["tuning"]["budget_effective_mw"] == pytest.approx(
        report["tuning"]["budget_mw"] * (1.0 - variation.Variation().heater_efficiency)
    )
    # Same inputs, same numbers: there is nothing left to seed.
    assert metrics.evaluate(cfg)["variation"] == metrics.evaluate(cfg)["variation"]


def test_the_trim_budget_is_a_configuration_field(cfg):
    """One number for the energy table and for the margin, and the report says where it came
    from. The layout draws heaters at nominal geometry and reads none of this.
    """
    assert cfg.trim_budget_mw == 2.5
    assert metrics.link_parameters(cfg).heater_mw == cfg.trim_budget_mw

    heaters = 2 * cfg.N * cfg.K + 3 * cfg.N
    shipped = metrics.evaluate(cfg)
    generous = metrics.evaluate(cfg.with_overrides(trim_budget_mw=5.0))

    assert shipped["power_w"]["thermal_tuning"] == pytest.approx(heaters * 2.5e-3)
    assert generous["power_w"]["thermal_tuning"] == pytest.approx(heaters * 5.0e-3)
    tuning = shipped["variation"]["tuning"]
    assert tuning["budget_mw"] == 2.5
    assert tuning["budget_source"] == "configuration: trim_budget_mw"
    assert generous["variation"]["tuning"]["budget_mw"] == 5.0
    # A bigger budget is a better tuned yield: the margin reads the same field the table does.
    assert (
        generous["variation"]["yield"]["post_tuning"]
        > shipped["variation"]["yield"]["post_tuning"]
    )
    # An explicit budget is still honoured, but the report no longer claims the configuration.
    assert variation.report(cfg, heater_mw=5.0)["tuning"]["budget_source"] == (
        "caller-supplied budget"
    )
    with pytest.raises(ValueError, match="trim_budget_mw"):
        cfg.with_overrides(trim_budget_mw=0.0).validate()


def test_pareto_sweep_skips_the_margin(cfg):
    """A sweep is thousands of design points; one margin report is the deliverable."""
    points = metrics.pareto_sweep(cfg, sizes=(4,), channels=(3,), laser_mw=(4.0,))
    assert points
    assert all("variation" not in point for point in points)
    assert "variation" not in metrics.evaluate(cfg, variation=False)


def test_section_12_quotes_the_model():
    """§12's margin is `metrics.evaluate`'s output, so the two cannot drift apart.

    The document rounds (2 decimal places, whole linewidths, one decimal on the percentages),
    so each comparison allows the rounding and nothing more.
    """
    documented = _documented_margin()
    cfg = load_config(CONFIG_PATH)
    # The doc quotes the numbers the *shipped card* produces, so name it instead of letting
    # the report pick up whatever file the working directory happens to hold.
    card = variation.load_process(PROCESS_PATH)
    report = metrics.evaluate(cfg, process=card)["variation"]
    detuning, tuning, life = report["detuning"], report["tuning"], report["yield"]
    assert report["assumptions"]["source"] == str(PROCESS_PATH)

    # The yardstick comes first in §12 and does not depend on any coefficient.
    fwhm_pm = float(np.mean(report["fwhm_nm"])) * 1e3
    assert documented["yardstick"]["fwhm"] == pytest.approx(fwhm_pm, abs=0.06)
    # §12 quotes the grid step in whole linewidths (64.5 rounds to 65).
    assert documented["yardstick"]["grid"] == pytest.approx(5000.0 / fwhm_pm, abs=1.0)

    # The per-unit table is the coefficient-free form: nm of shift and linewidths per unit.
    per_unit = variation.shift_per_unit_nm(cfg, card)
    for name, row in (
        ("width", per_unit["wg_width_nm"]),
        ("t_sin", per_unit["t_sin_nm"]),
        ("t_tfln", per_unit["t_tfln_nm"]),
        ("index", per_unit["index_1e3"]),
        ("temperature", per_unit["temperature_k"]),
    ):
        assert documented[name]["linewidths"] == pytest.approx(row, abs=6e-3), name

    # The doc rounds to two decimals, so each comparison allows half of the last digit.
    assert detuning["rss_sigma_nm"] == pytest.approx(
        documented["quadrature"]["sigma"], abs=6e-3
    )
    assert detuning["rss_sigma_over_fwhm"] == pytest.approx(
        documented["quadrature"]["linewidths"], abs=0.5
    ), "§12 quotes whole linewidths"
    assert detuning["worst_case_sum_nm"] == pytest.approx(
        documented["quadrature"]["worst"], abs=6e-3
    )
    assert detuning["per_knob_nm"]["wg_width"] / float(np.mean(report["fwhm_nm"])) == pytest.approx(
        documented["width_share"]["linewidths"], abs=0.06
    ), "§12 says width dominates and quotes its share in linewidths"

    assert tuning["p50_mw"] == pytest.approx(documented["trim"]["median"], abs=6e-3)
    assert tuning["p99_mw"] == pytest.approx(documented["trim"]["p99"], abs=6e-3)
    assert tuning["budget_mw"] == pytest.approx(documented["trim"]["budget"], abs=6e-3)

    assert 100.0 * life["pre_tuning"] == pytest.approx(
        documented["untuned"]["percent"], abs=0.05
    )
    assert 100.0 * life["post_tuning"] == pytest.approx(
        documented["tuned"]["percent"], abs=0.05
    )


def test_section_5_7_prints_the_budget_the_configuration_charges():
    """§5.7's table states `trim_budget_mw`'s default by hand, so pin the row to the field.

    The value column is the number a reader copies into a YAML edit, and the row's heater
    count is `2NK + 3N`: both have to be what `configs/pta.yaml` and the geometry produce,
    or the doc is quoting a budget the pipeline does not charge.
    """
    row = _BUDGET_ROW.search(doc_section("### 5.7", one_line=True))
    assert row is not None, f"§5.7 no longer states the budget row: {_BUDGET_ROW.pattern!r}"

    cfg = load_config(CONFIG_PATH)
    assert float(row["budget"]) == pytest.approx(cfg.trim_budget_mw, rel=0.0, abs=0.0)
    assert AcceleratorConfig().trim_budget_mw == pytest.approx(float(row["budget"]))
    assert int(row["heaters"]) == 2 * cfg.N * cfg.K + 3 * cfg.N


def test_the_docs_quote_the_nominal_pi_per_heater_power(cfg, monkeypatch):
    """§6 and §12 both quote the trimmer as `π` per 2.5 mW; that is the efficiency
    constant, not the budget, so a change to it has to reach those sentences.
    """
    for heading in ("## 6. Electrical and thermal terminals", "## 12. Process variation"):
        quoted = [
            float(match["mw"])
            for match in _MW_PER_PI.finditer(doc_section(heading, one_line=True))
        ]
        assert quoted, f"{heading} no longer quotes π per some mW: {_MW_PER_PI.pattern!r}"
        for mw in quoted:
            assert mw == pytest.approx(variation.HEATER_MW_PER_PI, rel=0.0, abs=0.0)

    # The constant is the one the report divides by, not just a number in prose.
    shipped = variation.report(cfg)["tuning"]["mw_per_nm"]
    monkeypatch.setattr(variation, "HEATER_MW_PER_PI", 2.0 * variation.HEATER_MW_PER_PI)
    assert variation.report(cfg)["tuning"]["mw_per_nm"] == pytest.approx(2.0 * shipped)


def test_the_shipped_card_is_the_process_the_code_defaults_to():
    """Editing the YAML is the only way to change the margin, so the two must agree."""
    card = variation.load_process(PROCESS_PATH)
    assert card.source == str(PROCESS_PATH)
    assert card.tolerance == variation.Variation()
    assert (
        card.dn_eff_per_um_width,
        card.dn_eff_per_um_sin,
        card.dn_eff_per_um_tfln,
        card.dn_eff_per_k,
    ) == (0.40, 0.15, 0.02, 1.5e-5)
    # Run from the repo root, the report says which card it read.
    assert Path(variation.default_process().source).resolve() == PROCESS_PATH.resolve()


def test_a_card_revision_moves_the_margin_without_touching_code(cfg, tmp_path):
    """The point of the file: a fab number changes the number, not a Python constant."""
    revised = tmp_path / "process.yaml"
    revised.write_text(
        PROCESS_PATH.read_text(encoding="utf-8").replace("wg_width_nm: 10.0", "wg_width_nm: 20.0"),
        encoding="utf-8",
    )
    card = variation.load_process(revised)
    wide = variation.report(cfg, process=card)
    shipped = variation.report(cfg, process=variation.load_process(PROCESS_PATH))

    assert wide["assumptions"]["source"] == str(revised)
    assert wide["assumptions"]["sigma"]["wg_width_nm"] == 20.0
    assert wide["detuning"]["sigma_nm"] > 1.5 * shipped["detuning"]["sigma_nm"]
    assert wide["tuning"]["p99_mw"] > shipped["tuning"]["p99_mw"]
    # A wider tolerance is a worse untuned yield: the arithmetic, not the prose, moved.
    assert wide["yield"]["pre_tuning"] < shipped["yield"]["pre_tuning"]


def test_a_misspelt_card_entry_is_an_error_rather_than_a_default(tmp_path):
    bad = tmp_path / "process.yaml"
    bad.write_text("tolerance:\n  wg_width: 10.0\n", encoding="utf-8")
    with pytest.raises(variation.ProcessError, match="wg_width"):
        variation.load_process(bad)
    with pytest.raises(variation.ProcessError, match="not found"):
        variation.load_process(tmp_path / "absent.yaml")


def test_the_card_is_found_from_any_working_directory(tmp_path, monkeypatch, capsys):
    """Run outside the repo and the margin still comes from the repo's card."""
    monkeypatch.chdir(tmp_path)

    assert main(["metrics"]) == 0

    saved = json.loads((tmp_path / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    source = saved["variation"]["assumptions"]["source"]
    assert Path(source).resolve() == PROCESS_PATH.resolve(), "not the built-in placeholders"
    assert saved["variation"]["detuning"]["sigma_nm"] == pytest.approx(2.982, abs=1e-3)
    assert "process card: " in capsys.readouterr().out


def test_an_explicit_process_card_wins_over_the_repo_one(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    revised = tmp_path / "process.yaml"
    revised.write_text(
        PROCESS_PATH.read_text(encoding="utf-8").replace("wg_width_nm: 10.0", "wg_width_nm: 20.0"),
        encoding="utf-8",
    )

    assert main(["metrics", "--process", str(revised)]) == 0

    saved = json.loads((tmp_path / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assumptions = saved["variation"]["assumptions"]
    assert assumptions["source"] == str(revised)
    assert assumptions["sigma"]["wg_width_nm"] == 20.0
    assert saved["variation"]["detuning"]["sigma_nm"] > 3.5
    assert f"process card: {revised}" in capsys.readouterr().out


def test_all_honours_the_same_process_card(tmp_path, monkeypatch, small_cfg, capsys):
    """`pta all` writes its own `metrics.json`, so it has to read the card `metrics` reads."""
    monkeypatch.chdir(tmp_path)
    config_path = small_cfg.save(tmp_path / "config.yaml")
    revised = tmp_path / "process.yaml"
    revised.write_text(
        PROCESS_PATH.read_text(encoding="utf-8").replace("wg_width_nm: 10.0", "wg_width_nm: 20.0"),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "all",
            "--config",
            str(config_path),
            "--no-drc",
            "--out",
            str(tmp_path / "run"),
            "--process",
            str(revised),
        ]
    )
    assert exit_code == 0

    saved = json.loads((tmp_path / "run" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["variation"]["assumptions"]["source"] == str(revised)
    assert saved["variation"]["assumptions"]["sigma"]["wg_width_nm"] == 20.0
    # The summary says which card it used, so the flag is visible where the number is.
    assert f"card {revised}" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["design", "layout", "verify"])
def test_the_build_commands_honour_the_same_process_card(
    command, tmp_path, monkeypatch, small_cfg, capsys
):
    """``design``/``layout``/``verify`` run the pipeline too, so their ``metrics.json`` has a
    ``variation`` block; a card one command applies and another rejects would be the same
    asymmetry `pta all` had.
    """
    monkeypatch.chdir(tmp_path)
    config_path = small_cfg.save(tmp_path / "config.yaml")
    revised = tmp_path / "process.yaml"
    revised.write_text(
        PROCESS_PATH.read_text(encoding="utf-8").replace("wg_width_nm: 10.0", "wg_width_nm: 20.0"),
        encoding="utf-8",
    )

    exit_code = main(
        [
            command,
            "--config",
            str(config_path),
            "--no-drc",
            "--out",
            str(tmp_path / "run"),
            "--process",
            str(revised),
        ]
    )
    assert exit_code == 0

    saved = json.loads((tmp_path / "run" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["variation"]["assumptions"]["source"] == str(revised)
    assert saved["variation"]["assumptions"]["sigma"]["wg_width_nm"] == 20.0
    assert f"card {revised}" in capsys.readouterr().out


def test_a_missing_explicit_card_is_an_error_not_a_fallback(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["metrics", "--process", str(tmp_path / "absent.yaml")]) == 1

    captured = capsys.readouterr()
    assert "not found" in captured.err
    assert not (tmp_path / "artifacts" / "metrics.json").exists(), "no number from a typo"


def test_a_missing_repo_card_says_so_in_the_source(cfg, tmp_path, monkeypatch):
    """Falling back is allowed; claiming a card that is not there is not."""
    monkeypatch.setattr(variation, "DEFAULT_PROCESS", tmp_path / "nope.yaml")

    card = variation.default_process()
    assert card.source.startswith("built-in placeholders")
    assert "nope.yaml" in card.source
    assert card.tolerance == variation.Variation()
    assert variation.report(cfg)["assumptions"]["source"] == card.source


def test_the_fsr_is_computed_and_the_config_comment_quotes_it(cfg):
    """The ring FSR is arithmetic, and the radius comment has to agree with it.

    `ring_radius_um`'s comment claimed "~17 nm" for R = 12 um — 17 nm is what R = 10.3 um
    gives — while lambda^2/(n_g*2*pi*R), with the model's own n_g, gives 14.6 nm. Parsing the
    comment here is what stops the two drifting apart again.
    """
    fsr = variation.fsr_nm(cfg)
    assert fsr == pytest.approx(
        1.55**2 / (variation.N_GROUP * 2.0 * math.pi * cfg.ring_radius_um) * 1e3
    )
    assert fsr == pytest.approx(14.58, abs=0.01)
    # Two per cent across the comb, so the centre line is the whole FSR to one decimal.
    assert variation.fsr_nm(cfg, wavelength_um=1.535) == pytest.approx(fsr, rel=0.02)

    line = next(
        line
        for line in CONFIG_PATH.read_text(encoding="utf-8").splitlines()
        if line.startswith("ring_radius_um:")
    )
    quoted = re.search(r"FSR ([0-9.]+) nm", line)
    assert quoted, f"the radius comment no longer quotes an FSR: {line!r}"
    assert float(quoted[1]) == pytest.approx(round(fsr, 1))


def test_cli_prints_the_margin_beside_the_nominal_point(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["metrics"]) == 0

    captured = capsys.readouterr()
    assert "variation: " in captured.out
    assert "1-sigma detuning" in captured.out
    assert "trim p99" in captured.out
    assert (tmp_path / "artifacts" / "metrics.json").exists()
    saved = (tmp_path / "artifacts" / "metrics.json").read_text(encoding="utf-8")
    assert '"variation"' in saved
    assert AcceleratorConfig().ring_q == 20000.0
