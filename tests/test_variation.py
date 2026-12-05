"""The process-variation margin has to be arithmetic, not vibes.

Each test pins one link in the chain: ``lambda/Q`` linewidth, ``lambda*dn/n_g`` resonance
shift, the Lorentzian drop penalty at the window, the heater power for a given shift, and the
quadrature sum the report divides by the linewidth. The last one pins the finding itself --
the nominal design survives a shuttle only because the trimmers exist -- so a change to the
sensitivities cannot quietly turn a 2.5 mW trim budget into a comfortable one.

The final test reads the numbers §12 of `docs/compact-model.md` quotes straight out of the
document and compares them with `metrics.evaluate` on the shipped config, so a change to a
sensitivity or a tolerance fails there instead of leaving the doc claiming a margin nothing
produces -- the same contract `test_metrics.py` holds the ENOB and TOPS/W to.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from conftest import CONFIG_PATH, DOCS
from pta import metrics, variation
from pta.cli import main
from pta.config import AcceleratorConfig, load_config

COMPACT_MODEL = DOCS / "compact-model.md"

# The claims §12 makes in prose. Parsing them instead of restating them is what makes the
# test a drift guard: it fails whether the model or the sentence moves.
_QUADRATURE = re.compile(
    r"Quadrature sum: \*\*(?P<sigma>[-\d.]+) nm, (?P<linewidths>[-\d.]+) linewidths at 1σ"
    r"\*\*; worst-case sum (?P<worst>[-\d.]+) nm"
)
_WIDTH_SHARE = re.compile(r"Width dominates \((?P<width>[-\d.]+) nm of the [-\d.]+\)")
_TRIM = re.compile(
    r"(?P<median>[-\d.]+) mW \(median\) and (?P<p99>[-\d.]+) mW at the 99th percentile, "
    r"against the (?P<budget>[-\d.]+) mW per trimmer"
)
# Anchored to the bullet: "tuned:" alone also matches inside "untuned:".
_UNTUNED = re.compile(r"^- untuned: \*\*(?P<percent>[-\d.]+) %\*\*", re.M)
_TUNED = re.compile(r"^- tuned: \*\*(?P<percent>[-\d.]+) %\*\*", re.M)


def _documented_margin() -> dict[str, dict[str, float]]:
    """The numbers §12 states, parsed from the doc's own sentences."""
    text = COMPACT_MODEL.read_text(encoding="utf-8")
    assert "## 12. Process variation" in text, "§12 is where the margin is quoted"
    section = text[text.index("## 12. Process variation") :]

    # The prose is wrapped, so a sentence can break anywhere: match against one long line.
    single = re.sub(r"\s+", " ", section)
    found: dict[str, dict[str, float]] = {}
    for label, pattern, text in (
        ("quadrature", _QUADRATURE, single),
        ("width_share", _WIDTH_SHARE, single),
        ("trim", _TRIM, single),
        # The two bullets are anchored to their line start, so they read the raw section.
        ("untuned", _UNTUNED, section),
        ("tuned", _TUNED, section),
    ):
        match = pattern.search(text)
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
    report = metrics.evaluate(load_config(CONFIG_PATH))["variation"]
    detuning, tuning, life = report["detuning"], report["tuning"], report["yield"]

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
    assert detuning["per_knob_nm"]["wg_width"] == pytest.approx(
        documented["width_share"]["width"], abs=6e-3
    ), "§12 says width dominates and quotes its share"

    assert tuning["p50_mw"] == pytest.approx(documented["trim"]["median"], abs=6e-3)
    assert tuning["p99_mw"] == pytest.approx(documented["trim"]["p99"], abs=6e-3)
    assert tuning["budget_mw"] == pytest.approx(documented["trim"]["budget"], abs=6e-3)

    assert 100.0 * life["pre_tuning"] == pytest.approx(
        documented["untuned"]["percent"], abs=0.05
    )
    assert 100.0 * life["post_tuning"] == pytest.approx(
        documented["tuned"]["percent"], abs=0.05
    )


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
