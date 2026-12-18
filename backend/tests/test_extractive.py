import pytest

from app.llm.base import DocMeta
from app.llm.extractive import ExtractiveProvider, extract_metrics_rules, find_amounts


def metrics(text: str, period=None) -> dict:
    return {m.name: m for m in extract_metrics_rules(text, period)}


def test_amount_units_and_inheritance():
    assert find_amounts("between $1,900 and $1,950 million")[0][0] == 1900
    assert find_amounts("$1.5 billion")[0][0] == 1500
    assert find_amounts("$2.5B")[0][0] == 2500


def test_core_metrics_from_prose():
    m = metrics(
        "Total revenue was $1.25 billion, up 14.5% compared to the same quarter a year ago. Gross margin was 41.2%. "
        "Operating margin came in at 12.0%. Net income came in at $210.4 million and diluted EPS was $1.15. "
        "We generated free cash flow of $180.0 million.",
        "Q3 2026",
    )
    assert m["revenue"].value == 1250 and m["revenue"].period == "Q3 2026"
    assert m["revenue_growth_yoy"].value == 14.5
    assert m["gross_margin"].value == 41.2 and m["operating_margin"].value == 12.0
    assert m["net_income"].value == 210.4 and m["eps"].value == 1.15 and m["free_cash_flow"].value == 180.0


def test_decline_and_loss_are_negative():
    m = metrics("Revenue fell 8.3% year over year to $900.0 million. Net loss was $45.0 million, or a loss per share of $0.31. Negative free cash flow of $12.0 million.")
    assert m["revenue"].value == 900
    assert m["revenue_growth_yoy"].value == -8.3
    assert m["net_income"].value == -45
    assert m["eps"].value == -0.31
    assert m["free_cash_flow"].value == -12


def test_segment_revenue_is_not_total_revenue():
    m = metrics("Cloud subscription revenue was $800.0 million. Total revenue was $1,800.0 million.")
    assert m["revenue"].value == 1800


def test_guidance_range_not_confused_with_actual():
    m = metrics("Revenue was $1.00 billion this quarter. For the fourth quarter, we expect revenue between $1.05 billion and $1.10 billion.")
    assert m["revenue"].value == 1000
    assert (m["guidance_revenue_low"].value, m["guidance_revenue_high"].value) == (1050, 1100)


def test_revenue_exceeding_guidance_is_still_actual():
    m = metrics("Revenue of $1.20 billion exceeded the high end of our guidance of $1.10 billion.")
    assert m["revenue"].value == 1200
    assert "guidance_revenue_low" not in m


def test_statement_table_with_derived_values():
    table = (
        "All amounts in USD millions, except per-share data.\nLine item | Q3 2026 | Q3 2025\nRevenue | 1,000.0 | 800.0\n"
        "Gross profit | 400.0 | 300.0\nOperating income | 150.0 | 100.0\nNet income | 120.0 | 90.0\nDiluted EPS | 1.20 | 0.90\nFree cash flow | 110.0 | 80.0"
    )
    m = metrics(table)
    assert m["revenue"].value == 1000 and m["revenue_growth_yoy"].value == pytest.approx(25.0)
    assert m["gross_margin"].value == pytest.approx(40.0) and m["operating_margin"].value == pytest.approx(15.0)
    assert m["eps"].value == 1.20 and m["free_cash_flow"].value == 110 and m["net_income"].value == 120
    assert m["revenue"].period == "Q3 2026"  # taken from the table header


def test_table_in_thousands_is_scaled():
    m = metrics("USD in thousands\nLine | Q1 2026 | Q1 2025\nRevenue | 5,000 | 4,000")
    assert m["revenue"].value == 5.0


def test_no_numbers_no_metrics():
    assert metrics("The company held a conference call and discussed strategy at length.") == {}


def test_summary_is_extractive_and_grounded():
    text = (
        "Acme Corp reported results. Revenue was $1.25 billion, up 14.5% from a year ago. We signed a multi-year agreement worth $120 million. "
        "Management raised its full-year outlook. Supply chain disruption remains a risk to margins. "
        "For the next quarter, we expect revenue between $1.30 billion and $1.36 billion."
    )
    s = ExtractiveProvider().summarize(text, DocMeta(company="Acme Corp"))
    assert s.headline.startswith("Acme Corp") and "1.25B" in s.headline
    for point in s.key_points + s.risks + s.guidance:
        assert point in text  # sentences are copied verbatim: nothing can be hallucinated
    assert any("disruption" in r for r in s.risks)
    assert any("expect revenue" in g for g in s.guidance)
    assert s.sentiment_label in {"positive", "neutral", "negative"}
