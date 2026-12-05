"""PDF report built with ReportLab (free). Charts are drawn with reportlab.graphics."""
import io
from datetime import datetime

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY, TEAL = colors.HexColor("#0f2a43"), colors.HexColor("#0e9f8e")


def _table(rows, widths=None, header=True):
    t = Table(rows, colWidths=widths)
    style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(style))
    return t


def _line_chart(series, w=16 * cm, h=6 * cm):
    d = Drawing(w, h)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 50, 20, w - 75, h - 35
    lp.data = [s["pts"] for s in series]
    for i, s in enumerate(series):
        lp.lines[i].strokeColor, lp.lines[i].strokeWidth = s["color"], s.get("width", 1)
    lp.xValueAxis.labelTextFormat = "%d"
    lp.yValueAxis.labelTextFormat = "%.1f"
    lp.xValueAxis.labels.fontSize = lp.yValueAxis.labels.fontSize = 7
    d.add(lp)
    return d


def _hist_chart(hist, w=16 * cm, h=6 * cm):
    d = Drawing(w, h)
    bc = VerticalBarChart()
    bc.x, bc.y, bc.width, bc.height = 40, 20, w - 60, h - 35
    bc.data = [hist["counts"]]
    bc.bars[0].fillColor = TEAL
    bc.bars[0].strokeColor = None
    bc.categoryAxis.visibleLabels = False
    bc.valueAxis.labels.fontSize = 7
    bc.barSpacing = 0
    d.add(bc)
    return d


def build_pdf(ctx):
    """ctx: dict with info, stats, params, result (the same objects the dashboard displays)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Stock Price Scenario Report")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=NAVY, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    info, stats, p, res = ctx["info"], ctx["stats"], ctx["params"], ctx["result"]
    f = []

    f.append(Paragraph("Stock Price Scenario Simulator - Report", h1))
    f.append(Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M}. Educational tool; not investment advice.", body))
    if info.get("is_sample"):
        f.append(Paragraph("<b>SAMPLE DATA: the prices below are artificial and are not real market data.</b>", body))

    f.append(Paragraph("1-2. Stock and data source", h2))
    f.append(_table([["Dataset", info["name"]], ["Source", Paragraph(info["source"], body)],
                     ["Date range", f"{info['first_date']} to {info['last_date']} ({info['n_rows']} rows)"],
                     ["Last close", f"{stats['last_close']:.2f}"]], [4 * cm, 13 * cm], header=False))

    f.append(Paragraph("3. Historical statistics (252 trading days per year)", h2))
    f.append(_table([["Measure", "Value"],
                     ["Average daily return", f"{stats['avg_daily_return']*100:.4f}%"],
                     ["Annualized return", f"{stats['annualized_return']*100:.2f}%"],
                     ["Daily volatility", f"{stats['daily_volatility']*100:.3f}%"],
                     ["Annualized volatility", f"{stats['annualized_volatility']*100:.2f}%"],
                     ["Min / Max / Mean close", f"{stats['min_close']:.2f} / {stats['max_close']:.2f} / {stats['mean_close']:.2f}"]],
                    [8 * cm, 9 * cm]))
    hist = ctx.get("history_close", [])[-250:]
    if len(hist) > 2:
        f.append(Spacer(1, 6))
        f.append(Paragraph("Historical closing price (last 250 observations)", body))
        f.append(_line_chart([{"pts": list(enumerate(hist)), "color": NAVY}]))

    f.append(Paragraph("4-5. Model and simulation parameters", h2))
    f.append(Paragraph("GBM: S(t+dt) = S(t) * exp[(mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z], Z ~ N(0,1), "
                       "dt = 1/252 year. mu = expected annual return, sigma = annual volatility.", body))
    f.append(_table([["Parameter", "Value"], ["Initial price", f"{p['s0']:.2f}"],
                     ["Expected annual return (mu)", f"{p['mu']*100:.2f}%"],
                     ["Annual volatility (sigma)", f"{p['sigma']*100:.2f}%"],
                     ["Period", f"{p['days']} steps of {p.get('tf', '1D')}"], ["Simulations", f"{p['n_sims']:,}"],
                     ["Random seed", str(p['seed'])]], [8 * cm, 9 * cm]))

    s = res["summary"]
    f.append(Paragraph("6. Monte Carlo results (final price)", h2))
    f.append(_table([["Statistic", "Price"], ["Mean", f"{s['mean']:.2f}"], ["Median", f"{s['median']:.2f}"],
                     ["Minimum", f"{s['min']:.2f}"], ["Maximum", f"{s['max']:.2f}"]] +
                    [[f"{k[1:]}th percentile", f"{v:.2f}"] for k, v in s["percentiles"].items()],
                    [8 * cm, 9 * cm]))
    b = res["bands"]
    f.append(Spacer(1, 6))
    f.append(Paragraph("Simulated price range over time (5th, 50th and 95th percentiles)", body))
    f.append(_line_chart([{"pts": list(enumerate(b["p95"])), "color": TEAL},
                          {"pts": list(enumerate(b["p50"])), "color": NAVY, "width": 1.5},
                          {"pts": list(enumerate(b["p5"])), "color": colors.HexColor("#d9534f")}]))
    f.append(Paragraph("Distribution of simulated final prices", body))
    f.append(_hist_chart(res["histogram"]))

    f.append(Paragraph("7. Scenario analysis", h2))
    sc = res["scenarios"]
    f.append(_table([["Scenario", "Final price", "Change vs start"]] +
                    [[sc[k]["label"] + {"optimistic": " (95th pct)", "central": " (median)",
                                        "pessimistic": " (5th pct)"}[k],
                      f"{sc[k]['price']:.2f}", f"{sc[k]['change_pct']:+.1f}%"]
                     for k in ("optimistic", "central", "pessimistic")], [7 * cm, 5 * cm, 5 * cm]))
    f.append(Paragraph("These are hypothetical outcomes from a model, not forecasts. About 5% of simulated paths "
                       "end below the pessimistic value and about 5% above the optimistic one.", body))

    r = res["risk"]
    f.append(Paragraph("8. Risk analysis", h2))
    rows = [["Measure", "Percent", "Amount"], ["Probability of loss", f"{r['prob_loss']*100:.1f}%", "-"]]
    for lvl, v in r["levels"].items():
        rows.append([f"VaR {lvl}%", f"{v['var_pct']:.2f}%", f"{v['var_amount']:.2f}"])
        rows.append([f"Expected Shortfall {lvl}%", f"{v['es_pct']:.2f}%", f"{v['es_amount']:.2f}"])
    f.append(_table(rows, [8 * cm, 4.5 * cm, 4.5 * cm]))
    f.append(Paragraph("VaR: the loss that simulated outcomes exceed only (1 - confidence) of the time. Expected "
                       "Shortfall: the average loss in those worst cases. Both describe the simulated model, "
                       "not actual market risk.", body))

    f.append(Paragraph("10. Interpretation and limitations", h2))
    f.append(Paragraph(
        "GBM assumes constant drift and volatility, normally distributed log-returns, independent daily moves, "
        "no jumps, dividends, trading costs or liquidity effects. Real markets show fat tails, volatility "
        "clustering and sudden shocks, so actual outcomes can fall outside the simulated range. Parameters "
        "estimated from history may not hold in the future. Use results for learning, not as a prediction "
        "or advice.", body))
    doc.build(f)
    return buf.getvalue()
