"""Build submission/dashboard/index.html - a self-contained static page (no server, no CDN, no training).

All numbers come from the frozen artifacts; figures are embedded as base64 so the file works when opened
directly from disk. Run from the project root:  python submission/scripts/build_dashboard.py
"""
from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_content as rc  # noqa: E402

ROOT = rc.ROOT
FIG = ROOT / "submission" / "figures"
CLASSES = rc.CLASSES
E = html.escape


def b64(name):
    return "data:image/png;base64," + base64.b64encode((FIG / name).read_bytes()).decode()


def main():
    d = rc.load()
    cmp_, rep, cm, val, man, err = d["cmp"], d["rep"], d["cm"], d["val"], d["man"], d["err"]
    best = man["best_model_by_cv"]
    c = cmp_.set_index("model")
    order = list(cmp_.sort_values("f1_macro", ascending=False)["model"])
    dims = val["dimensions"]
    tr_c, te_c = val["class_counts_train"], val["class_counts_test"]
    deps = man["environment"]["dependencies"]
    f4 = lambda x: f"{x:.4f}"

    # ---- model comparison table with CSS bars
    rows = []
    for m in order:
        bar = lambda v: f'<div class="bar"><span style="width:{v*100:.1f}%"></span><b>{f4(v)}</b></div>'
        tag = ' <span class="pill">selected</span>' if m == best else (' <span class="pill grey">baseline</span>' if m == "Dummy" else "")
        rows.append(f"<tr><th scope='row'>{E(m)}{tag}</th><td>{bar(c.loc[m,'accuracy'])}</td><td>{bar(c.loc[m,'f1_macro'])}</td>"
                    f"<td>{f4(c.loc[m,'precision_macro'])}</td><td>{f4(c.loc[m,'recall_macro'])}</td><td>{f4(c.loc[m,'f1_weighted'])}</td>"
                    f"<td>{f4(c.loc[m,'cv_f1_macro'])}</td></tr>")
    cmp_table = ("<table><thead><tr><th>Model</th><th>Test accuracy</th><th>Test macro-F1</th><th>Macro precision</th><th>Macro recall</th>"
                 "<th>Weighted F1</th><th>CV macro-F1 (train only)</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")

    # ---- verified training-only CV fold scores (submission/tables)
    import pandas as pd
    _f = pd.read_csv(ROOT / "submission" / "tables" / "cv_fold_scores.csv").pivot(index="model", columns="fold", values="f1_macro")
    _s = pd.read_csv(ROOT / "submission" / "tables" / "cv_fold_summary.csv").set_index("model")
    cv_table = ("<table><thead><tr><th>Model</th><th>Fold 1</th><th>Fold 2</th><th>Fold 3</th><th>Mean</th><th>SD</th><th>Min</th><th>Max</th></tr></thead><tbody>"
                + "".join(f"<tr><th scope='row'>{E(m)}</th>" + "".join(f"<td>{f4(_f.loc[m,k])}</td>" for k in (1, 2, 3))
                          + "".join(f"<td>{f4(_s.loc[m,k])}</td>" for k in ("mean", "std", "min", "max")) + "</tr>" for m in order) + "</tbody></table>")

    # ---- per-model confusion matrix + per-class tables (switchable)
    def cm_html(m):
        a = cm[m]
        h = "<table class='cm'><thead><tr><th>True \\ Pred</th>" + "".join(f"<th>{E(x)}</th>" for x in CLASSES) + "</tr></thead><tbody>"
        for i, r in enumerate(CLASSES):
            tot = a[i].sum()
            h += f"<tr><th scope='row'>{r}</th>"
            for j in range(6):
                share = a[i, j] / tot if tot else 0
                fg = "#fff" if share > 0.5 else "inherit"
                h += f"<td style='background:rgba(37,125,224,{share:.3f});color:{fg}' title='{a[i,j]} windows ({share*100:.1f}% of true {r})'>{a[i,j]}</td>"
            h += "</tr>"
        return h + "</tbody></table>"

    def pc_html(m):
        r = rep[m]
        h = "<table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>"
        for k in CLASSES:
            h += f"<tr><th scope='row'>{k}</th><td>{f4(r[k]['precision'])}</td><td>{f4(r[k]['recall'])}</td><td>{f4(r[k]['f1-score'])}</td><td>{int(r[k]['support'])}</td></tr>"
        h += f"<tr class='tot'><th scope='row'>macro avg</th><td>{f4(r['macro avg']['precision'])}</td><td>{f4(r['macro avg']['recall'])}</td><td>{f4(r['macro avg']['f1-score'])}</td><td>{int(r['macro avg']['support'])}</td></tr>"
        return h + "</tbody></table>"

    panels = ""
    for m in order:
        panels += (f"<div class='panel' data-model='{m}' {'' if m == best else 'hidden'}><div class='grid2'><div><h4>Confusion matrix - {m}</h4>{cm_html(m)}"
                   f"<p class='note'>Rows: true activity. Columns: predicted. Cell shading = share of the true class. n = {dims['test_rows']:,} test windows.</p></div>"
                   f"<div><h4>Per-class test metrics - {m}</h4>{pc_html(m)}</div></div></div>")
    options = "".join(f"<option value='{m}' {'selected' if m == best else ''}>{m}</option>" for m in order)

    # ---- error table
    et = "<table><thead><tr><th>True activity</th><th>Predicted as</th><th>Count</th><th>% of true class</th></tr></thead><tbody>"
    for _, r in err.head(8).iterrows():
        et += f"<tr><td>{r.true_activity}</td><td>{r.predicted_as}</td><td>{int(r['count'])}</td><td>{r.pct_of_true_class:.2f}</td></tr>"
    et += "</tbody></table>"

    # ---- class distribution table
    dt = "<table><thead><tr><th>Class</th><th>Train</th><th>Test</th></tr></thead><tbody>" + "".join(
        f"<tr><th scope='row'>{k}</th><td>{tr_c[k]:,}</td><td>{te_c[k]:,}</td></tr>" for k in CLASSES) + \
        f"<tr class='tot'><th scope='row'>Total</th><td>{dims['train_rows']:,}</td><td>{dims['test_rows']:,}</td></tr></tbody></table>"

    def fig(name, alt):
        return f"<figure><img src='{b64(name)}' alt='{E(alt)}'><figcaption>{E(alt)}</figcaption></figure>"

    best_acc, best_f1 = c.loc[best, "accuracy"], c.loc[best, "f1_macro"]
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CSE383 HAR Dashboard</title>
<style>
:root{{--bg:#f6f8fb;--card:#fff;--ink:#191919;--mut:#5b6472;--line:#dde3ec;--acc:#257de0;--acc2:#f47230;--ok:#0f7b5a;--warn:#9a5b00;--warnbg:#fff4de}}
@media (prefers-color-scheme:dark){{:root{{--bg:#101419;--card:#171c23;--ink:#eceff3;--mut:#a0a9b6;--line:#2a323d;--acc:#5aa2ff;--acc2:#ff9459;--ok:#4cd2a6;--warn:#ffc266;--warnbg:#3a2d12}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif}}
header{{background:linear-gradient(135deg,#0b3d7a,#257de0);color:#fff;padding:28px 20px}}header .in,main,footer{{max-width:1120px;margin:0 auto;padding:0 16px}}
header h1{{margin:0 0 4px;font-size:26px}}header p{{margin:2px 0;opacity:.92}}
nav{{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);z-index:5;overflow-x:auto;white-space:nowrap}}
nav a{{display:inline-block;padding:10px 12px;color:var(--mut);text-decoration:none;font-size:13.5px}}nav a:hover{{color:var(--acc)}}
section{{margin:22px 0}}h2{{font-size:19px;margin:0 0 10px}}h4{{margin:0 0 6px;font-size:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:14px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}}.kpi{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}}
.kpi b{{display:block;font-size:26px;color:var(--acc)}}.kpi span{{color:var(--mut);font-size:13px}}
.grid2{{display:grid;grid-template-columns:1.25fr 1fr;gap:18px}}@media(max-width:860px){{.grid2{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}}th,td{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:middle}}thead th{{background:rgba(37,125,224,.08)}}
.tot th,.tot td{{font-weight:600}}.cm td{{text-align:center;min-width:44px}}.cm th{{font-size:12px}}.cm thead th{{white-space:normal}}
.tw{{overflow-x:auto}}.bar{{position:relative;background:rgba(37,125,224,.12);border-radius:5px;height:22px;min-width:130px}}.bar span{{position:absolute;left:0;top:0;bottom:0;background:var(--acc);border-radius:5px;opacity:.85}}
.bar b{{position:relative;padding:0 8px;line-height:22px;font-size:12.5px;color:var(--ink);text-shadow:0 0 3px var(--card),0 0 3px var(--card)}}
.pill{{background:var(--acc);color:#fff;border-radius:99px;padding:1px 8px;font-size:11px;margin-left:6px}}.pill.grey{{background:#8c8c8c}}
.note{{color:var(--mut);font-size:12.5px}}figure{{margin:10px 0}}img{{max-width:100%;height:auto;border-radius:8px;background:#fff}}figcaption{{color:var(--mut);font-size:12.5px;margin-top:4px}}
select{{font:inherit;padding:6px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)}}
.warn{{background:var(--warnbg);border:1px solid var(--warn);color:var(--ink);border-radius:10px;padding:12px 16px}}.warn b{{color:var(--warn)}}
code{{background:rgba(127,127,127,.15);padding:1px 5px;border-radius:4px;font-size:12.5px;word-break:break-all}}ul{{margin:6px 0 0;padding-left:20px}}footer{{color:var(--mut);font-size:12.5px;padding-bottom:30px}}
</style></head><body>
<header><div class="in"><h1>Human Activity Recognition Using Smartphone Sensors</h1>
<p>CSE383 Data Mining - Course Project (Track S, supervised classification) - MSA University, Fall 2026 / S91</p>
<p>{E(', '.join(f'{n} ({i})' for n, i in rc.STUDENTS))} - {rc.DATE}</p></div></header>
<nav><div class="in"><a href="#overview">Overview</a><a href="#dataset">Dataset</a><a href="#provenance">Provenance</a><a href="#best">Best model</a><a href="#compare">Comparison</a><a href="#cm">Confusion &amp; per-class</a><a href="#errors">Errors</a><a href="#method">Methodology</a><a href="#limits">Limitations</a><a href="#repro">Reproducibility</a></div></nav>
<main>
<section id="overview"><h2>Project overview</h2><div class="card"><p>Six-class classification of 2.56-second smartphone sensor windows into WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING and LAYING. A baseline and four taught classifiers were compared under one protocol on the official participant-disjoint split. The system <b>classifies the activity represented by a sensor window</b>; it does not predict future activity.</p>
<p class="note">All values on this page are read from the frozen run artifacts (<code>outputs/</code>, <code>reports/tables/</code>). Nothing here was re-trained or re-evaluated.</p></div>
<div class="kpis"><div class="kpi"><b>{best}</b><span>Selected by training-only CV macro-F1</span></div><div class="kpi"><b>{f4(best_acc)}</b><span>Test accuracy</span></div><div class="kpi"><b>{f4(best_f1)}</b><span>Test macro-F1</span></div><div class="kpi"><b>{f4(c.loc['Dummy','accuracy'])}</b><span>Baseline accuracy (most frequent class)</span></div><div class="kpi"><b>PASS</b><span>Validation; 17 automated tests passed</span></div></div></section>

<section id="dataset"><h2>Dataset statistics</h2><div class="card grid2"><div class="tw">{dt}</div><div class="tw"><table><tbody>
<tr><th>Observations</th><td>{dims['total_rows']:,}</td></tr><tr><th>Features</th><td>{dims['n_features']}</td></tr><tr><th>Classes</th><td>6</td></tr><tr><th>Participants</th><td>30 ({len(val['subjects']['train'])} train, {len(val['subjects']['test'])} test, no overlap)</td></tr>
<tr><th>Official split</th><td>{dims['train_rows']:,} train / {dims['test_rows']:,} test (preserved)</td></tr><tr><th>Missing / infinite values</th><td>none</td></tr></tbody></table></div></div>
{fig('fig07_class_distribution.png','Class distribution in the official train and test splits (windows).')}</section>

<section id="provenance"><h2>Dataset provenance</h2><div class="card"><table><tbody>
<tr><th>Dataset</th><td>UCI Human Activity Recognition Using Smartphones (Anguita, Ghio, Oneto, Parra, Reyes-Ortiz, 2013)</td></tr>
<tr><th>Source</th><td>https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones (DOI 10.24432/C54S4K)</td></tr>
<tr><th>Licence</th><td>CC BY 4.0 - attribution given in the report; dataset files not redistributed</td></tr>
<tr><th>SHA-256 (nine required files)</th><td><code>{val['sha256']}</code></td></tr></tbody></table></div></section>

<section id="best"><h2>Best model and measured test performance</h2><div class="card"><p><b>{best}</b> was selected using cross-validated macro-F1 on <b>training data only</b> ({f4(c.loc[best,'cv_f1_macro'])}), then evaluated once on the held-out test set: accuracy <b>{f4(best_acc)}</b>, macro-precision {f4(c.loc[best,'precision_macro'])}, macro-recall {f4(c.loc[best,'recall_macro'])}, macro-F1 <b>{f4(best_f1)}</b>, weighted F1 {f4(c.loc[best,'f1_weighted'])}.</p>
<p class="note">Selected configuration: {E(str(man['models'][best]['best_params']).replace('clf__',''))}. CV scores (training) and test scores (held-out) are different evidence and are shown separately below.</p></div></section>

<section id="compare"><h2>All-model comparison</h2><div class="card tw">{cmp_table}<p class="note">Models ordered by test macro-F1. Bars show the value from 0 to 1.</p></div>
{fig('fig09_cv_versus_test_macro_f1.png','Training-only cross-validation macro-F1 (means) versus held-out test macro-F1. Per-fold scores are in the table below.')}</section>

<section id="cm"><h2>Confusion matrices and per-class metrics</h2><div class="card"><label for="msel"><b>Model:</b> </label><select id="msel">{options}</select></div>{panels}
{fig('fig02_confusion_matrices_all_models.png','Confusion matrices of all five models (official test set).')}</section>

<section id="errors"><h2>Most frequent classification errors ({best})</h2><div class="card grid2"><div class="tw">{et}</div><div><p>The largest confusion is <b>SITTING predicted as STANDING</b> ({int(cm[best][3,4])} of {int(cm[best][3].sum())} sitting windows). Both are static postures with little motion; the main cue is a small orientation difference of the waist-mounted phone relative to gravity. The second group is confusion among the three walking classes.</p></div></div>
{fig('fig08_most_frequent_errors_best_model.png','The ten most frequent classification errors of the selected model.')}</section>

<section id="method"><h2>Methodology and validation summary</h2><div class="card"><ul>
<li><b>Validation first:</b> required files, 561 features, 7,352 / 2,947 rows, six official labels, no missing/infinite values, participants disjoint - all PASS.</li>
<li><b>Leakage control:</b> StandardScaler inside each Pipeline, fitted on training data only.</li>
<li><b>Tuning:</b> grid search, scoring macro-F1, 3-fold GroupKFold grouped by participant, on training data only; model chosen by CV; test set used once for final reporting.</li>
<li><b>Models:</b> Dummy (most_frequent), Decision Tree, KNN, Random Forest, SVM (RBF); fixed seed {man['seeds']['global']}.</li>
<li><b>Metrics:</b> accuracy, macro precision / recall / F1 (imbalance-aware), weighted F1, per-class report and 6x6 confusion matrix.</li></ul></div></section>

<section id="limits"><h2>Limitations</h2><div class="card"><ul>
<li>Only 30 participants (9 in the test set); one split and one seed; no significance test or confidence interval.</li>
<li>Cross-validation shows only the mean of 3 folds; fold-level spread is pending (script supplied, not yet run).</li>
<li>Small hyper-parameter grids; several selected values lie on grid edges.</li>
<li>Features were engineered and normalised by the dataset authors; one phone model and placement.</li>
<li>Results do not show causation, performance on other devices or people, or any future-activity prediction.</li></ul></div>
<div class="warn"><b>Open items:</b> instructor confirmation that all four methods are in the approved syllabus; optional LO3 (unsupervised) evidence is not provided by this supervised project; </div>
<div class="card"><h3>Cross-validation fold variability (training data only)</h3>{cv_table}<p class="note">Subject-grouped 3-fold CV, macro-F1; SD is the sample SD over 3 folds, indicative only. The SVM and Random Forest fold ranges overlap.</p></div></section>

<section id="repro"><h2>Reproducibility</h2><div class="card"><table><tbody>
<tr><th>Frozen run (UTC)</th><td>{man['timestamp_utc']}</td></tr><tr><th>Git commit</th><td><code>{man['git_commit_sha']}</code></td></tr>
<tr><th>Python</th><td>{E(man['environment']['python_version'].split()[0])} ({E(man['environment']['platform'])})</td></tr>
<tr><th>Dependencies</th><td>{E(', '.join(f'{k} {v}' for k, v in deps.items()))}</td></tr>
<tr><th>Commands</th><td><code>setup.bat</code> then <code>run.bat</code> (after extracting the UCI archive into <code>data\\raw\\</code>)</td></tr></tbody></table></div></section>
</main>
<footer>CSE383 Course Project - generated from frozen artifacts by submission/scripts/build_dashboard.py. Dataset: Anguita et al. (2013), CC BY 4.0.</footer>
<script>
(function(){{var s=document.getElementById('msel');if(!s)return;s.addEventListener('change',function(){{
document.querySelectorAll('.panel').forEach(function(p){{p.hidden=(p.getAttribute('data-model')!==s.value);}});}});}})();
</script></body></html>"""
    out = ROOT / "submission" / "dashboard" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print("wrote", out, f"{out.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
