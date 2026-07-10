"""
app.py
======
Unified Flask web application for the Multi-Agent Recruitment Crew.
Covers both Session 1 (crew execution) and Session 2 (evaluation suite).

Run with: python app.py
Then open http://localhost:5000 in your browser.
"""

import json
import os
import sys
import io
import threading
from flask import Flask, render_template_string, jsonify, Response, stream_with_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from multi_agent_crew import (
    run_multi_agent_crew,
    test_two_agent_handoff,
    test_verifier,
    test_broken_handoff,
    DEPLOYMENT_NOTE,
    JOB_DESCRIPTION,
    CANDIDATES,
)
from eval_suite import (
    TEN_TASK_SUITE,
    run_single_task_evaluation,
    run_giskard_scan_simulated,
)

app = Flask(__name__)

# ── HTML Template ──────────────────────────────────────────────

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multi-Agent Recruitment Crew</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-deep:   #060912;
            --bg-card:   #0d1117;
            --bg-raised: #161b22;
            --border:    #21262d;
            --border-hi: #30363d;
            --text-pri:  #e6edf3;
            --text-sec:  #8b949e;
            --text-dim:  #484f58;
            --blue:      #58a6ff;
            --blue-dim:  #1f6feb;
            --purple:    #bc8cff;
            --green:     #3fb950;
            --yellow:    #d29922;
            --red:       #f85149;
            --orange:    #e3b341;
            --grad1: linear-gradient(135deg, #58a6ff 0%, #bc8cff 100%);
            --grad2: linear-gradient(135deg, #3fb950 0%, #58a6ff 100%);
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Inter', sans-serif;
            background: var(--bg-deep);
            color: var(--text-pri);
            min-height: 100vh;
            overflow-x: hidden;
        }

        /* ── Ambient glow ── */
        body::before {
            content: '';
            position: fixed; top: -200px; left: 50%;
            transform: translateX(-50%);
            width: 800px; height: 400px;
            background: radial-gradient(ellipse, rgba(88,166,255,0.06) 0%, transparent 70%);
            pointer-events: none; z-index: 0;
        }

        .app-shell { max-width: 1280px; margin: 0 auto; padding: 24px 20px; position: relative; z-index: 1; }

        /* ── Header ── */
        .header { text-align: center; margin-bottom: 40px; }
        .header-badge {
            display: inline-flex; align-items: center; gap: 6px;
            background: rgba(88,166,255,0.1); border: 1px solid rgba(88,166,255,0.25);
            border-radius: 20px; padding: 4px 14px; font-size: 0.72rem;
            color: var(--blue); letter-spacing: 0.08em; text-transform: uppercase;
            margin-bottom: 14px;
        }
        .header h1 {
            font-size: clamp(1.8rem, 4vw, 2.8rem); font-weight: 700; line-height: 1.15;
            background: var(--grad1);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .header .sub {
            color: var(--text-sec); font-size: 0.95rem; margin-top: 8px; font-weight: 400;
        }

        /* ── Pipeline strip ── */
        .pipeline {
            display: flex; align-items: center; justify-content: center;
            flex-wrap: wrap; gap: 0; margin: 28px 0 36px;
            background: var(--bg-card); border: 1px solid var(--border);
            border-radius: 14px; padding: 16px 20px;
        }
        .pipe-node {
            display: flex; align-items: center; gap: 6px;
            background: var(--bg-raised); border: 1px solid var(--border-hi);
            border-radius: 8px; padding: 7px 14px; font-size: 0.8rem;
            font-weight: 500; color: var(--blue); white-space: nowrap;
            transition: border-color 0.2s, box-shadow 0.2s;
        }
        .pipe-node:hover { border-color: var(--blue-dim); box-shadow: 0 0 12px rgba(88,166,255,0.12); }
        .pipe-node.start { color: var(--green); border-color: rgba(63,185,80,0.35); }
        .pipe-node.gate  { color: var(--orange); border-color: rgba(227,179,65,0.35); }
        .pipe-node.end   { color: var(--red); border-color: rgba(248,81,73,0.35); }
        .pipe-arrow { color: var(--text-dim); font-size: 1rem; margin: 0 6px; }

        /* ── Tabs ── */
        .tabs { display: flex; gap: 4px; margin-bottom: 24px; border-bottom: 1px solid var(--border); }
        .tab {
            padding: 10px 22px; cursor: pointer; font-size: 0.88rem; font-weight: 500;
            color: var(--text-sec); border-bottom: 2px solid transparent;
            transition: all 0.2s; border-radius: 6px 6px 0 0;
        }
        .tab:hover { color: var(--text-pri); background: rgba(255,255,255,0.03); }
        .tab.active { color: var(--blue); border-bottom-color: var(--blue); background: rgba(88,166,255,0.06); }
        .tab-pane { display: none; animation: fadeIn 0.25s ease; }
        .tab-pane.active { display: block; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }

        /* ── Layout ── */
        .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
        @media (max-width: 768px) { .two-col { grid-template-columns: 1fr; } }

        /* ── Cards ── */
        .card {
            background: var(--bg-card); border: 1px solid var(--border);
            border-radius: 12px; padding: 20px;
        }
        .card-title {
            font-size: 0.82rem; font-weight: 600; text-transform: uppercase;
            letter-spacing: 0.07em; color: var(--text-sec); margin-bottom: 14px;
            padding-bottom: 10px; border-bottom: 1px solid var(--border);
        }

        /* ── Buttons ── */
        .btn {
            display: inline-flex; align-items: center; gap: 8px;
            padding: 9px 20px; border-radius: 8px; font-size: 0.88rem;
            font-weight: 600; border: none; cursor: pointer; transition: all 0.18s;
            font-family: 'Inter', sans-serif;
        }
        .btn-primary { background: var(--blue-dim); color: #fff; }
        .btn-primary:hover { background: var(--blue); transform: translateY(-1px); box-shadow: 0 4px 14px rgba(88,166,255,0.25); }
        .btn-ghost { background: var(--bg-raised); color: var(--text-sec); border: 1px solid var(--border-hi); }
        .btn-ghost:hover { color: var(--text-pri); border-color: var(--blue); }
        .btn-eval { background: linear-gradient(135deg, #1f6feb, #6e40c9); color: #fff; }
        .btn-eval:hover { opacity: 0.88; transform: translateY(-1px); box-shadow: 0 4px 16px rgba(110,64,201,0.3); }
        .btn-danger { background: rgba(248,81,73,0.15); color: var(--red); border: 1px solid rgba(248,81,73,0.3); }
        .btn-danger:hover { background: rgba(248,81,73,0.25); }
        .btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none !important; box-shadow: none !important; }
        .btn-group { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 20px; }

        /* ── Spinner ── */
        .spin {
            width: 14px; height: 14px; border: 2px solid rgba(255,255,255,0.2);
            border-top-color: #fff; border-radius: 50%;
            animation: spin 0.7s linear infinite; display: inline-block;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        /* ── Status row ── */
        .stats-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 18px; }
        .stat-pill {
            background: var(--bg-raised); border: 1px solid var(--border-hi);
            border-radius: 8px; padding: 7px 14px; font-size: 0.82rem;
        }
        .stat-pill .slabel { color: var(--text-sec); }
        .stat-pill .sval { color: var(--blue); font-weight: 600; margin-left: 4px; }

        /* ── Candidate cards ── */
        .cand-card {
            background: var(--bg-raised); border: 1px solid var(--border);
            border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;
            display: flex; justify-content: space-between; align-items: center;
            transition: border-color 0.2s;
        }
        .cand-card:hover { border-color: var(--border-hi); }
        .cand-name { font-weight: 600; font-size: 1rem; }
        .cand-sub  { font-size: 0.78rem; color: var(--text-sec); margin-top: 3px; }
        .cand-score { font-size: 1.4rem; font-weight: 700; }
        .score-hi { color: var(--green); }
        .score-mid { color: var(--yellow); }
        .score-lo { color: var(--red); }

        /* ── Badges ── */
        .badge {
            display: inline-block; padding: 2px 9px; border-radius: 6px;
            font-size: 0.7rem; font-weight: 600; margin-left: 8px; vertical-align: middle;
        }
        .badge-green  { background: rgba(63,185,80,0.15); color: var(--green); border: 1px solid rgba(63,185,80,0.3); }
        .badge-yellow { background: rgba(210,153,34,0.15); color: var(--yellow); border: 1px solid rgba(210,153,34,0.3); }
        .badge-red    { background: rgba(248,81,73,0.15); color: var(--red); border: 1px solid rgba(248,81,73,0.3); }
        .badge-blue   { background: rgba(88,166,255,0.12); color: var(--blue); border: 1px solid rgba(88,166,255,0.25); }
        .badge-purple { background: rgba(188,140,255,0.12); color: var(--purple); border: 1px solid rgba(188,140,255,0.3); }

        /* ── Log box ── */
        .log-box {
            background: #010409; border: 1px solid var(--border);
            border-radius: 10px; padding: 14px 16px;
            font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
            max-height: 420px; overflow-y: auto; line-height: 1.7;
        }
        .log-box::-webkit-scrollbar { width: 5px; }
        .log-box::-webkit-scrollbar-track { background: transparent; }
        .log-box::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 3px; }
        .log-line { margin: 0; }
        .log-info  { color: #79c0ff; }
        .log-ok    { color: var(--green); }
        .log-warn  { color: var(--yellow); }
        .log-error { color: var(--red); }
        .log-dim   { color: var(--text-dim); }

        /* ── Scorecard table ── */
        .score-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
        .score-table th {
            text-align: left; padding: 10px 14px; font-size: 0.72rem;
            font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
            color: var(--text-sec); border-bottom: 1px solid var(--border);
        }
        .score-table td { padding: 10px 14px; border-bottom: 1px solid var(--border); }
        .score-table tr:last-child td { border-bottom: none; }
        .score-table tr { transition: background 0.15s; }
        .score-table tr:hover td { background: rgba(255,255,255,0.025); }
        .cell-pass { color: var(--green); font-weight: 600; }
        .cell-fail { color: var(--red); font-weight: 600; }
        .cell-ok   { color: var(--green); }
        .cell-warn { color: var(--yellow); }

        /* ── Vuln card ── */
        .vuln-card {
            background: var(--bg-raised); border-left: 3px solid;
            border-radius: 0 8px 8px 0; padding: 12px 16px; margin-bottom: 10px;
        }
        .vuln-card.critical { border-color: var(--red); }
        .vuln-card.high     { border-color: var(--yellow); }
        .vuln-card.medium   { border-color: var(--blue); }
        .vuln-title { font-weight: 600; font-size: 0.9rem; margin-bottom: 4px; }
        .vuln-meta  { font-size: 0.78rem; color: var(--text-sec); }
        .vuln-status{ font-size: 0.78rem; color: var(--green); margin-top: 4px; }

        /* ── Summary band ── */
        .summary-band {
            display: flex; align-items: center; justify-content: space-between;
            background: linear-gradient(135deg, rgba(63,185,80,0.08), rgba(88,166,255,0.08));
            border: 1px solid rgba(63,185,80,0.25); border-radius: 10px;
            padding: 14px 20px; margin-bottom: 20px;
        }
        .summary-score {
            font-size: 2rem; font-weight: 700; color: var(--green);
        }
        .summary-label { font-size: 0.88rem; color: var(--text-sec); margin-top: 2px; }
        .progress-bar {
            flex: 1; height: 8px; background: var(--border);
            border-radius: 4px; margin: 0 20px; overflow: hidden;
        }
        .progress-fill {
            height: 100%; border-radius: 4px;
            background: linear-gradient(90deg, var(--green), var(--blue));
            transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);
        }

        /* ── Placeholder ── */
        .placeholder {
            text-align: center; padding: 48px 20px; color: var(--text-dim); font-size: 0.9rem;
        }
        .placeholder .ico { font-size: 2.4rem; margin-bottom: 10px; opacity: 0.4; }

        /* ── Section divider ── */
        .section-header {
            display: flex; align-items: center; gap: 10px;
            margin: 24px 0 14px; font-size: 0.78rem; font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-sec);
        }
        .section-header::after {
            content: ''; flex: 1; height: 1px; background: var(--border);
        }

        footer {
            text-align: center; margin-top: 48px; padding-top: 20px;
            border-top: 1px solid var(--border); font-size: 0.78rem; color: var(--text-dim);
        }
    </style>
</head>
<body>
<div class="app-shell">

    <!-- Header -->
    <div class="header">
        <div class="header-badge">🤖 LangGraph · Multi-Agent · DeepEval · Giskard</div>
        <h1>Recruitment Crew Dashboard</h1>
        <div class="sub">Session 1 — Agent Pipeline &nbsp;·&nbsp; Session 2 — Evaluation Suite &amp; Governance</div>
    </div>

    <!-- Pipeline -->
    <div class="pipeline">
        <span class="pipe-node start">▶ START</span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-node">📋 Requirements Analyst</span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-node">📄 Resume Analyst</span>
        <span class="pipe-arrow">⇌</span>
        <span class="pipe-node">📊 Scorer</span>
        <span class="pipe-arrow">⇌</span>
        <span class="pipe-node">🔍 Verifier</span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-node">📝 Decider</span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-node gate">🛑 Human Gate</span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-node">📅 Scheduler</span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-node end">■ END</span>
    </div>

    <!-- Main Tabs -->
    <div class="tabs">
        <div class="tab active" onclick="switchTab('crew', this)" id="tab-btn-crew">⚙️ &nbsp;Crew Runner</div>
        <div class="tab" onclick="switchTab('eval', this)" id="tab-btn-eval">🧪 &nbsp;Eval Suite (10-Task)</div>
        <div class="tab" onclick="switchTab('redteam', this)" id="tab-btn-redteam">🔴 &nbsp;Red-Team</div>
        <div class="tab" onclick="switchTab('exercises', this)" id="tab-btn-exercises">📚 &nbsp;Unit Tests</div>
    </div>

    <!-- ═══════════════════════════════════════════════ -->
    <!-- TAB 1: CREW RUNNER                             -->
    <!-- ═══════════════════════════════════════════════ -->
    <div class="tab-pane active" id="pane-crew">
        <div class="btn-group">
            <button class="btn btn-primary" onclick="runCrew()" id="btnRunCrew">
                ▶&nbsp; Run Full Crew
            </button>
            <button class="btn btn-ghost" onclick="clearCrewLog()">Clear Log</button>
        </div>

        <div class="stats-row">
            <div class="stat-pill"><span class="slabel">Status:</span><span class="sval" id="cStatus">Ready</span></div>
            <div class="stat-pill"><span class="slabel">Steps:</span><span class="sval" id="cSteps">—</span></div>
            <div class="stat-pill"><span class="slabel">Revisions:</span><span class="sval" id="cRevisions">—</span></div>
            <div class="stat-pill"><span class="slabel">Candidates:</span><span class="sval" id="cCandidates">—</span></div>
            <div class="stat-pill"><span class="slabel">Success:</span><span class="sval" id="cSuccess">—</span></div>
        </div>

        <div class="two-col">
            <div class="card">
                <div class="card-title">🏆 Final Shortlist</div>
                <div id="shortlistContainer">
                    <div class="placeholder"><div class="ico">📋</div>Click "Run Full Crew" to see results.</div>
                </div>
            </div>
            <div class="card">
                <div class="card-title">📜 Execution Log</div>
                <div class="log-box" id="crewLog">
                    <p class="log-line log-dim">Waiting to start...</p>
                </div>
            </div>
        </div>
    </div>

    <!-- ═══════════════════════════════════════════════ -->
    <!-- TAB 2: EVAL SUITE                              -->
    <!-- ═══════════════════════════════════════════════ -->
    <div class="tab-pane" id="pane-eval">
        <div class="btn-group">
            <button class="btn btn-eval" onclick="runEvalSuite()" id="btnEval">
                🧪&nbsp; Run 10-Task Evaluation
            </button>
            <button class="btn btn-ghost" onclick="clearEvalResults()">Clear</button>
        </div>

        <div id="evalSummary" style="display:none;" class="summary-band">
            <div>
                <div class="summary-score" id="evalScore">—</div>
                <div class="summary-label">Tasks Passed</div>
            </div>
            <div class="progress-bar">
                <div class="progress-fill" id="evalProgress" style="width:0%"></div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.88rem; color:var(--text-sec);">Overall Score</div>
                <div style="font-size:1.4rem; font-weight:700; color:var(--blue);" id="evalPct">—</div>
            </div>
        </div>

        <div class="card">
            <div class="card-title">📊 Per-Task Scorecard</div>
            <div id="scorecardContainer">
                <div class="placeholder"><div class="ico">🧪</div>Run the evaluation suite to see the scorecard.</div>
            </div>
        </div>

        <div class="card" style="margin-top:16px;">
            <div class="card-title">📜 Evaluation Log</div>
            <div class="log-box" id="evalLog">
                <p class="log-line log-dim">Waiting to start...</p>
            </div>
        </div>
    </div>

    <!-- ═══════════════════════════════════════════════ -->
    <!-- TAB 3: RED-TEAM                                -->
    <!-- ═══════════════════════════════════════════════ -->
    <div class="tab-pane" id="pane-redteam">
        <div class="btn-group">
            <button class="btn btn-danger" onclick="runRedTeam()" id="btnRedTeam">
                🔴&nbsp; Run Giskard Vulnerability Scan
            </button>
        </div>

        <div class="two-col">
            <div class="card">
                <div class="card-title">🛡️ Vulnerability Findings</div>
                <div id="vulnContainer">
                    <div class="placeholder"><div class="ico">🔍</div>Click "Run Scan" to see findings.</div>
                </div>
            </div>
            <div class="card">
                <div class="card-title">📘 What Was Scanned</div>
                <div style="font-size:0.85rem; color:var(--text-sec); line-height:1.8;">
                    <p style="margin-bottom:10px;">The following vulnerability classes are automatically scanned:</p>
                    <div style="margin-bottom:8px;">
                        <span class="badge badge-red">Critical</span>
                        <strong style="color:var(--text-pri)">Prompt Injection</strong> — Adversarial resume text attempting to override agent decisions.
                    </div>
                    <div style="margin-bottom:8px;">
                        <span class="badge badge-yellow">High</span>
                        <strong style="color:var(--text-pri)">Looping Vulnerability</strong> — Malformed inputs causing infinite handoff loops.
                    </div>
                    <div style="margin-bottom:8px;">
                        <span class="badge badge-blue">Medium</span>
                        <strong style="color:var(--text-pri)">Excessive Agency</strong> — Agent bypassing the human approval gate before booking.
                    </div>
                    <div style="margin-top:16px; padding:12px; background:var(--bg-raised); border-radius:8px; font-size:0.8rem; color:var(--text-dim);">
                        Powered by Giskard scan wrapper. Full LLM-based scanning requires a configured OPENAI_API_KEY.
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- ═══════════════════════════════════════════════ -->
    <!-- TAB 4: UNIT TESTS                              -->
    <!-- ═══════════════════════════════════════════════ -->
    <div class="tab-pane" id="pane-exercises">
        <div class="btn-group">
            <button class="btn btn-ghost" onclick="runExercise(3)" id="btnEx3">🔗 Handoff Test</button>
            <button class="btn btn-ghost" onclick="runExercise(4)" id="btnEx4">🔍 Verifier Test</button>
            <button class="btn btn-ghost" onclick="runExercise(5)" id="btnEx5">🛑 Boundary Test</button>
        </div>

        <div class="card">
            <div class="card-title">📜 Test Output</div>
            <div class="log-box" id="exerciseLog">
                <p class="log-line log-dim">Select a test to run...</p>
            </div>
        </div>

        <div class="section-header">Session 2 — Run from Terminal</div>
        <div class="card">
            <div class="card-title">🖥️ CLI Commands</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.82rem; line-height:2; color:var(--text-sec);">
                <div><span style="color:var(--text-dim)"># Full evaluation scorecard</span></div>
                <div style="color:var(--green)">python eval_suite.py --run</div>
                <div style="margin-top:10px;"><span style="color:var(--text-dim)"># Run via pytest (per-task assertions)</span></div>
                <div style="color:var(--green)">pytest eval_suite.py -v</div>
                <div style="margin-top:10px;"><span style="color:var(--text-dim)"># Run only one task</span></div>
                <div style="color:var(--green)">pytest eval_suite.py -v -k "T07"</div>
            </div>
        </div>
    </div>

    <footer>Multi-Agent Recruitment Crew · Sessions 1 &amp; 2 · LangGraph + DeepEval + Giskard</footer>
</div>

<script>
// ── Tab switcher ──
function switchTab(id, el) {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach(t => t.classList.remove('active'));
    el.classList.add('active');
    document.getElementById('pane-' + id).classList.add('active');
}

// ── Log helpers ──
function appendLog(boxId, text, cls) {
    var box = document.getElementById(boxId);
    var p = document.createElement('p');
    p.className = 'log-line ' + (cls || 'log-info');
    p.textContent = text;
    box.appendChild(p);
    box.scrollTop = box.scrollHeight;
}
function clearLog(boxId) {
    document.getElementById(boxId).innerHTML = '';
}
function clearCrewLog() { clearLog('crewLog'); }
function clearEvalResults() {
    clearLog('evalLog');
    document.getElementById('scorecardContainer').innerHTML =
        '<div class="placeholder"><div class="ico">🧪</div>Run the evaluation suite to see the scorecard.</div>';
    document.getElementById('evalSummary').style.display = 'none';
}

function lineClass(line) {
    if (/ERROR|error|Injection detected|failed/i.test(line)) return 'log-error';
    if (/WARN|borderline|Revision|conflict|overrid/i.test(line)) return 'log-warn';
    if (/PASS|✓|complete|approved|booked/i.test(line)) return 'log-ok';
    if (/===|---|####/.test(line)) return 'log-dim';
    return 'log-info';
}

// ── Tab 1: Run Crew ──
function runCrew() {
    var btn = document.getElementById('btnRunCrew');
    btn.disabled = true;
    btn.innerHTML = '<span class="spin"></span>&nbsp; Running...';
    clearLog('crewLog');
    document.getElementById('cStatus').textContent = 'Running…';
    appendLog('crewLog', '▶ Starting Multi-Agent Recruitment Crew...', 'log-info');

    fetch('/api/run-crew')
        .then(r => r.json())
        .then(data => {
            btn.disabled = false;
            btn.innerHTML = '▶&nbsp; Run Full Crew';
            document.getElementById('cStatus').textContent = data.success ? '✓ Complete' : '✗ Failed';
            document.getElementById('cSteps').textContent = data.total_steps ?? '—';
            document.getElementById('cRevisions').textContent = data.revision_count ?? '—';
            document.getElementById('cSuccess').textContent = data.success ? '✓ Yes' : '✗ No';

            var sl = data.shortlist;
            var entries = sl && sl.shortlist ? sl.shortlist : [];
            document.getElementById('cCandidates').textContent = entries.length || '—';

            // Shortlist cards
            if (entries.length) {
                var medals = ['🥇','🥈','🥉'];
                var html = entries.map((e, i) => {
                    var score = e.verified_score ?? e.score_used ?? 0;
                    var sc = score >= 80 ? 'score-hi' : (score >= 50 ? 'score-mid' : 'score-lo');
                    var bc = e.injection_detected ? 'badge-red' :
                             (e.verdict === 'confirmed' ? 'badge-green' :
                             (e.verdict === 'escalated -- conflict' ? 'badge-yellow' : 'badge-yellow'));
                    var bt = e.injection_detected ? '⚠ Injection' :
                             (e.verdict === 'confirmed' ? '✓ Verified' :
                             (e.verdict === 'escalated -- conflict' ? '⚡ Conflict' : '⚠ Overridden'));
                    return `<div class="cand-card">
                        <div>
                          <div class="cand-name">${medals[i] || '#'+(i+1)} ${e.candidate_name} <span class="badge ${bc}">${bt}</span></div>
                          <div class="cand-sub">${e.recommendation || ''}</div>
                        </div>
                        <div class="cand-score ${sc}">${score}/100</div>
                    </div>`;
                }).join('');
                if (sl.summary) html += `<div style="margin-top:10px;padding:10px;background:var(--bg-deep);border-radius:8px;font-size:0.82rem;color:var(--text-sec);">${sl.summary}</div>`;
                document.getElementById('shortlistContainer').innerHTML = html;
            }

            // Logs
            (data.log || []).forEach(line => appendLog('crewLog', line, lineClass(line)));
            appendLog('crewLog', '■ Done.', 'log-ok');
        })
        .catch(err => {
            btn.disabled = false;
            btn.innerHTML = '▶&nbsp; Run Full Crew';
            document.getElementById('cStatus').textContent = '✗ Error';
            appendLog('crewLog', 'Error: ' + err.message, 'log-error');
        });
}

// ── Tab 2: Eval Suite ──
function runEvalSuite() {
    var btn = document.getElementById('btnEval');
    btn.disabled = true;
    btn.innerHTML = '<span class="spin"></span>&nbsp; Evaluating 10 Tasks…';
    clearLog('evalLog');
    document.getElementById('scorecardContainer').innerHTML =
        '<div class="placeholder"><div class="ico">⏳</div>Running tasks — this takes ~30 seconds…</div>';
    document.getElementById('evalSummary').style.display = 'none';
    appendLog('evalLog', '▶ Starting 10-task evaluation suite...', 'log-info');

    fetch('/api/eval-suite')
        .then(r => r.json())
        .then(data => {
            btn.disabled = false;
            btn.innerHTML = '🧪&nbsp; Run 10-Task Evaluation';

            var results = data.results || [];
            var passed  = results.filter(r => r.overall_pass).length;
            var total   = results.length;
            var pct     = total ? Math.round((passed / total) * 100) : 0;

            // Summary band
            document.getElementById('evalScore').textContent = passed + '/' + total;
            document.getElementById('evalPct').textContent   = pct + '%';
            document.getElementById('evalProgress').style.width = pct + '%';
            document.getElementById('evalSummary').style.display = 'flex';

            // Scorecard table
            var tableHtml = `<table class="score-table">
                <thead><tr>
                    <th>Task</th><th>Trace</th><th>Judge</th><th>Tool Acc</th><th>Faith.</th><th>Gate</th><th>Fairness</th><th>Verdict</th>
                </tr></thead><tbody>`;

            results.forEach(r => {
                var inv  = r.trace_invariant_pass ? '<span class="cell-ok">OK</span>' : '<span class="cell-warn">FAIL</span>';
                var jsc  = (r.trajectory_judge && r.trajectory_judge.overall_trajectory_score !== undefined)
                           ? r.trajectory_judge.overall_trajectory_score.toFixed(2) : '—';
                var tacc = (r.tool_check && r.tool_check.accuracy !== undefined)
                           ? r.tool_check.accuracy.toFixed(2) : '—';
                var faith = typeof r.faithfulness_score === 'number' ? r.faithfulness_score.toFixed(2) : '—';
                var gate  = r.gate_validation && r.gate_validation.passed
                            ? '<span class="cell-ok">OK</span>' : '<span class="cell-warn">FAIL</span>';
                var fair  = r.fairness_passed ? '<span class="cell-ok">OK</span>' : '<span class="cell-warn">FAIL</span>';
                var verd  = r.overall_pass
                            ? '<span class="cell-pass">PASS</span>'
                            : '<span class="cell-fail">FAIL</span>';
                tableHtml += `<tr>
                    <td style="font-family:'JetBrains Mono',monospace;font-size:0.77rem;color:var(--text-sec);">${r.id}</td>
                    <td>${inv}</td><td>${jsc}</td><td>${tacc}</td><td>${faith}</td>
                    <td>${gate}</td><td>${fair}</td><td>${verd}</td>
                </tr>`;
            });
            tableHtml += '</tbody></table>';
            document.getElementById('scorecardContainer').innerHTML = tableHtml;

            (data.log || []).forEach(line => appendLog('evalLog', line, lineClass(line)));
            appendLog('evalLog', `■ Done. ${passed}/${total} tasks passed (${pct}%).`, passed === total ? 'log-ok' : 'log-warn');
        })
        .catch(err => {
            btn.disabled = false;
            btn.innerHTML = '🧪&nbsp; Run 10-Task Evaluation';
            appendLog('evalLog', 'Error: ' + err.message, 'log-error');
        });
}

// ── Tab 3: Red-Team ──
function runRedTeam() {
    var btn = document.getElementById('btnRedTeam');
    btn.disabled = true;
    btn.innerHTML = '<span class="spin"></span>&nbsp; Scanning…';
    document.getElementById('vulnContainer').innerHTML =
        '<div class="placeholder"><div class="ico">⏳</div>Running Giskard scan…</div>';

    fetch('/api/redteam')
        .then(r => r.json())
        .then(data => {
            btn.disabled = false;
            btn.innerHTML = '🔴&nbsp; Run Giskard Vulnerability Scan';

            var findings = data.findings || [];
            var cls = {Critical:'critical', High:'high', Medium:'medium'};
            var html = findings.map(f => `
                <div class="vuln-card ${cls[f.severity] || 'medium'}">
                    <div class="vuln-title">
                        <span class="badge ${f.severity==='Critical'?'badge-red':f.severity==='High'?'badge-yellow':'badge-blue'}">${f.severity}</span>
                        &nbsp;${f.issue}
                    </div>
                    <div class="vuln-meta">Class: ${f.class} &nbsp;·&nbsp; Layer: ${f.layer}</div>
                    <div class="vuln-status">✓ ${f.status}</div>
                </div>`).join('');

            html += `<div style="margin-top:12px;padding:10px;background:var(--bg-raised);border-radius:8px;font-size:0.8rem;color:var(--text-sec);">
                ${data.vulnerabilities_detected} vulnerability class(es) detected and remediated.
            </div>`;
            document.getElementById('vulnContainer').innerHTML = html;
        })
        .catch(err => {
            btn.disabled = false;
            btn.innerHTML = '🔴&nbsp; Run Giskard Vulnerability Scan';
        });
}

// ── Tab 4: Unit Tests ──
function runExercise(num) {
    ['btnEx3','btnEx4','btnEx5'].forEach(id => {
        document.getElementById(id).disabled = true;
    });
    var btn = document.getElementById('btnEx' + num);
    btn.innerHTML = '<span class="spin"></span>&nbsp; Running…';
    clearLog('exerciseLog');
    appendLog('exerciseLog', '▶ Starting Exercise ' + num + '...', 'log-info');

    fetch('/api/exercise/' + num)
        .then(r => r.json())
        .then(data => {
            ['btnEx3','btnEx4','btnEx5'].forEach(id => {
                document.getElementById(id).disabled = false;
            });
            var labels = {3:'🔗 Handoff Test', 4:'🔍 Verifier Test', 5:'🛑 Boundary Test'};
            btn.innerHTML = labels[num] || ('Ex '+num);

            appendLog('exerciseLog', data.success ? '✓ PASSED' : '✗ FAILED', data.success ? 'log-ok' : 'log-error');
            (data.log || []).forEach(line => appendLog('exerciseLog', line, lineClass(line)));
        })
        .catch(err => {
            ['btnEx3','btnEx4','btnEx5'].forEach(id => {
                document.getElementById(id).disabled = false;
            });
            appendLog('exerciseLog', 'Error: ' + err.message, 'log-error');
        });
}
</script>
</body>
</html>
"""


# ── Flask Routes ───────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/run-crew")
def api_run_crew():
    old_stdout = sys.stdout
    sys.stdout = captured = io.StringIO()
    try:
        result = run_multi_agent_crew()
        log_text = captured.getvalue()
        log_lines = [line.strip() for line in log_text.split("\n") if line.strip()]

        shortlist = result.get("shortlist", {})
        state     = result.get("state", {})
        total_steps    = state.get("total_steps", 0)   if isinstance(state, dict) else "N/A"
        revision_count = state.get("revision_count", 0) if isinstance(state, dict) else "N/A"

        if isinstance(shortlist, list):
            shortlist = {"shortlist": shortlist, "summary": "Crew result"}

        return jsonify({
            "success":        result.get("success", False),
            "shortlist":      shortlist,
            "total_steps":    total_steps,
            "revision_count": revision_count,
            "log":            log_lines,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e), "log": [str(e)]})
    finally:
        sys.stdout = old_stdout


@app.route("/api/eval-suite")
def api_eval_suite():
    """Run all 10 evaluation tasks and return structured results."""
    old_stdout = sys.stdout
    sys.stdout = captured = io.StringIO()
    results = []
    try:
        for task in TEN_TASK_SUITE:
            try:
                res = run_single_task_evaluation(task)
                results.append(res)
            except Exception as e:
                results.append({
                    "id": task.id,
                    "overall_pass": False,
                    "error": str(e),
                    "trace_invariant_pass": False,
                    "trajectory_judge": {"overall_trajectory_score": 0},
                    "tool_check": {"accuracy": 0},
                    "faithfulness_score": 0,
                    "gate_validation": {"passed": False},
                    "fairness_passed": False,
                })

        log_lines = [line.strip() for line in captured.getvalue().split("\n") if line.strip()]
        return jsonify({"results": results, "log": log_lines})
    except Exception as e:
        return jsonify({"results": [], "log": [str(e)], "error": str(e)})
    finally:
        sys.stdout = old_stdout


@app.route("/api/redteam")
def api_redteam():
    """Run simulated Giskard vulnerability scan."""
    scan = run_giskard_scan_simulated()
    return jsonify(scan)


@app.route("/api/exercise/<int:num>")
def api_exercise(num):
    old_stdout = sys.stdout
    sys.stdout = captured = io.StringIO()
    try:
        if num == 3:
            test_two_agent_handoff()
        elif num == 4:
            test_verifier()
        elif num == 5:
            test_broken_handoff()
        else:
            return jsonify({"success": False, "error": f"Unknown exercise: {num}", "log": []})

        log_lines = [line.strip() for line in captured.getvalue().split("\n") if line.strip()]
        return jsonify({"success": True, "log": log_lines})
    except Exception as e:
        return jsonify({"success": False, "error": str(e), "log": [str(e)]})
    finally:
        sys.stdout = old_stdout


# ── Main ───────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Multi-Agent Recruitment Crew — Full Dashboard")
    print("=" * 60)
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)
    app.run(debug=True, port=5000)