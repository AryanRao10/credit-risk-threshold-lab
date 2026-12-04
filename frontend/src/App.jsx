import React, { useEffect, useState } from "react";
import {
  fetchAccounts,
  fetchComparison,
  fetchCurve,
  fetchEvaluation,
  fetchModelSummary,
  fetchOptimalThreshold,
} from "./api.js";

const TABS = [
  { id: "lab", label: "01 Threshold Lab" },
  { id: "compare", label: "02 A/B Threshold Duel" },
  { id: "audit", label: "03 Holdout Account Audit" },
  { id: "spec", label: "04 Model Spec & Coefficients" },
];

const PRESETS = [0.25, 0.35, 0.46, 0.50, 0.65];

function TradeoffFrontierChart({ points, activeThreshold, capacityK }) {
  if (!points || points.length === 0) return null;

  const width = 620;
  const height = 270;
  const padLeft = 48;
  const padRight = 48;
  const padTop = 22;
  const padBottom = 36;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const maxReviews = Math.max(capacityK * 1.35, ...points.map((p) => p.review_volume), 1000);

  const xScale = (tau) => padLeft + ((tau - 0.05) / 0.9) * plotW;
  const yRecallScale = (rec) => padTop + (1 - rec) * plotH;
  const yVolScale = (vol) => padTop + (1 - Math.min(vol, maxReviews) / maxReviews) * plotH;

  const recallPath = points
    .map((p, idx) => `${idx === 0 ? "M" : "L"} ${xScale(p.threshold).toFixed(1)} ${yRecallScale(p.recall).toFixed(1)}`)
    .join(" ");

  const volPath = points
    .map((p, idx) => `${idx === 0 ? "M" : "L"} ${xScale(p.threshold).toFixed(1)} ${yVolScale(p.review_volume).toFixed(1)}`)
    .join(" ");

  const clampedTau = Math.max(0.05, Math.min(0.95, activeThreshold));
  const activeX = xScale(clampedTau);
  const capY = yVolScale(capacityK);

  return (
    <div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "14px", fontSize: "0.76rem", marginBottom: "8px", fontFamily: "var(--font-mono)" }}>
        <span style={{ color: "var(--accent-lime)" }}>&#9679; Default Recall (Left Axis)</span>
        <span style={{ color: "var(--accent-cyan)" }}>&#9679; Review Queue Volume (Right Axis)</span>
        <span style={{ color: "var(--accent-red)" }}>--- Capacity Cap K={capacityK}</span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", height: "auto", display: "block", background: "var(--bg-canvas)", borderRadius: "6px", border: "1px solid var(--border-hairline)" }}>
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
          const y = yRecallScale(tick);
          return (
            <g key={tick}>
              <line x1={padLeft} y1={y} x2={width - padRight} y2={y} stroke="#1a202c" strokeWidth="1" />
              <text x={padLeft - 6} y={y + 3} textAnchor="end" fill="#64748b" fontSize="10" fontFamily="monospace">
                {Math.round(tick * 100)}%
              </text>
              <text x={width - padRight + 6} y={y + 3} textAnchor="start" fill="#64748b" fontSize="10" fontFamily="monospace">
                {Math.round(tick * maxReviews)}
              </text>
            </g>
          );
        })}

        {[0.1, 0.3, 0.5, 0.7, 0.9].map((tauTick) => {
          const x = xScale(tauTick);
          return (
            <text key={tauTick} x={x} y={height - 12} textAnchor="middle" fill="#64748b" fontSize="10" fontFamily="monospace">
              {tauTick.toFixed(1)}
            </text>
          );
        })}

        {/* Capacity Horizontal Line */}
        {capacityK <= maxReviews && (
          <g>
            <line
              x1={padLeft}
              y1={capY}
              x2={width - padRight}
              y2={capY}
              stroke="#ef4444"
              strokeWidth="1.2"
              strokeDasharray="4 4"
            />
            <text x={padLeft + 6} y={capY - 5} fill="#ef4444" fontSize="10" fontFamily="monospace">
              Max Queue K={capacityK}
            </text>
          </g>
        )}

        {/* Active Threshold Vertical Cursor */}
        <line
          x1={activeX}
          y1={padTop}
          x2={activeX}
          y2={height - padBottom}
          stroke="#f8fafc"
          strokeWidth="1.2"
          strokeDasharray="3 3"
        />
        <text x={Math.min(width - padRight - 42, activeX + 5)} y={padTop + 11} fill="#f8fafc" fontSize="10" fontFamily="monospace">
          &tau;={activeThreshold.toFixed(2)}
        </text>

        {/* Curves */}
        <path d={volPath} fill="none" stroke="#22d3ee" strokeWidth="2.2" />
        <path d={recallPath} fill="none" stroke="#a3e635" strokeWidth="2.4" />

        {points.map((p) => (
          <g key={p.threshold}>
            <circle cx={xScale(p.threshold)} cy={yRecallScale(p.recall)} r="2.6" fill="#a3e635" />
            <circle cx={xScale(p.threshold)} cy={yVolScale(p.review_volume)} r="2.3" fill="#22d3ee" />
          </g>
        ))}
      </svg>
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("lab");
  const [threshold, setThreshold] = useState(0.46);
  const [capacityK, setCapacityK] = useState(600);
  const [thresholdA, setThresholdA] = useState(0.50);
  const [thresholdB, setThresholdB] = useState(0.46);

  const [summary, setSummary] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [curvePoints, setCurvePoints] = useState([]);
  const [accounts, setAccounts] = useState([]);
  const [error, setError] = useState("");

  const safeCapacity = Number.isFinite(capacityK) && capacityK >= 0 ? capacityK : 600;

  useEffect(() => {
    fetchModelSummary()
      .then(setSummary)
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetchEvaluation(threshold, safeCapacity),
      fetchAccounts(threshold, 14),
    ])
      .then(([evalData, acctData]) => {
        if (!active) return;
        setMetrics(evalData);
        setAccounts(acctData.accounts || []);
        setError("");
      })
      .catch((err) => {
        if (active) setError(err.message);
      });
    return () => {
      active = false;
    };
  }, [threshold, safeCapacity]);

  useEffect(() => {
    let active = true;
    fetchCurve(safeCapacity)
      .then((data) => {
        if (active) setCurvePoints(data.points || []);
      })
      .catch((err) => {
        if (active) setError(err.message);
      });
    return () => {
      active = false;
    };
  }, [safeCapacity]);

  useEffect(() => {
    let active = true;
    fetchComparison(thresholdA, thresholdB, safeCapacity)
      .then((data) => {
        if (active) setComparison(data);
      })
      .catch((err) => {
        if (active) setError(err.message);
      });
    return () => {
      active = false;
    };
  }, [thresholdA, thresholdB, safeCapacity]);

  async function handleSnapOptimal() {
    try {
      const opt = await fetchOptimalThreshold(safeCapacity);
      setThreshold(opt.recommended_threshold);
      setThresholdB(opt.recommended_threshold);
    } catch (err) {
      setError(err.message);
    }
  }

  const cap = metrics?.capacity_analysis;
  const meterPct = cap ? Math.min(100, cap.utilization_pct) : 0;

  return (
    <div>
      {/* Top Horizontal Functional Navigation Bar */}
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-group">
            <span className="brand-mark">THRESHOLD ENGINE</span>
            <span className="brand-title">Credit Risk Threshold Lab</span>
          </div>

          <nav className="nav-tabs" aria-label="Primary Workspace Views">
            {TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`nav-tab ${activeTab === tab.id ? "nav-tab-active" : ""}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </nav>

          <div className="status-chip">
            <span className="status-dot" />
            <span>
              {summary ? `HOLDOUT N=${summary.holdout_records.toLocaleString()}` : "CONNECTING..."}
            </span>
          </div>
        </div>
      </header>

      <main className="workspace">
        {/* Global Context Strip */}
        <div className="sub-header">
          <p>
            Interactive holdout validation workbench for manual review queue optimization (UCI Credit Default benchmark).
          </p>
          {summary && (
            <div className="meta-pills">
              <span className="meta-pill">
                Defaults: <strong>{summary.holdout_observed_defaults.toLocaleString()}</strong> ({(summary.holdout_base_default_rate * 100).toFixed(2)}%)
              </span>
              <span className="meta-pill">
                ROC-AUC: <strong>{summary.holdout_discrimination.roc_auc}</strong>
              </span>
              <span className="meta-pill">
                Brier: <strong>{summary.holdout_discrimination.brier_score}</strong>
              </span>
            </div>
          )}
        </div>

        {error && (
          <div className="error-banner">
            Backend connection error: {error}. Verify FastAPI is running on port 8000.
          </div>
        )}

        {/* VIEW 01: THRESHOLD LAB */}
        {activeTab === "lab" && (
          <>
            <section className="panel">
              <div className="panel-header">
                <span className="panel-title">Threshold &amp; Manual Review Capacity Controls</span>
                <span className="panel-sub">Active Cutoff &tau; = {threshold.toFixed(2)} | Queue Cap K = {safeCapacity}</span>
              </div>

              <div className="equal-2">
                <div className="control-card">
                  <div className="control-top">
                    <span className="control-label">Decision Score Threshold (&tau;)</span>
                    <span className="control-value">{threshold.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min="0.05"
                    max="0.95"
                    step="0.01"
                    value={threshold}
                    onChange={(e) => setThreshold(parseFloat(e.target.value))}
                    className="slider"
                  />
                  <div className="btn-row">
                    {PRESETS.map((p) => (
                      <button
                        key={p}
                        type="button"
                        className={`btn ${Math.abs(threshold - p) < 0.001 ? "btn-cyan" : ""}`}
                        onClick={() => setThreshold(p)}
                      >
                        &tau;={p.toFixed(2)}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="control-card">
                  <div className="control-top">
                    <span className="control-label">Manual Review Capacity (K)</span>
                    <span className="control-value">{safeCapacity.toLocaleString()} slots</span>
                  </div>
                  <div className="btn-row" style={{ marginTop: "6px" }}>
                    <input
                      type="number"
                      min="50"
                      max="6000"
                      step="50"
                      value={capacityK}
                      onChange={(e) => {
                        const val = parseInt(e.target.value, 10);
                        setCapacityK(Number.isNaN(val) ? 0 : Math.max(0, Math.min(6000, val)));
                      }}
                      className="num-input"
                    />
                    <button type="button" className="btn btn-lime" onClick={handleSnapOptimal}>
                      Snap to Optimal &tau;* for K
                    </button>
                  </div>
                  <p style={{ color: "var(--text-secondary)", fontSize: "0.78rem", marginTop: "10px" }}>
                    Solves for the lowest threshold &tau;* maximizing default recall while keeping Review Volume &le; K.
                  </p>
                </div>
              </div>

              {metrics && cap && (
                <div className="capacity-meter">
                  <div className="capacity-row">
                    <span>
                      Queue Utilization: <strong>{metrics.review_volume.toLocaleString()}</strong> /{" "}
                      <strong>{cap.capacity_k.toLocaleString()}</strong> accounts ({cap.utilization_pct}%)
                    </span>
                    {cap.within_capacity ? (
                      <span className="badge-ok">
                        WITHIN CAPACITY ({cap.remaining_capacity.toLocaleString()} slots free)
                      </span>
                    ) : (
                      <span className="badge-breach">
                        CAPACITY BREACHED (+{cap.overflow_count.toLocaleString()} overflow)
                      </span>
                    )}
                  </div>
                  <div className="meter-track">
                    <div
                      className="meter-fill"
                      style={{
                        width: `${meterPct}%`,
                        backgroundColor: cap.within_capacity ? "var(--accent-lime)" : "var(--accent-red)",
                      }}
                    />
                  </div>
                </div>
              )}
            </section>

            {/* 4 Core Holdout KPIs */}
            {metrics && (
              <section className="kpi-grid">
                <div className="kpi-card">
                  <div className="kpi-label">Review Volume (TP + FP)</div>
                  <div className="kpi-num c-cyan">{metrics.review_volume.toLocaleString()}</div>
                  <div className="kpi-foot">{metrics.review_share_pct}% of holdout accounts flagged</div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-label">Correct Flags (Caught Defaults)</div>
                  <div className="kpi-num c-lime">{metrics.correct_flags.toLocaleString()}</div>
                  <div className="kpi-foot">
                    Recall {(metrics.recall * 100).toFixed(2)}% &bull; Precision {(metrics.precision * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-label">False Flags (Non-Defaults)</div>
                  <div className="kpi-num c-amber">{metrics.false_flags.toLocaleString()}</div>
                  <div className="kpi-foot">False Positive Rate: {(metrics.false_flag_rate * 100).toFixed(2)}%</div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-label">Missed Defaults (FN)</div>
                  <div className="kpi-num c-red">{metrics.missed_defaults.toLocaleString()}</div>
                  <div className="kpi-foot">Out of {metrics.total_observed_defaults.toLocaleString()} observed defaults</div>
                </div>
              </section>
            )}

            {/* Trade-Off Chart + Confusion Matrix & Quick Comparison */}
            <div className="split-2">
              <section className="panel">
                <div className="panel-header">
                  <span className="panel-title">Trade-Off &amp; Capacity Frontier</span>
                  <span className="panel-sub">Sweep &tau; &isin; [0.05, 0.95]</span>
                </div>
                <TradeoffFrontierChart
                  points={curvePoints}
                  activeThreshold={threshold}
                  capacityK={safeCapacity}
                />
              </section>

              {metrics && (
                <section className="panel">
                  <div className="panel-header">
                    <span className="panel-title">Holdout Confusion Matrix (&tau; = {metrics.threshold.toFixed(2)})</span>
                    <span className="panel-sub">N = {metrics.total_accounts.toLocaleString()}</span>
                  </div>

                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Actual Outcome</th>
                        <th>Flagged (&ge; {metrics.threshold.toFixed(2)})</th>
                        <th>Cleared (&lt; {metrics.threshold.toFixed(2)})</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td><strong>Observed Default (1)</strong></td>
                        <td className="c-lime"><strong>{metrics.correct_flags.toLocaleString()}</strong> (TP)</td>
                        <td className="c-red"><strong>{metrics.missed_defaults.toLocaleString()}</strong> (FN)</td>
                      </tr>
                      <tr>
                        <td><strong>Non-Default (0)</strong></td>
                        <td className="c-amber"><strong>{metrics.false_flags.toLocaleString()}</strong> (FP)</td>
                        <td><strong>{metrics.true_negatives.toLocaleString()}</strong> (TN)</td>
                      </tr>
                    </tbody>
                  </table>

                  {comparison && (
                    <div className="justification-box">
                      <strong>Capacity Justification (&tau;={thresholdA.toFixed(2)} vs &tau;={thresholdB.toFixed(2)}): </strong>
                      {comparison.recommendation.justification}
                    </div>
                  )}
                </section>
              )}
            </div>
          </>
        )}

        {/* VIEW 02: SIDE-BY-SIDE THRESHOLD DUEL */}
        {activeTab === "compare" && (
          <section className="panel">
            <div className="panel-header">
              <span className="panel-title">Side-by-Side Threshold Comparison Under Capacity K = {safeCapacity}</span>
              <button type="button" className="btn btn-lime" onClick={handleSnapOptimal}>
                Set Threshold B = Optimal &tau;*
              </button>
            </div>

            <div className="equal-2" style={{ marginBottom: "18px" }}>
              <div className="control-card">
                <div className="control-top">
                  <span className="control-label">Baseline Threshold A</span>
                  <span className="control-value">{thresholdA.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.01"
                  value={thresholdA}
                  onChange={(e) => setThresholdA(parseFloat(e.target.value))}
                  className="slider"
                />
              </div>

              <div className="control-card">
                <div className="control-top">
                  <span className="control-label">Challenger Threshold B</span>
                  <span className="control-value" style={{ color: "var(--accent-lime)" }}>
                    {thresholdB.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.01"
                  value={thresholdB}
                  onChange={(e) => setThresholdB(parseFloat(e.target.value))}
                  className="slider"
                />
              </div>
            </div>

            {comparison && (
              <>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Validation Metric</th>
                      <th>Threshold A (&tau; = {comparison.threshold_a.threshold.toFixed(2)})</th>
                      <th>Threshold B (&tau; = {comparison.threshold_b.threshold.toFixed(2)})</th>
                      <th>Delta (B &minus; A)</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Review Volume (TP + FP)</strong></td>
                      <td>{comparison.threshold_a.review_volume.toLocaleString()}</td>
                      <td>{comparison.threshold_b.review_volume.toLocaleString()}</td>
                      <td className="c-cyan">
                        {comparison.deltas_b_minus_a.review_volume_diff >= 0 ? "+" : ""}
                        {comparison.deltas_b_minus_a.review_volume_diff}
                      </td>
                    </tr>
                    <tr>
                      <td><strong>Correct Flags / Caught Defaults (TP)</strong></td>
                      <td>{comparison.threshold_a.correct_flags.toLocaleString()}</td>
                      <td>{comparison.threshold_b.correct_flags.toLocaleString()}</td>
                      <td className="c-lime">
                        {comparison.deltas_b_minus_a.correct_flags_diff >= 0 ? "+" : ""}
                        {comparison.deltas_b_minus_a.correct_flags_diff}
                      </td>
                    </tr>
                    <tr>
                      <td><strong>False Flags (FP)</strong></td>
                      <td>{comparison.threshold_a.false_flags.toLocaleString()}</td>
                      <td>{comparison.threshold_b.false_flags.toLocaleString()}</td>
                      <td className="c-amber">
                        {comparison.deltas_b_minus_a.false_flags_diff >= 0 ? "+" : ""}
                        {comparison.deltas_b_minus_a.false_flags_diff}
                      </td>
                    </tr>
                    <tr>
                      <td><strong>Missed Defaults (FN)</strong></td>
                      <td>{comparison.threshold_a.missed_defaults.toLocaleString()}</td>
                      <td>{comparison.threshold_b.missed_defaults.toLocaleString()}</td>
                      <td className="c-red">
                        {comparison.deltas_b_minus_a.missed_defaults_diff >= 0 ? "+" : ""}
                        {comparison.deltas_b_minus_a.missed_defaults_diff}
                      </td>
                    </tr>
                    <tr>
                      <td><strong>Default Recall</strong></td>
                      <td>{(comparison.threshold_a.recall * 100).toFixed(2)}%</td>
                      <td>{(comparison.threshold_b.recall * 100).toFixed(2)}%</td>
                      <td>
                        {comparison.deltas_b_minus_a.recall_diff_pct >= 0 ? "+" : ""}
                        {comparison.deltas_b_minus_a.recall_diff_pct}%
                      </td>
                    </tr>
                    <tr>
                      <td><strong>Queue Precision</strong></td>
                      <td>{(comparison.threshold_a.precision * 100).toFixed(2)}%</td>
                      <td>{(comparison.threshold_b.precision * 100).toFixed(2)}%</td>
                      <td>
                        {comparison.deltas_b_minus_a.precision_diff_pct >= 0 ? "+" : ""}
                        {comparison.deltas_b_minus_a.precision_diff_pct}%
                      </td>
                    </tr>
                    <tr>
                      <td><strong>Capacity Status (K = {safeCapacity})</strong></td>
                      <td>
                        {comparison.threshold_a.capacity_analysis.within_capacity ? (
                          <span className="badge-ok">WITHIN CAP</span>
                        ) : (
                          <span className="badge-breach">OVERFLOW</span>
                        )}
                      </td>
                      <td>
                        {comparison.threshold_b.capacity_analysis.within_capacity ? (
                          <span className="badge-ok">WITHIN CAP</span>
                        ) : (
                          <span className="badge-breach">OVERFLOW</span>
                        )}
                      </td>
                      <td>&mdash;</td>
                    </tr>
                  </tbody>
                </table>

                <div className="justification-box">
                  <strong>Operational Decision Rationale: </strong>
                  {comparison.recommendation.justification}
                </div>
              </>
            )}
          </section>
        )}

        {/* VIEW 03: HOLDOUT ACCOUNT BOUNDARY AUDIT */}
        {activeTab === "audit" && (
          <section className="panel">
            <div className="panel-header">
              <span className="panel-title">Holdout Account Audit Near Cutoff &tau; = {threshold.toFixed(2)}</span>
              <span className="panel-sub">Accounts sorted by proximity to active decision boundary</span>
            </div>

            <div style={{ overflowX: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Account ID</th>
                    <th>Risk Score</th>
                    <th>Queue Action</th>
                    <th>Observed Default</th>
                    <th>Outcome Class</th>
                    <th>Credit Limit</th>
                    <th>PAY_0 Status</th>
                    <th>Latest Bill</th>
                    <th>Latest Payment</th>
                  </tr>
                </thead>
                <tbody>
                  {accounts.map((acc) => {
                    const clsColor =
                      acc.classification_outcome.startsWith("Correct")
                        ? "c-lime"
                        : acc.classification_outcome.startsWith("False")
                        ? "c-amber"
                        : acc.classification_outcome.startsWith("Missed")
                        ? "c-red"
                        : "";
                    return (
                      <tr key={acc.holdout_id}>
                        <td><strong>{acc.holdout_id}</strong></td>
                        <td className="c-cyan"><strong>{acc.risk_score.toFixed(4)}</strong></td>
                        <td>{acc.flagged_for_review ? "FLAGGED" : "CLEARED"}</td>
                        <td>{acc.observed_default === 1 ? "Default (1)" : "Non-Default (0)"}</td>
                        <td className={clsColor}><strong>{acc.classification_outcome}</strong></td>
                        <td>{acc.limit_bal.toLocaleString()}</td>
                        <td>{acc.pay_0}</td>
                        <td>{acc.bill_amt1.toLocaleString()}</td>
                        <td>{acc.pay_amt1.toLocaleString()}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* VIEW 04: MODEL SPEC & COEFFICIENTS */}
        {activeTab === "spec" && summary && (
          <div className="split-2">
            <section className="panel">
              <div className="panel-header">
                <span className="panel-title">Leakage Controls &amp; Model Specification</span>
                <span className="panel-sub">Interpretable Baseline</span>
              </div>

              <table className="data-table">
                <tbody>
                  <tr>
                    <td><strong>Dataset</strong></td>
                    <td>{summary.dataset}</td>
                  </tr>
                  <tr>
                    <td><strong>Train / Holdout Split</strong></td>
                    <td>{summary.train_records.toLocaleString()} train / {summary.holdout_records.toLocaleString()} holdout (80/20 stratified)</td>
                  </tr>
                  <tr>
                    <td><strong>Excluded Leakage Columns</strong></td>
                    <td className="c-lime"><strong>{summary.excluded_columns.join(", ")}</strong></td>
                  </tr>
                  <tr>
                    <td><strong>Classifier</strong></td>
                    <td>{summary.model_type}</td>
                  </tr>
                  <tr>
                    <td><strong>Holdout ROC-AUC</strong></td>
                    <td className="c-cyan"><strong>{summary.holdout_discrimination.roc_auc}</strong></td>
                  </tr>
                  <tr>
                    <td><strong>Holdout Brier Score</strong></td>
                    <td><strong>{summary.holdout_discrimination.brier_score}</strong></td>
                  </tr>
                  <tr>
                    <td><strong>Holdout Log-Loss</strong></td>
                    <td><strong>{summary.holdout_discrimination.log_loss}</strong></td>
                  </tr>
                </tbody>
              </table>
            </section>

            <section className="panel">
              <div className="panel-header">
                <span className="panel-title">Top Standardized Feature Weights (Log-Odds)</span>
                <span className="panel-sub">Sorted by |&beta;| magnitude</span>
              </div>

              <table className="data-table">
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Coef (&beta;)</th>
                    <th>Odds Ratio</th>
                    <th>Direction</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.feature_coefficients.slice(0, 12).map((item) => {
                    const widthPct = Math.min(100, Math.round((Math.abs(item.coefficient) / 0.65) * 100));
                    const positive = item.coefficient >= 0;
                    return (
                      <tr key={item.feature}>
                        <td><strong>{item.feature}</strong></td>
                        <td className={positive ? "c-amber" : "c-lime"}>
                          {positive ? "+" : ""}
                          {item.coefficient.toFixed(4)}
                        </td>
                        <td>{item.odds_ratio.toFixed(4)}</td>
                        <td style={{ width: "32%" }}>
                          <div className="coef-bar-bg">
                            <div
                              className="coef-bar-fill"
                              style={{
                                width: `${widthPct}%`,
                                backgroundColor: positive ? "var(--accent-amber)" : "var(--accent-lime)",
                              }}
                            />
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
