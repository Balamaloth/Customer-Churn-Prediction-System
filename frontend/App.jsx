import { useState } from "react";

const API = "http://localhost:8000";

const RISK_COLOR = {
  "High Risk":   { bg: "#FCEBEB", text: "#A32D2D", dot: "#E24B4A" },
  "Medium Risk": { bg: "#FAEEDA", text: "#854F0B", dot: "#EF9F27" },
  "Low Risk":    { bg: "#EAF3DE", text: "#3B6D11", dot: "#639922" },
};

const FIELD_OPTIONS = {
  partner:           ["Yes", "No"],
  dependents:        ["Yes", "No"],
  phone_service:     ["Yes", "No"],
  internet_service:  ["DSL", "Fiber optic", "No"],
  tech_support:      ["Yes", "No", "No internet service"],
  streaming_tv:      ["Yes", "No", "No internet service"],
  contract:          ["Month-to-month", "One year", "Two year"],
  paperless_billing: ["Yes", "No"],
  payment_method:    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
};

const DEFAULT = {
  tenure: 12, senior_citizen: 0, partner: "No", dependents: "No",
  phone_service: "Yes", internet_service: "Fiber optic",
  tech_support: "No", streaming_tv: "No", contract: "Month-to-month",
  paperless_billing: "Yes", payment_method: "Electronic check",
  monthly_charges: 85.5, total_charges: 1026, support_calls: 3,
};

function RiskBadge({ level }) {
  const c = RISK_COLOR[level] || RISK_COLOR["Low Risk"];
  return (
    <span style={{
      background: c.bg, color: c.text, borderRadius: 20,
      padding: "3px 12px", fontSize: 13, fontWeight: 500,
      display: "inline-flex", alignItems: "center", gap: 6,
    }}>
      <span style={{ width: 8, height: 8, borderRadius: "50%", background: c.dot, display: "inline-block" }} />
      {level}
    </span>
  );
}

function ProbBar({ prob }) {
  const pct = Math.round(prob * 100);
  const color = prob >= 0.7 ? "#E24B4A" : prob >= 0.4 ? "#EF9F27" : "#639922";
  return (
    <div style={{ marginTop: 8 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
        <span style={{ fontSize: 13, color: "var(--color-text-secondary)" }}>Churn probability</span>
        <span style={{ fontSize: 16, fontWeight: 500, color }}>{pct}%</span>
      </div>
      <div style={{ background: "var(--color-background-secondary)", borderRadius: 8, height: 10, overflow: "hidden" }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color, borderRadius: 8, transition: "width 0.6s" }} />
      </div>
    </div>
  );
}

function FieldInput({ k, v, onChange }) {
  const label = k.replace(/_/g, " ").replace(/\b\w/g, l => l.toUpperCase());
  const style = {
    width: "100%", padding: "8px 10px", borderRadius: 8, fontSize: 14,
    border: "1px solid var(--color-border-tertiary)",
    background: "var(--color-background-primary)", color: "var(--color-text-primary)",
    boxSizing: "border-box",
  };
  if (FIELD_OPTIONS[k]) {
    return (
      <div>
        <label style={{ fontSize: 12, color: "var(--color-text-secondary)", display: "block", marginBottom: 3 }}>{label}</label>
        <select value={v} onChange={e => onChange(k, e.target.value)} style={style}>
          {FIELD_OPTIONS[k].map(o => <option key={o}>{o}</option>)}
        </select>
      </div>
    );
  }
  return (
    <div>
      <label style={{ fontSize: 12, color: "var(--color-text-secondary)", display: "block", marginBottom: 3 }}>{label}</label>
      <input type="number" value={v} onChange={e => onChange(k, parseFloat(e.target.value) || 0)} style={style} />
    </div>
  );
}

function SinglePredict() {
  const [form, setForm]       = useState(DEFAULT);
  const [result, setResult]   = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState("");

  const handleChange = (k, v) => setForm(f => ({ ...f, [k]: v }));

  const predict = async () => {
    setLoading(true); setError(""); setResult(null);
    try {
      const res = await fetch(`${API}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
    } catch (e) {
      setError("API error: " + e.message + " — make sure the FastAPI server is running on localhost:8000");
    } finally { setLoading(false); }
  };

  return (
    <div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 16 }}>
        {Object.entries(form).map(([k, v]) => (
          <FieldInput key={k} k={k} v={v} onChange={handleChange} />
        ))}
      </div>
      <button onClick={predict} disabled={loading} style={{
        background: "#185FA5", color: "#fff", border: "none", borderRadius: 8,
        padding: "10px 28px", fontSize: 14, fontWeight: 500, cursor: "pointer",
        opacity: loading ? 0.7 : 1,
      }}>
        {loading ? "Predicting…" : "Predict churn"}
      </button>

      {error && <div style={{ marginTop: 12, color: "#A32D2D", fontSize: 13 }}>{error}</div>}

      {result && (
        <div style={{
          marginTop: 20, padding: 20, borderRadius: 12,
          border: "1px solid var(--color-border-tertiary)",
          background: "var(--color-background-secondary)",
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
            <span style={{ fontWeight: 500 }}>Prediction result</span>
            <RiskBadge level={result.risk_level} />
          </div>
          <ProbBar prob={result.churn_probability} />
          <div style={{ marginTop: 14, fontSize: 13, color: "var(--color-text-secondary)", lineHeight: 1.6 }}>
            <strong style={{ color: "var(--color-text-primary)" }}>Recommendation:</strong> {result.recommendation}
          </div>
        </div>
      )}
    </div>
  );
}

function BatchPredict() {
  const [result,  setResult]  = useState(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState("");

  const upload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setLoading(true); setError(""); setResult(null);
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch(`${API}/predict-batch`, { method: "POST", body: form });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
    } catch (e) {
      setError("API error: " + e.message);
    } finally { setLoading(false); }
  };

  const COLS = ["customer_id", "churn_probability", "risk_level"];

  return (
    <div>
      <label style={{
        display: "inline-block", padding: "10px 20px", borderRadius: 8,
        border: "1.5px dashed var(--color-border-secondary)", cursor: "pointer", fontSize: 14,
        color: "var(--color-text-secondary)",
      }}>
        📂 Upload CSV file
        <input type="file" accept=".csv" onChange={upload} style={{ display: "none" }} />
      </label>
      <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginTop: 6 }}>
        Upload telco_churn.csv or any compatible customer CSV
      </div>

      {loading && <div style={{ marginTop: 12, color: "var(--color-text-secondary)" }}>Processing…</div>}
      {error   && <div style={{ marginTop: 12, color: "#A32D2D", fontSize: 13 }}>{error}</div>}

      {result && (
        <div style={{ marginTop: 20 }}>
          <div style={{ display: "flex", gap: 12, marginBottom: 16 }}>
            {[
              { label: "Total",       val: result.total_customers,          color: "#185FA5" },
              { label: "High risk",   val: result.summary.high_risk,        color: "#E24B4A" },
              { label: "Medium risk", val: result.summary.medium_risk,      color: "#EF9F27" },
              { label: "Low risk",    val: result.summary.low_risk,         color: "#639922" },
            ].map(s => (
              <div key={s.label} style={{
                flex: 1, textAlign: "center", padding: "14px 8px", borderRadius: 10,
                border: "1px solid var(--color-border-tertiary)",
                background: "var(--color-background-secondary)",
              }}>
                <div style={{ fontSize: 22, fontWeight: 500, color: s.color }}>{s.val}</div>
                <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginTop: 2 }}>{s.label}</div>
              </div>
            ))}
          </div>

          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
              <thead>
                <tr style={{ borderBottom: "1px solid var(--color-border-tertiary)" }}>
                  {COLS.map(c => (
                    <th key={c} style={{ textAlign: "left", padding: "8px 10px", fontWeight: 500,
                      color: "var(--color-text-secondary)", whiteSpace: "nowrap" }}>
                      {c.replace(/_/g, " ")}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.predictions.slice(0, 50).map((row, i) => (
                  <tr key={i} style={{ borderBottom: "1px solid var(--color-border-tertiary)" }}>
                    <td style={{ padding: "8px 10px" }}>{row.customer_id}</td>
                    <td style={{ padding: "8px 10px" }}>{(row.churn_probability * 100).toFixed(1)}%</td>
                    <td style={{ padding: "8px 10px" }}><RiskBadge level={row.risk_level} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
            {result.predictions.length > 50 && (
              <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginTop: 8 }}>
                Showing first 50 of {result.predictions.length} customers
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState("single");

  const tabs = [
    { id: "single", label: "Single prediction" },
    { id: "batch",  label: "Batch CSV upload" },
  ];

  return (
    <div style={{ maxWidth: 900, margin: "0 auto", padding: "24px 16px", fontFamily: "var(--font-sans)" }}>
      <div style={{ marginBottom: 24 }}>
        <h1 style={{ fontSize: 22, fontWeight: 500, margin: 0 }}>Customer churn prediction</h1>
        <p style={{ fontSize: 14, color: "var(--color-text-secondary)", margin: "6px 0 0" }}>
          Identify at-risk customers before they leave
        </p>
      </div>

      <div style={{ display: "flex", gap: 4, marginBottom: 24, borderBottom: "1px solid var(--color-border-tertiary)", paddingBottom: 0 }}>
        {tabs.map(t => (
          <button key={t.id} onClick={() => setTab(t.id)} style={{
            padding: "8px 18px", border: "none", cursor: "pointer", fontSize: 14,
            background: "transparent", fontWeight: tab === t.id ? 500 : 400,
            color: tab === t.id ? "var(--color-text-primary)" : "var(--color-text-secondary)",
            borderBottom: tab === t.id ? "2px solid #185FA5" : "2px solid transparent",
            marginBottom: -1,
          }}>
            {t.label}
          </button>
        ))}
      </div>

      {tab === "single" ? <SinglePredict /> : <BatchPredict />}
    </div>
  );
}
