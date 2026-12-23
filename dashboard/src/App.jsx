import { useCallback, useEffect, useState } from 'react'
import './App.css'

const API = "https://nads-anomaly-detection-dashboard.onrender.com/api"

const formatProbability = (p) => `${(p * 100).toFixed(p < 0.01 ? 2 : 1)}%`
const formatNumber = (n) => Number(n).toLocaleString('en-US', { maximumFractionDigits: 6 })

function Badge({ verdict }) {
  return <span className={`badge ${verdict}`}>{verdict === 'anomaly' ? 'Anomaly' : 'Benign'}</span>
}

function StatCard({ label, value }) {
  return (
    <div className={`card ${value === undefined ? 'skeleton' : ''}`}>
      <div className="label">{label}</div>
      <div className="value">{value}</div>
    </div>
  )
}

function ProbabilityBar({ probability, verdict }) {
  return (
    <div className="bar">
      <div className="bar-track">
        <div
          className={`bar-fill ${verdict === 'benign' ? 'low' : ''}`}
          style={{ width: `${Math.max(probability * 100, 2)}%` }}
        />
      </div>
      <span>{formatProbability(probability)}</span>
    </div>
  )
}

function Dashboard({ summary, records, error, autoRefresh, setAutoRefresh, onRefresh, onSelect }) {
  return (
    <>
      <section className="cards" aria-label="Summary">
        <StatCard label="Records checked" value={summary?.records_checked.toLocaleString()} />
        <StatCard label="Anomalies" value={summary?.anomalies_flagged.toLocaleString()} />
        <StatCard label="Benign" value={summary?.benign.toLocaleString()} />
        <StatCard label="Accuracy" value={summary ? `${(summary.accuracy * 100).toFixed(1)}%` : undefined} />
      </section>

      <div className="feed-head">
        <h2>Live feed</h2>
        <div className="actions">
          <label className="toggle">
            <input type="checkbox" checked={autoRefresh} onChange={(e) => setAutoRefresh(e.target.checked)} />
            Auto-refresh
          </label>
          <button className="btn primary" onClick={onRefresh}>Refresh</button>
        </div>
      </div>

      {error && <div className="error" role="alert">{error}</div>}

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Attack type</th>
              <th>Verdict</th>
              <th>Probability</th>
              <th className="num">Correct</th>
            </tr>
          </thead>
          <tbody>
            {records.map((r) => (
              <tr
                key={r.id}
                tabIndex={0}
                onClick={() => onSelect(r)}
                onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && onSelect(r)}
              >
                <td>{r.id}</td>
                <td>{r.attack_type}</td>
                <td><Badge verdict={r.predicted} /></td>
                <td><ProbabilityBar probability={r.anomaly_probability} verdict={r.predicted} /></td>
                <td className="num">{r.correct ? 'Yes' : 'No'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function Details({ record, onBack }) {
  return (
    <>
      <button className="btn back" onClick={onBack}>&larr; Back to dashboard</button>

      <section className="hero">
        <div>
          <div className="small">Anomaly probability</div>
          <div className="big">{formatProbability(record.anomaly_probability)}</div>
        </div>
        <div>
          <Badge verdict={record.predicted} />
          <div className="meta">
            Record {record.id} &middot; Attack type: {record.attack_type} &middot;{' '}
            {record.correct ? 'Model was correct' : 'Model was wrong'}
          </div>
        </div>
      </section>

      <section className="features">
        <h2>Network features</h2>
        <div className="feature-grid">
          {Object.entries(record.features).map(([name, value]) => (
            <div className="feature" key={name}>
              <span>{name}</span>
              <span>{formatNumber(value)}</span>
            </div>
          ))}
        </div>
      </section>
    </>
  )
}

export default function App() {
  const [online, setOnline] = useState(null)
  const [summary, setSummary] = useState(null)
  const [records, setRecords] = useState([])
  const [error, setError] = useState('')
  const [autoRefresh, setAutoRefresh] = useState(false)
  const [selected, setSelected] = useState(null)

  const load = useCallback(async () => {
    try {
      const [health, sum, stream] = await Promise.all([
        fetch(`${API}/health`).then((r) => r.json()),
        fetch(`${API}/summary?n=2000`).then((r) => r.json()),
        fetch(`${API}/stream?n=8`).then((r) => r.json()),
      ])
      setOnline(health.status === 'ok')
      setSummary(sum)
      setRecords(stream.records)
      setError('')
    } catch {
      setOnline(false)
      setError('Cannot reach the API. Start it with: python3 api/server.py')
    }
  }, [])

  useEffect(() => {
    const first = setTimeout(load, 0)
    return () => clearTimeout(first)
  }, [load])

  useEffect(() => {
    if (!autoRefresh || selected) return
    const id = setInterval(load, 5000)
    return () => clearInterval(id)
  }, [autoRefresh, selected, load])

  return (
    <div className="app">
      <header className="topbar">
        <h1>Network Anomaly Monitor</h1>
        <div className="status">
          <span className={`dot ${online === null ? '' : online ? 'online' : 'offline'}`} />
          {online === null ? 'Connecting...' : online ? 'API online' : 'API offline'}
        </div>
      </header>

      {selected ? (
        <Details record={selected} onBack={() => setSelected(null)} />
      ) : (
        <Dashboard
          summary={summary}
          records={records}
          error={error}
          autoRefresh={autoRefresh}
          setAutoRefresh={setAutoRefresh}
          onRefresh={load}
          onSelect={setSelected}
        />
      )}
    </div>
  )
}
