import { useEffect, useRef, useState } from 'react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const MAX_MB = 12
const SUPPORTED_VARIETIES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']

// Same thresholds as the backend GRADES list (indicative scale)
const GRADE_SCALE = [
  { letter: 'A', label: 'Premium', from: 0, to: 5 },
  { letter: 'B', label: 'Good', from: 5, to: 15 },
  { letter: 'C', label: 'Standard', from: 15, to: 30 },
  { letter: 'D', label: 'Low', from: 30, to: 50 },
]
const SCALE_MAX = 50
const GRADE_COLORS = { A: '#1f5a3f', B: '#5f8a4f', C: '#c58b2e', D: '#a8493d' }

const VERDICT_COLORS = { full: '#1f5a3f', mixed: '#c58b2e', broken: '#a8493d' }
const VERDICT_TEXT = { full: 'Full', mixed: 'Mixed', broken: 'Broken' }

// decorative grains for the hero panel (x, y, rotation)
const GRAINS = [
  [70, 60, -28], [150, 40, 14], [235, 70, -12], [320, 48, 30],
  [40, 150, 18], [120, 135, -34], [205, 150, 8], [290, 140, -20], [365, 150, 26],
  [75, 240, -10], [160, 235, 32], [245, 245, -26], [330, 240, 12],
  [110, 330, 22], [200, 325, -16], [290, 335, 36],
]

const pct = (v) => `${(v * 100).toFixed(1)}%`

function confidenceTier(v) {
  if (v >= 0.85) return { text: 'High confidence', cls: 'tier-high' }
  if (v >= 0.6) return { text: 'Moderate confidence', cls: 'tier-mid' }
  return { text: 'Low confidence', cls: 'tier-low' }
}

/* ------------------------------------------------------------------ */
/* small pieces                                                        */
/* ------------------------------------------------------------------ */

function Logo({ size = 30 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="#1f4d3a" />
      <ellipse cx="12" cy="16" rx="3.6" ry="9" transform="rotate(-24 12 16)" fill="#fbf8f1" />
      <ellipse cx="20.5" cy="16" rx="3.6" ry="9" transform="rotate(24 20.5 16)" fill="#a9bfa6" />
    </svg>
  )
}

function useServerStatus() {
  const [status, setStatus] = useState('checking')
  useEffect(() => {
    let alive = true
    async function ping() {
      const ctrl = new AbortController()
      const timer = setTimeout(() => ctrl.abort(), 4000)
      try {
        const res = await fetch(`${API_URL}/health`, { signal: ctrl.signal })
        if (alive) setStatus(res.ok ? 'online' : 'offline')
      } catch {
        if (alive) setStatus('offline')
      } finally {
        clearTimeout(timer)
      }
    }
    ping()
    const id = setInterval(ping, 20000)
    return () => { alive = false; clearInterval(id) }
  }, [])
  return status
}

function Bars({ scores, highlight }) {
  const rows = Object.entries(scores).sort((a, b) => b[1] - a[1])
  return (
    <div className="bars">
      {rows.map(([name, p]) => (
        <div className={`bar-row ${name === highlight ? 'is-top' : ''}`} key={name}>
          <span className="bar-name">{name}</span>
          <div className="bar-track"><div className="bar-fill" style={{ width: `${p * 100}%` }} /></div>
          <span className="bar-value">{pct(p)}</span>
        </div>
      ))}
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* navigation + hero                                                   */
/* ------------------------------------------------------------------ */

function Nav({ serverStatus }) {
  const label = { checking: 'Checking server', online: 'Server online', offline: 'Server offline' }[serverStatus]
  return (
    <header className="nav">
      <div className="container nav-inner">
        <a className="brand" href="#top">
          <Logo />
          <span>GrainSight</span>
        </a>
        <nav className="nav-links" aria-label="Main">
          <a href="#modules">Modules</a>
          <a href="#analyse">Analyse</a>
        </nav>
        <div className="nav-right">
          <span className={`status status-${serverStatus}`} title="Status of the analysis server">
            <i /> {label}
          </span>
          <a className="btn btn-primary btn-sm" href="#analyse">Analyse a sample</a>
        </div>
      </div>
    </header>
  )
}

function Hero() {
  return (
    <section className="hero" id="top">
      <div className="container hero-grid">
        <div className="hero-copy">
          <h1>Know your rice before it changes hands.</h1>
          <p className="lead">
            GrainSight identifies the variety and assesses the quality of a rice sample from a
            single photograph, so traders, mills and inspectors can make faster, more consistent
            decisions.
          </p>
          <div className="hero-actions">
            <a className="btn btn-primary" href="#analyse">Analyse a sample</a>
          </div>
        </div>

        <div className="hero-visual" aria-hidden="true">
          <svg viewBox="0 0 420 380" role="img">
            {GRAINS.map(([x, y, r], i) => (
              <ellipse
                key={i}
                cx={x} cy={y} rx="10" ry="34"
                transform={`rotate(${r} ${x} ${y})`}
                fill={i % 4 === 0 ? '#a9bfa6' : '#f4efe2'}
                opacity={0.55 + (i % 5) * 0.09}
              />
            ))}
          </svg>
        </div>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ */
/* modules                                                             */
/* ------------------------------------------------------------------ */

function Modules({ onOpen }) {
  return (
    <section className="section" id="modules">
      <div className="container">
        <div className="section-head">
          <h2>Everything you need to assess a sample</h2>
          <p>Upload once and switch between the two views of the analysis.</p>
        </div>

        <div className="modules">
          <article className="module">
            <div className="module-icon">
              <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 21c0-6 0-10 0-16" />
                <path d="M12 9c-3 0-5-2-5-5 3 0 5 2 5 5z" />
                <path d="M12 9c3 0 5-2 5-5-3 0-5 2-5 5z" />
                <path d="M12 15c-3 0-5-2-5-5 3 0 5 2 5 5z" />
                <path d="M12 15c3 0 5-2 5-5-3 0-5 2-5 5z" />
              </svg>
            </div>
            <h3>Variety Identification</h3>
            <p>
              Looks at every grain in the photograph, labels it whole or broken, and reports the
              share of each, with a Full, Mixed or Broken verdict and an A to D grade.
            </p>
            <ul className="checks">
              <li>Full, Mixed or Broken verdict</li>
              <li>Share of whole and broken grains</li>
              <li>Quality grade, A to D</li>
            </ul>
            <div className="chips">
              {SUPPORTED_VARIETIES.map((v) => <span key={v}>{v}</span>)}
            </div>
            <button className="btn btn-outline" onClick={() => onOpen('variety')}>Open module</button>
          </article>

          <article className="module">
            <div className="module-icon">
              <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 3v18" />
                <path d="M5 7h14" />
                <path d="M5 7l-3 7a3.5 3.5 0 0 0 6 0L5 7z" />
                <path d="M19 7l-3 7a3.5 3.5 0 0 0 6 0L19 7z" />
                <path d="M8 21h8" />
              </svg>
            </div>
            <h3>Quality Assessment</h3>
            <p>
              Measures the length of each grain to estimate the share of broken grains, and
              grades the sample on a clear A to D scale.
            </p>
            <ul className="checks">
              <li>Quality grade, A to D</li>
              <li>Percentage of broken grains</li>
              <li>Quality model verdict with confidence</li>
            </ul>
            <div className="mini-scale" aria-label="Grade scale">
              {GRADE_SCALE.map((g) => (
                <span key={g.letter} style={{ background: GRADE_COLORS[g.letter] }}>{g.letter}</span>
              ))}
            </div>
            <button className="btn btn-outline" onClick={() => onOpen('quality')}>Open module</button>
          </article>
        </div>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ */
/* results                                                             */
/* ------------------------------------------------------------------ */

function VarietyView({ r }) {
  const tier = confidenceTier(r.variety_confidence)
  return (
    <div className="result-body">
      <div className="result-kicker">Identified variety</div>
      <div className="result-title">{r.variety}</div>

      <div className="confidence">
        <div className="confidence-top">
          <span className={`tier ${tier.cls}`}>{tier.text}</span>
          <strong>{pct(r.variety_confidence)}</strong>
        </div>
        <div className="bar-track big"><div className="bar-fill" style={{ width: `${r.variety_confidence * 100}%` }} /></div>
      </div>

      {r.low_confidence && (
        <div className="note">
          The model is not very sure about this photo. Try a closer shot on a plain, contrasting
          background.
        </div>
      )}

      <div className="tile-row">
        <div className="tile">
          <span className="label">Grains analysed</span>
          <strong>{r.grains_found > 0 ? r.grains_found : 'Whole image'}</strong>
          <span className="muted">
            {r.grains_found > 0 ? 'Each grain classified, results combined' : 'No separate grains were found'}
          </span>
        </div>
      </div>

      <div className="label block-label">Score for each supported variety</div>
      <Bars scores={r.variety_scores} highlight={r.variety} />
    </div>
  )
}

function QualityView({ r }) {
  const gradeColor = GRADE_COLORS[r.grade] || '#6b7468'
  const measured = r.percent_broken !== null && r.percent_broken !== undefined
  const marker = measured ? (Math.min(r.percent_broken, SCALE_MAX) / SCALE_MAX) * 100 : null
  const hasCounts = r.grains_assessed > 0
  const counts = { full: r.grains_full, mixed: r.grains_mixed, broken: r.grains_broken }
  const order = ['full', 'mixed', 'broken']

  return (
    <div className="result-body">
      <div className="result-kicker">Sample quality</div>
      <div className="result-title" style={{ color: VERDICT_COLORS[r.quality] }}>
        {VERDICT_TEXT[r.quality] || r.quality}
      </div>
      <div className="muted" style={{ marginBottom: 14 }}>
        {hasCounts ? `${r.grains_assessed} grains assessed` : 'Judged from the whole photo'}
        {r.grade_source === 'estimated' && ' · few grains found, treat as a rough result'}
      </div>

      <div className="split">
        {order.map((k) => (
          <div key={k} className="split-seg"
               style={{ width: `${(r.quality_scores[k] || 0) * 100}%`, background: VERDICT_COLORS[k] }} />
        ))}
      </div>
      <div className="split-legend">
        {order.map((k) => (
          <span key={k}>
            <i style={{ background: VERDICT_COLORS[k] }} />
            {VERDICT_TEXT[k]} {hasCounts ? `${counts[k]} · ` : ''}{pct(r.quality_scores[k] || 0)}
          </span>
        ))}
      </div>

      <div className="grade-row">
        <div className="grade-chip" style={{ background: gradeColor }}>{r.grade}</div>
        <div>
          <strong>{r.grade_label} grade</strong>
          {measured && <span className="muted"> · {r.percent_broken}% broken grains</span>}
        </div>
      </div>

      {measured && (
        <div className="scale">
          <div className="label block-label">Where this sample sits on the scale</div>
          <div className="scale-bar">
            {GRADE_SCALE.map((g) => (
              <div
                key={g.letter}
                className="scale-zone"
                style={{ width: `${((g.to - g.from) / SCALE_MAX) * 100}%`, background: GRADE_COLORS[g.letter] }}
              >{g.letter}</div>
            ))}
            <div className="scale-marker" style={{ left: `${marker}%` }} />
          </div>
          <div className="scale-legend">
            {GRADE_SCALE.map((g) => (
              <span key={g.letter}>
                <b style={{ color: GRADE_COLORS[g.letter] }}>{g.letter}</b>{' '}
                {g.letter === 'D' ? `over ${g.from}%` : `up to ${g.to}%`}
              </span>
            ))}
          </div>
        </div>
      )}

      {r.low_confidence && (
        <div className="note" style={{ marginTop: 16 }}>
          One of the models is not very sure about this photo. Try a closer shot on a plain background.
        </div>
      )}
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* analysis workspace                                                  */
/* ------------------------------------------------------------------ */

const TABS = [
  { key: 'variety', label: 'Variety Identification' },
  { key: 'quality', label: 'Quality Assessment' },
]

function Workspace({ tab, setTab }) {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [fileError, setFileError] = useState('')
  const [status, setStatus] = useState('idle') // idle | loading | done | error
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [elapsed, setElapsed] = useState(0)
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef(null)

  // free the preview URL when it changes
  useEffect(() => {
    return () => { if (previewUrl) URL.revokeObjectURL(previewUrl) }
  }, [previewUrl])

  // elapsed-time counter while analysing
  useEffect(() => {
    if (status !== 'loading') return
    setElapsed(0)
    const id = setInterval(() => setElapsed((s) => s + 1), 1000)
    return () => clearInterval(id)
  }, [status])

  function chooseFile(f) {
    if (!f) return
    if (!f.type.startsWith('image/')) {
      setFileError('Please choose an image file (JPG, PNG or WebP).')
      return
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setFileError(`That image is larger than ${MAX_MB} MB. Please choose a smaller photo.`)
      return
    }
    setFileError('')
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
    setResult(null)
    setError(null)
    setStatus('idle')
  }

  function removeFile() {
    setFile(null)
    setPreviewUrl(null)
    setResult(null)
    setError(null)
    setStatus('idle')
    setFileError('')
    if (inputRef.current) inputRef.current.value = ''
  }

  async function analyse() {
    if (!file) return
    setStatus('loading')
    setError(null)
    setResult(null)

    const ctrl = new AbortController()
    const timer = setTimeout(() => ctrl.abort(), 90000)
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch(`${API_URL}/classify`, { method: 'POST', body: form, signal: ctrl.signal })
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        const e = new Error(body.detail || `The server returned an error (${res.status}).`)
        e.kind = res.status === 400 ? 'invalid' : 'server'
        throw e
      }
      setResult(await res.json())
      setStatus('done')
    } catch (err) {
      let kind = err.kind
      let message = err.message
      if (err.name === 'AbortError') {
        kind = 'timeout'
        message = 'The analysis took too long and was stopped.'
      } else if (!kind) {
        kind = 'network'
        message = 'The analysis server could not be reached.'
      }
      setError({ kind, message })
      setStatus('error')
    } finally {
      clearTimeout(timer)
    }
  }

  const errorHelp = {
    network: 'Check that the backend is running: open a terminal in the project folder and run "uvicorn main:app --reload".',
    invalid: 'The file could not be read as an image. Try a JPG or PNG photo.',
    server: 'Something went wrong while running the models. Check the backend terminal for details.',
    timeout: 'Try again with a smaller or closer photo.',
  }

  return (
    <section className="section section-tint" id="analyse">
      <div className="container">
        <div className="section-head">
          <h2>Analyse a sample</h2>
          <p>Add one photograph, run the analysis, and review each module.</p>
        </div>

        <div className="tabs" role="tablist" aria-label="Module">
          {TABS.map((t) => (
            <button
              key={t.key}
              role="tab"
              aria-selected={tab === t.key}
              className={`tab ${tab === t.key ? 'active' : ''}`}
              onClick={() => setTab(t.key)}
            >{t.label}</button>
          ))}
        </div>

        <div className="workspace">
          {/* ---------------- upload ---------------- */}
          <div className="card upload-card">
            <div className="card-title">1. Sample photo</div>

            <div
              className={`dropzone ${dragOver ? 'over' : ''} ${previewUrl ? 'filled' : ''}`}
              role="button"
              tabIndex={0}
              aria-label="Choose or drop a photo"
              onClick={() => inputRef.current && inputRef.current.click()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  inputRef.current && inputRef.current.click()
                }
              }}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragOver(false)
                chooseFile(e.dataTransfer.files[0])
              }}
            >
              {previewUrl ? (
                <img src={previewUrl} alt="Selected rice sample" />
              ) : (
                <div className="dz-empty">
                  <svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M12 16V4" /><path d="M7 9l5-5 5 5" /><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
                  </svg>
                  <strong>Drop a photo here</strong>
                  <span>or click to browse · JPG, PNG, WebP up to {MAX_MB} MB</span>
                </div>
              )}
              <input
                ref={inputRef}
                type="file"
                accept="image/*"
                hidden
                onChange={(e) => chooseFile(e.target.files[0])}
              />
            </div>

            {fileError && <div className="inline-error" role="alert">{fileError}</div>}

            {file && (
              <div className="file-row">
                <div className="file-meta">
                  <span className="file-name">{file.name}</span>
                  <span className="muted small">{(file.size / 1024 / 1024).toFixed(2)} MB</span>
                </div>
                <div className="file-actions">
                  <button className="link-btn" onClick={() => inputRef.current && inputRef.current.click()}>Replace</button>
                  <button className="link-btn danger" onClick={removeFile}>Remove</button>
                </div>
              </div>
            )}

            <button className="btn btn-primary btn-block" onClick={analyse} disabled={!file || status === 'loading'}>
              {status === 'loading' ? 'Analysing…' : 'Run analysis'}
            </button>

            <div className="guidance">
              <div className="label">For the most reliable result</div>
              <ul>
                <li>Spread grains on a plain, contrasting surface</li>
                <li>Keep grains apart, not touching or piled</li>
                <li>Shoot from directly above in even light</li>
                <li>Include at least 30 grains</li>
              </ul>
            </div>
          </div>

          {/* ---------------- results ---------------- */}
          <div className="card result-card" aria-live="polite">
            <div className="card-title">
              2. {tab === 'variety' ? 'Variety Identification' : 'Quality Assessment'}
            </div>

            {status === 'idle' && !result && (
              <div className="empty">
                <svg viewBox="0 0 120 90" width="120" height="90" aria-hidden="true">
                  <ellipse cx="42" cy="46" rx="7" ry="26" transform="rotate(-24 42 46)" fill="#dfe7d9" />
                  <ellipse cx="66" cy="46" rx="7" ry="26" transform="rotate(8 66 46)" fill="#e9e2cf" />
                  <ellipse cx="88" cy="48" rx="7" ry="26" transform="rotate(30 88 48)" fill="#cbd9c6" />
                </svg>
                <strong>No analysis yet</strong>
                <span>
                  {file
                    ? 'Your photo is ready. Select “Run analysis” to see the results.'
                    : 'Add a photo of your rice sample to see the results here.'}
                </span>
              </div>
            )}

            {status === 'loading' && (
              <div className="loading">
                <div className="progress"><span /></div>
                <strong>Analysing your sample</strong>
                <span className="muted">
                  Finding grains, then running the variety and quality models. This usually takes a
                  few seconds; the first request after starting the server can take longer.
                </span>
                <span className="timer">{elapsed}s elapsed</span>
                <div className="skeleton s1" /><div className="skeleton s2" /><div className="skeleton s3" />
              </div>
            )}

            {status === 'error' && error && (
              <div className="error-panel" role="alert">
                <strong>
                  {{ network: 'Server not reachable', invalid: 'Could not read the image', server: 'Analysis failed', timeout: 'Analysis timed out' }[error.kind]}
                </strong>
                <span>{error.message}</span>
                <span className="muted">{errorHelp[error.kind]}</span>
                <button className="btn btn-outline btn-sm" onClick={analyse}>Try again</button>
              </div>
            )}

            {status === 'done' && result && (
              tab === 'variety' ? <VarietyView r={result} /> : <QualityView r={result} />
            )}
          </div>
        </div>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ */

export default function App() {
  const serverStatus = useServerStatus()
  const [tab, setTab] = useState('variety')

  function openModule(key) {
    setTab(key)
    const el = document.getElementById('analyse')
    if (el) el.scrollIntoView({ behavior: 'smooth' })
  }

  return (
    <>
      <Nav serverStatus={serverStatus} />
      <main>
        <Hero />
        <Modules onOpen={openModule} />
        <Workspace tab={tab} setTab={setTab} />
      </main>
    </>
  )
}