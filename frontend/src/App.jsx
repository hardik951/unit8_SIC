import { useState } from 'react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'

function Bars({ scores }) {
  const rows = Object.entries(scores).sort((a, b) => b[1] - a[1])
  return (
    <div>
      {rows.map(([name, p]) => (
        <div className="bar-line" key={name}>
          <span className="bar-name">{name}</span>
          <div className="bar-bg">
            <div className="bar-fill" style={{ width: `${p * 100}%` }} />
          </div>
          <span>{(p * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  )
}

export default function App() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [dragOver, setDragOver] = useState(false)

  function chooseFile(f) {
    if (!f || !f.type.startsWith('image/')) return
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
    setResult(null)
    setError('')
  }

  async function classify() {
    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch(`${API_URL}/classify`, { method: 'POST', body: form })
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail || 'Server error')
      }
      setResult(await res.json())
    } catch (err) {
      setError('Error: ' + err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <div className="card">
        <h1>🌾 Rice Classifier</h1>
        <p className="sub">
          Upload a photo of rice grains on a plain background to get the variety and quality.
        </p>

        <label
          className={`drop ${dragOver ? 'over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            chooseFile(e.dataTransfer.files[0])
          }}
        >
          {file ? file.name : 'Click to choose a photo, or drop one here'}
          <input
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => chooseFile(e.target.files[0])}
          />
        </label>

        {previewUrl && <img className="preview" src={previewUrl} alt="preview" />}

        <button onClick={classify} disabled={!file || loading}>
          {loading ? 'Classifying...' : 'Classify'}
        </button>

        {error && <div className="error">{error}</div>}

        {result && (
          <div className="result">
            {result.low_confidence && (
              <div className="warn">
                Low confidence: this photo may look different from the training data. Try a
                closer photo of the grains on a plain, contrasting background.
              </div>
            )}

            <div className="row">
              <div className="label">Variety</div>
              <div className="answer">
                {result.variety} ({(result.variety_confidence * 100).toFixed(1)}%)
              </div>
              <Bars scores={result.variety_scores} />
              <div className="meta">
                {result.grains_found > 0
                  ? `Based on ${result.grains_found} grains found in the photo`
                  : 'No individual grains found: used the whole image'}
              </div>
            </div>

            <div className="row">
              <div className="label">Quality</div>
              <div className="answer">
                {result.quality} ({(result.quality_confidence * 100).toFixed(1)}%)
              </div>
              <Bars scores={result.quality_scores} />
            </div>
          </div>
        )}
      </div>
    </div>
  )
}