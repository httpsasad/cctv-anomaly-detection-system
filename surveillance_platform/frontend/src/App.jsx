import { useState, useEffect, useRef, useCallback } from 'react'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  CartesianGrid, ReferenceLine,
} from 'recharts'
import { format, fromUnixTime } from 'date-fns'
import './index.css'

// ─── Config ───────────────────────────────────────────────────────────────────
const API  = '/api'
const WS   = `ws://${window.location.host}/ws/alerts`
const FEED = '/stream/feed'
const MAX_INCIDENTS = 120

// ─── Helpers ──────────────────────────────────────────────────────────────────
const fmtTime  = ts  => { try { return format(fromUnixTime(ts), 'HH:mm:ss') } catch { return '—' } }
const fmtHour  = ep  => { try { return format(fromUnixTime(ep), 'HH:mm')   } catch { return '' } }
const fmtDate  = ts  => { try { return format(fromUnixTime(ts), 'dd MMM') }   catch { return '' } }
const bgrToRgb = col => { if (!col || col.length !== 3) return 'rgb(56, 189, 248)'; return `rgb(${col[2]}, ${col[1]}, ${col[0]})`; }
const getSnapshotUrl = path => { if (!path) return ''; const filename = path.replace(/^.*[\\/]/, ''); return `/snapshots/${filename}`; }

// ─── Custom Chart Tooltip ─────────────────────────────────────────────────────
function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="chart-tooltip">
      <div className="tooltip-label">{fmtHour(label)}</div>
      {payload.map(p => (
        <div className="tooltip-row" key={p.dataKey}>
          <span className="tooltip-dot" style={{ background: p.fill }} />
          <span style={{ color: p.fill }}>{p.name}</span>
          <span style={{ color: '#e2eaf6' }}>{p.value}</span>
        </div>
      ))}
    </div>
  )
}

// ─── Live Clock ───────────────────────────────────────────────────────────────
function LiveClock() {
  const [t, setT] = useState(new Date())
  useEffect(() => {
    const id = setInterval(() => setT(new Date()), 1000)
    return () => clearInterval(id)
  }, [])
  return <span className="clock">{format(t, 'HH:mm:ss · dd MMM yyyy')}</span>
}

// ─── Incident Item ────────────────────────────────────────────────────────────
function IncidentItem({ incident, onDelete, onClick }) {
  const type = incident.event_type || 'UNKNOWN'
  const meta = incident.metadata || {}
  const extras = []
  if (meta.dwell_s > 0)              extras.push(`${meta.dwell_s}s dwell`)
  if (meta.avg_speed_px > 0)         extras.push(`${meta.avg_speed_px} px/f`)
  if (meta.total_distance_px > 0)    extras.push(`${Math.round(meta.total_distance_px)}px dist`)

  return (
    <div className={`incident-item ${type}`} onClick={() => onClick && onClick(incident)} style={{ cursor: 'pointer' }}>
      <div className={`inc-dot ${type}`} />
      <div className="inc-info">
        <div className={`inc-type ${type}`}>{type}</div>
        <div className="inc-meta">
          Track #{incident.object_id} &middot; {incident.class_name || 'object'} &middot; {incident.zone_name || '—'}
        </div>
        {extras.length > 0 && (
          <div className="inc-detail">{extras.join('  ·  ')}</div>
        )}
      </div>
      <div className="inc-right">
        <span className="inc-time">{fmtTime(incident.timestamp)}</span>
        <button
          className="inc-del"
          title="Delete incident"
          onClick={(e) => { e.stopPropagation(); onDelete(incident.id); }}
        >✕</button>
      </div>
    </div>
  )
}

// ─── App ──────────────────────────────────────────────────────────────────────
export default function App() {
  const [incidents, setIncidents] = useState([])
  const [chartData, setChartData] = useState([])
  const [summary,   setSummary]   = useState({})
  const [zones,     setZones]     = useState([])
  const [wsStatus,  setWsStatus]  = useState('connecting')
  const [feedAlive, setFeedAlive] = useState(true)
  const [filter,    setFilter]    = useState('ALL')
  const [selectedIncident, setSelectedIncident] = useState(null)
  const [editorMode, setEditorMode] = useState(false)
  const [newZoneName, setNewZoneName] = useState('')
  const [newZoneRestricted, setNewZoneRestricted] = useState(true)
  const [newZoneThreshold, setNewZoneThreshold] = useState(8.0)
  const [drawingPoints, setDrawingPoints] = useState([])
  const [hoveredZone, setHoveredZone] = useState(null)
  const [sourceModalOpen, setSourceModalOpen] = useState(false)
  const [sourceTab, setSourceTab] = useState('upload') // 'upload' | 'camera' | 'presets'
  const [webcamIndex, setWebcamIndex] = useState('0')
  const [rtspUrl, setRtspUrl] = useState('')
  const [pipelineInfo, setPipelineInfo] = useState({ running: false, source: '', source_type: '', telemetry: {} })
  const [uploading, setUploading] = useState(false)
  const [soundEnabled, setSoundEnabled] = useState(true)
  const [flashAlert, setFlashAlert] = useState(false)
  const [selectedClasses, setSelectedClasses] = useState([0])
  const wsRef = useRef(null)

  // ── Audio Alert Synthesizer ───────────────────────────────────────────────
  const playAlertSiren = useCallback(() => {
    if (!soundEnabled) return
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)()
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = 'sawtooth'
      osc.frequency.setValueAtTime(880, ctx.currentTime)
      osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.3)
      gain.gain.setValueAtTime(0.35, ctx.currentTime)
      gain.gain.linearRampToValueAtTime(0.01, ctx.currentTime + 0.35)
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start()
      osc.stop(ctx.currentTime + 0.35)
    } catch {}
  }, [soundEnabled])

  // ── Derived counts ────────────────────────────────────────────────────────
  const total      = incidents.length
  const intrusions = incidents.filter(i => i.event_type === 'INTRUSION').length
  const loiterings = incidents.filter(i => i.event_type === 'LOITERING').length

  // ── Filtered list ─────────────────────────────────────────────────────────
  const filtered = filter === 'ALL'
    ? incidents
    : incidents.filter(i => i.event_type === filter)

  // ── Fetch helpers ─────────────────────────────────────────────────────────
  const fetchIncidents = useCallback(async () => {
    try {
      const r = await fetch(`${API}/incidents?limit=80`)
      const d = await r.json()
      setIncidents(d.incidents || [])
    } catch {}
  }, [])

  const fetchChart = useCallback(async () => {
    try {
      const r = await fetch(`${API}/analytics/hourly?hours=12`)
      const d = await r.json()
      const byHour = {}
      for (const row of d.data || []) {
        if (!byHour[row.hour_epoch]) byHour[row.hour_epoch] = { hour: row.hour_epoch }
        byHour[row.hour_epoch][row.event_type] = row.count
      }
      setChartData(Object.values(byHour).sort((a, b) => a.hour - b.hour))
    } catch {}
  }, [])

  const fetchSummary = useCallback(async () => {
    try {
      const r = await fetch(`${API}/analytics/summary`)
      const d = await r.json()
      setSummary(d)
    } catch {}
  }, [])

  const fetchZones = useCallback(async () => {
    try {
      const r = await fetch(`${API}/zones`)
      const d = await r.json()
      setZones(d.zones || [])
    } catch {}
  }, [])

  const fetchPipelineStatus = useCallback(async () => {
    try {
      const r = await fetch(`${API}/pipeline/status`)
      const d = await r.json()
      setPipelineInfo(d)
    } catch {}
  }, [])

  const handleStartPipeline = async (source, sourceType = 'file') => {
    try {
      const res = await fetch(`${API}/pipeline/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source, source_type: sourceType, allowed_classes: selectedClasses })
      })
      if (res.ok) {
        fetchPipelineStatus()
        setSourceModalOpen(false)
        setFeedAlive(true)
      } else {
        const err = await res.json()
        alert(err.detail || 'Failed to start pipeline')
      }
    } catch (e) {
      alert('Error starting stream: ' + e.message)
    }
  }

  const handleStopPipeline = async () => {
    try {
      await fetch(`${API}/pipeline/stop`, { method: 'POST' })
      fetchPipelineStatus()
    } catch {}
  }

  const handleUploadVideo = async (file) => {
    if (!file) return
    setUploading(true)
    const formData = new FormData()
    formData.append('file', file)
    try {
      const res = await fetch(`${API}/pipeline/upload`, {
        method: 'POST',
        body: formData
      })
      if (res.ok) {
        fetchPipelineStatus()
        setSourceModalOpen(false)
        setFeedAlive(true)
      } else {
        const err = await res.json()
        alert(err.detail || 'Failed to upload video')
      }
    } catch (e) {
      alert('Error uploading video: ' + e.message)
    } finally {
      setUploading(false)
    }
  }

  // ── Initial load + polling ────────────────────────────────────────────────
  useEffect(() => {
    fetchIncidents()
    fetchChart()
    fetchSummary()
    fetchZones()
    fetchPipelineStatus()
    const id = setInterval(() => {
      fetchIncidents()
      fetchChart()
      fetchSummary()
      fetchPipelineStatus()
    }, 10_000)
    return () => clearInterval(id)
  }, [fetchIncidents, fetchChart, fetchSummary, fetchZones, fetchPipelineStatus])

  // ── WebSocket ─────────────────────────────────────────────────────────────
  useEffect(() => {
    const connect = () => {
      try {
        const ws = new WebSocket(WS)
        wsRef.current = ws
        ws.onopen  = () => setWsStatus('live')
        ws.onclose = () => { setWsStatus('offline'); setTimeout(connect, 3000) }
        ws.onerror = () => ws.close()
        ws.onmessage = (e) => {
          try {
            const ev = JSON.parse(e.data)
            setIncidents(prev => [ev, ...prev].slice(0, MAX_INCIDENTS))
            if (ev.event_type === 'INTRUSION') {
              playAlertSiren()
              setFlashAlert(true)
              setTimeout(() => setFlashAlert(false), 1200)
            }
            fetchChart()
            fetchSummary()
          } catch {}
        }
      } catch {
        setWsStatus('offline')
        setTimeout(connect, 3000)
      }
    }
    connect()
    return () => wsRef.current?.close()
  }, [fetchChart, fetchSummary, playAlertSiren])

  // ── Delete incident ───────────────────────────────────────────────────────
  const handleDelete = useCallback(async (id) => {
    if (!id) return
    try {
      await fetch(`${API}/incidents/${id}`, { method: 'DELETE' })
      setIncidents(prev => prev.filter(i => i.id !== id))
      fetchSummary()
      if (selectedIncident?.id === id) {
        setSelectedIncident(null)
      }
    } catch {}
  }, [fetchSummary, selectedIncident])

  // ── Zone Management Handlers ──────────────────────────────────────────────
  const handleDeleteZone = async (name) => {
    if (!name) return
    try {
      await fetch(`${API}/zones/${name}`, { method: 'DELETE' })
      fetchZones()
    } catch {}
  }

  const handleSaveZone = async () => {
    if (!newZoneName.trim() || drawingPoints.length < 3) return
    const payload = {
      name: newZoneName.trim(),
      polygon: drawingPoints,
      restricted: newZoneRestricted,
      loiter_threshold_s: Number(newZoneThreshold),
      color: newZoneRestricted ? [0, 0, 220] : [0, 165, 255]
    }
    try {
      const res = await fetch(`${API}/zones`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      })
      if (res.ok) {
        fetchZones()
        setNewZoneName('')
        setDrawingPoints([])
        setEditorMode(false)
      } else {
        const err = await res.json()
        alert(err.detail || 'Failed to save zone')
      }
    } catch {}
  }

  const handleSvgClick = (e) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const x = Math.round(((e.clientX - rect.left) / rect.width) * 640)
    const y = Math.round(((e.clientY - rect.top) / rect.height) * 480)
    setDrawingPoints(prev => [...prev, [x, y]])
  }

  // ── Feed error ────────────────────────────────────────────────────────────
  const handleImgError = () => setFeedAlive(false)
  const handleImgLoad  = () => setFeedAlive(true)

  // ── Zone pill helper ──────────────────────────────────────────────────────
  const getZoneClass = (z) => z.restricted ? 'restricted' : 'monitor'

  // ── Render ────────────────────────────────────────────────────────────────
  return (
    <div className={`app ${flashAlert ? 'flash-alert' : ''}`}>

      {/* ── Topbar ── */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">🛡️</div>
          <div className="brand-text">
            <h1>SentinelAI</h1>
            <p>AI Surveillance &amp; Anomaly Detection</p>
          </div>
        </div>

        <div className="summary-bar">
          <div className="sum-chip total">
            <span>⬡</span> {summary.total ?? total} Total
          </div>
          <div className="sum-chip intr">
            <span>⚡</span> {summary.by_type?.INTRUSION ?? intrusions} Intrusions
          </div>
          <div className="sum-chip loit">
            <span>⏱</span> {summary.by_type?.LOITERING ?? loiterings} Loitering
          </div>
          {pipelineInfo.telemetry?.fps > 0 && (
            <div className="sum-chip total" style={{ borderColor: 'var(--green-dim)', background: 'var(--green-dim)', color: 'var(--green)' }}>
              <span>⚡</span> {pipelineInfo.telemetry.fps} FPS · {pipelineInfo.telemetry.inference_ms}ms
            </div>
          )}
        </div>

        <div className="topbar-right">
          <button
            className="card-action"
            onClick={() => setSoundEnabled(!soundEnabled)}
            style={{
              borderColor: soundEnabled ? 'var(--accent)' : 'var(--border)',
              color: soundEnabled ? 'var(--accent)' : 'var(--text-muted)',
              fontWeight: 600
            }}
          >
            {soundEnabled ? '🔊 Siren ON' : '🔇 Siren Muted'}
          </button>
          <LiveClock />
          <div className={`status-pill ${wsStatus === 'live' ? 'live' : 'offline'}`}>
            <span className="pulse-dot" />
            {wsStatus === 'live' ? 'LIVE' : wsStatus === 'connecting' ? 'CONNECTING' : 'OFFLINE'}
          </div>
        </div>
      </header>

      {/* ── Main Grid ── */}
      <main className="main-grid">

        {/* ── Feed Panel ── */}
        <div className="card feed-panel">
          <div className="card-header">
            {editorMode ? (
              <>
                <span className="card-title" style={{ color: 'var(--accent)' }}>
                  📐 Zone Configuration
                </span>
                <button
                  className="card-action"
                  onClick={() => {
                    setEditorMode(false)
                    setDrawingPoints([])
                  }}
                  style={{ borderColor: 'var(--red)', color: 'var(--red)' }}
                >
                  Exit Editor
                </button>
              </>
            ) : (
              <>
                <span className="card-title">
                  📹 Live Feed
                  <span className="card-badge">demo_cam_1</span>
                </span>
                <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                  <button
                    className="card-action"
                    onClick={() => setSourceModalOpen(true)}
                    style={{ borderColor: 'var(--accent)', color: 'var(--accent)', fontWeight: 600 }}
                  >
                    📹 Video Source / Camera
                  </button>
                  <button
                    className="card-action"
                    onClick={() => setEditorMode(true)}
                  >
                    ⚙️ Configure Zones
                  </button>
                  <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>MJPEG · YOLOv8n + ByteTrack</span>
                </div>
              </>
            )}
          </div>

          {editorMode ? (
            <div className="editor-layout">
              {/* Left Column: Drawing Feed */}
              <div className="editor-feed-container">
                <div
                  className="feed-container"
                  style={{
                    position: 'relative',
                    width: '100%',
                    height: '100%',
                    maxWidth: '100%',
                    maxHeight: '100%',
                    aspectRatio: '4/3'
                  }}
                >
                  {feedAlive ? (
                    <img
                      src={FEED}
                      alt="Live feed for zone selection"
                      style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
                      onError={handleImgError}
                      onLoad={handleImgLoad}
                    />
                  ) : (
                    <div style={{ color: 'var(--text-muted)', textAlign: 'center', padding: 20 }}>
                      No active stream detected
                    </div>
                  )}

                  {/* SVG drawing canvas */}
                  <svg
                    className="drawing-overlay"
                    viewBox="0 0 640 480"
                    width="100%"
                    height="100%"
                    onClick={handleSvgClick}
                    style={{ position: 'absolute', top: 0, left: 0 }}
                  >
                    {/* Render saved zones */}
                    {zones.map(z => (
                      <g key={z.name}>
                        <polygon
                          points={z.polygon.map(pt => pt.join(',')).join(' ')}
                          fill={hoveredZone === z.name ? 'rgba(56,189,248,0.22)' : 'rgba(80,120,200,0.06)'}
                          stroke={bgrToRgb(z.color)}
                          strokeWidth={hoveredZone === z.name ? 3 : 1.5}
                        />
                        <text
                          x={z.polygon[0] ? z.polygon[0][0] : 10}
                          y={z.polygon[0] ? z.polygon[0][1] - 5 : 10}
                          fill={bgrToRgb(z.color)}
                          fontSize="13"
                          fontWeight="700"
                        >
                          {z.name}
                        </text>
                      </g>
                    ))}

                    {/* Render currently drawing zone lines */}
                    {drawingPoints.length > 0 && (
                      <g>
                        <polyline
                          points={drawingPoints.map(pt => pt.join(',')).join(' ')}
                          fill="rgba(56,189,248,0.15)"
                          stroke="var(--accent)"
                          strokeWidth="2.5"
                          strokeDasharray="4 3"
                        />
                        {drawingPoints.map((pt, i) => (
                          <circle
                            key={i}
                            cx={pt[0]}
                            cy={pt[1]}
                            r="5"
                            fill="var(--accent)"
                            stroke="#fff"
                            strokeWidth="1.5"
                          />
                        ))}
                      </g>
                    )}
                  </svg>
                </div>
              </div>

              {/* Right Column: Zone Editor Controls Sidebar */}
              <div className="editor-sidebar">
                <div className="sidebar-section">
                  <div className="sidebar-title">Configured Zones ({zones.length})</div>
                  <div className="zone-editor-list">
                    {zones.length === 0 ? (
                      <div style={{ fontSize: 11, color: 'var(--text-dim)', textAlign: 'center', padding: '10px 0' }}>
                        No zones configured
                      </div>
                    ) : (
                      zones.map(z => (
                        <div
                          key={z.name}
                          className="zone-editor-item"
                          onMouseEnter={() => setHoveredZone(z.name)}
                          onMouseLeave={() => setHoveredZone(null)}
                        >
                          <div className="zone-editor-item-info">
                            <span className="zone-editor-color" style={{ background: bgrToRgb(z.color) }} />
                            <div style={{ minWidth: 0 }}>
                              <div className="zone-editor-name">{z.name}</div>
                              <div className="zone-editor-type">
                                {z.restricted ? 'Restricted' : `Monitor (${z.loiter_threshold_s}s)`}
                              </div>
                            </div>
                          </div>
                          <button
                            className="zone-editor-delete"
                            title="Delete Zone"
                            onClick={() => handleDeleteZone(z.name)}
                          >
                            ✕
                          </button>
                        </div>
                      ))
                    )}
                  </div>
                </div>

                <div className="sidebar-section" style={{ flex: 1 }}>
                  <div className="sidebar-title">Create New Zone</div>
                  <div className="form-group">
                    <label className="form-label">Zone Name</label>
                    <input
                      type="text"
                      className="form-input"
                      placeholder="e.g. restricted_area"
                      value={newZoneName}
                      onChange={e => setNewZoneName(e.target.value.replace(/\s+/g, '_'))}
                    />
                  </div>

                  <div className="form-group">
                    <label className="form-label">Zone Type</label>
                    <select
                      className="form-select"
                      value={newZoneRestricted ? 'restricted' : 'monitor'}
                      onChange={e => setNewZoneRestricted(e.target.value === 'restricted')}
                    >
                      <option value="restricted">⚡ Restricted (Intrusion)</option>
                      <option value="monitor">⏱ Monitoring (Loitering)</option>
                    </select>
                  </div>

                  {!newZoneRestricted && (
                    <div className="form-group">
                      <label className="form-label">Loitering Threshold (seconds)</label>
                      <input
                        type="number"
                        min="1"
                        max="120"
                        className="form-input"
                        value={newZoneThreshold}
                        onChange={e => setNewZoneThreshold(e.target.value)}
                      />
                    </div>
                  )}

                  <div className="form-group" style={{ marginTop: 14 }}>
                    <button
                      className="btn-primary"
                      onClick={handleSaveZone}
                      disabled={!newZoneName.trim() || drawingPoints.length < 3}
                    >
                      💾 Save Zone
                    </button>
                    {drawingPoints.length > 0 && (
                      <button
                        className="btn-secondary"
                        onClick={() => setDrawingPoints([])}
                        style={{ marginTop: 8, width: '100%' }}
                      >
                        🔄 Reset Points
                      </button>
                    )}
                  </div>

                  <div className="instructions-card" style={{ marginTop: 14 }}>
                    <strong>How to draw:</strong> Click on the video feed to plot coordinates. Plot at least 3 points to define a region. Click "Save Zone" to complete.
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <>
              <div className="feed-body">
                {feedAlive ? (
                  <img
                    src={FEED}
                    alt="Live surveillance feed"
                    className="feed-img"
                    onError={handleImgError}
                    onLoad={handleImgLoad}
                  />
                ) : (
                  <div className="feed-offline">
                    <div className="feed-offline-icon">📷</div>
                    <div style={{ fontWeight: 600 }}>No pipeline feed detected</div>
                    <code>
                      # Start the pipeline (choose a source):{'\n'}
                      python -m pipeline.runner --source data/realistic_video.mp4{'\n'}
                      python -m pipeline.runner --source 0   # webcam{'\n'}
                      python -m pipeline.runner --source rtsp://your-camera/stream
                    </code>
                  </div>
                )}

                {/* Feed overlay tags */}
                <div className="feed-overlay">
                  <span className="feed-tag green">YOLOv8n</span>
                  <span className="feed-tag blue">ByteTrack</span>
                  {intrusions > 0 && <span className="feed-tag red">⚠ {intrusions} INTRUSION</span>}
                  {loiterings > 0 && <span className="feed-tag orange">⏱ {loiterings} LOITERING</span>}
                </div>
              </div>

              {/* Stats strip */}
              <div className="stats-strip">
                <div className="stat">
                  <div className="stat-val accent">{total}</div>
                  <div className="stat-lbl">Total Events</div>
                </div>
                <div className="stat">
                  <div className="stat-val red">{intrusions}</div>
                  <div className="stat-lbl">Intrusions</div>
                </div>
                <div className="stat">
                  <div className="stat-val orange">{loiterings}</div>
                  <div className="stat-lbl">Loitering</div>
                </div>
                <div className="stat">
                  <div className="stat-val green">{summary.today ?? '—'}</div>
                  <div className="stat-lbl">Today</div>
                </div>
              </div>

              {/* Zone pills */}
              <div className="zone-row">
                {zones.length > 0
                  ? zones.map(z => (
                      <span key={z.name} className={`zone-pill ${getZoneClass(z)}`}>
                        <span className="zone-dot" />
                        {z.name}
                        {z.loiter_threshold_s ? ` ·${z.loiter_threshold_s}s` : ''}
                      </span>
                    ))
                  : (
                      <>
                        <span className="zone-pill restricted"><span className="zone-dot" />restricted_area · 8s</span>
                        <span className="zone-pill monitor"><span className="zone-dot" />entrance · 8s</span>
                      </>
                    )
                }
              </div>
            </>
          )}
        </div>

        {/* ── Right column ── */}
        <div className="right-col">

          {/* ── Incident Feed ── */}
          <div className="card incidents-panel">
            <div className="card-header">
              <span className="card-title">
                🚨 Incident Feed
                {filtered.length > 0 && <span className="card-badge">{filtered.length}</span>}
              </span>
              {/* Filter tabs & Export */}
              <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
                <button
                  className="card-action"
                  onClick={() => window.open(`${API}/incidents/export/csv`, '_blank')}
                  style={{ borderColor: 'var(--accent)', color: 'var(--accent)', fontWeight: 600 }}
                  title="Download CSV Audit Report"
                >
                  📥 CSV
                </button>
                {['ALL', 'INTRUSION', 'LOITERING'].map(f => (
                  <button
                    key={f}
                    className="card-action"
                    onClick={() => setFilter(f)}
                    style={{
                      color: filter === f ? 'var(--accent)' : undefined,
                      borderColor: filter === f ? 'var(--accent)' : undefined,
                    }}
                  >
                    {f === 'ALL' ? 'All' : f === 'INTRUSION' ? '⚡' : '⏱'}
                  </button>
                ))}
              </div>
            </div>

            <div className="incidents-list">
              {filtered.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-icon">🔍</div>
                  <div>{filter === 'ALL' ? 'No incidents yet' : `No ${filter} events`}</div>
                  <div style={{ fontSize: 11, color: 'var(--text-dim)' }}>
                    Monitoring for anomalies…
                  </div>
                </div>
              ) : (
                filtered.map((inc, idx) => (
                  <IncidentItem
                    key={`${inc.id ?? idx}-${inc.timestamp}`}
                    incident={inc}
                    onDelete={handleDelete}
                    onClick={setSelectedIncident}
                  />
                ))
              )}
            </div>
          </div>

          {/* ── Analytics Chart ── */}
          <div className="card analytics-panel">
            <div className="card-header">
              <span className="card-title">📊 Events per Hour</span>
              <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Last 12 h</span>
            </div>
            <div className="chart-wrap">
              {chartData.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-icon" style={{ fontSize: 28 }}>📈</div>
                  <div style={{ fontSize: 12 }}>No chart data yet</div>
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} barSize={10} barCategoryGap="30%">
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(80,120,200,0.08)" vertical={false} />
                    <XAxis
                      dataKey="hour"
                      tickFormatter={fmtHour}
                      tick={{ fontSize: 10, fill: '#5e7299' }}
                      axisLine={false} tickLine={false}
                    />
                    <YAxis
                      allowDecimals={false}
                      tick={{ fontSize: 10, fill: '#5e7299' }}
                      axisLine={false} tickLine={false}
                      width={22}
                    />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(56,189,248,0.05)' }} />
                    <Bar dataKey="INTRUSION" name="Intrusion" fill="#f87171" radius={[3,3,0,0]} />
                    <Bar dataKey="LOITERING" name="Loitering"  fill="#fb923c" radius={[3,3,0,0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>

        </div>
      </main>

      {/* ── Snapshot Viewer Modal ── */}
      {selectedIncident && (
        <div className="modal-backdrop" onClick={() => setSelectedIncident(null)}>
          <div className="modal-card" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-title-group">
                <span className={`modal-title-type ${selectedIncident.event_type}`}>
                  {selectedIncident.event_type}
                </span>
                <span className="modal-title-time">
                  Track #{selectedIncident.object_id} &middot; {fmtTime(selectedIncident.timestamp)}
                </span>
              </div>
              <button className="modal-close-btn" onClick={() => setSelectedIncident(null)}>
                ✕
              </button>
            </div>

            <div className="modal-body">
              <div className="modal-img-container">
                {selectedIncident.snapshot_path ? (
                  <img
                    src={getSnapshotUrl(selectedIncident.snapshot_path)}
                    alt="Incident snapshot crop"
                    className="modal-img"
                    onError={(e) => {
                      e.target.onerror = null;
                      e.target.style.display = 'none';
                      e.target.parentNode.innerHTML = '<div class="modal-placeholder">📷 <span style="font-size: 11px; color: var(--text-dim)">Snapshot not available on disk</span></div>';
                    }}
                  />
                ) : (
                  <div className="modal-placeholder">
                    📷 <span style={{ fontSize: 11 }}>No snapshot path</span>
                  </div>
                )}
              </div>

              <div className="modal-details-grid">
                <div className="modal-detail-item">
                  <span className="modal-detail-lbl">Object ID</span>
                  <span className="modal-detail-val">#{selectedIncident.object_id}</span>
                </div>
                <div className="modal-detail-item">
                  <span className="modal-detail-lbl">Class Detected</span>
                  <span className="modal-detail-val">{selectedIncident.class_name || 'unknown'}</span>
                </div>
                <div className="modal-detail-item">
                  <span className="modal-detail-lbl">Surveillance Zone</span>
                  <span className="modal-detail-val">{selectedIncident.zone_name || '—'}</span>
                </div>
                <div className="modal-detail-item">
                  <span className="modal-detail-lbl">Timestamp</span>
                  <span className="modal-detail-val">
                    {new Date(selectedIncident.timestamp * 1000).toLocaleString()}
                  </span>
                </div>
                {selectedIncident.metadata && (
                  <>
                    {selectedIncident.metadata.dwell_s !== undefined && (
                      <div className="modal-detail-item">
                        <span className="modal-detail-lbl">Dwell Time</span>
                        <span className="modal-detail-val">{selectedIncident.metadata.dwell_s}s</span>
                      </div>
                    )}
                    {selectedIncident.metadata.avg_speed_px !== undefined && (
                      <div className="modal-detail-item">
                        <span className="modal-detail-lbl">Average Speed</span>
                        <span className="modal-detail-val">{selectedIncident.metadata.avg_speed_px} px/f</span>
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>

            <div className="modal-footer">
              <button className="btn-secondary" onClick={() => setSelectedIncident(null)}>
                Close
              </button>
              <button
                className="btn-danger"
                onClick={() => {
                  handleDelete(selectedIncident.id)
                }}
              >
                🗑️ Delete Incident
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ── Video Source / Camera Connection Modal ── */}
      {sourceModalOpen && (
        <div className="modal-backdrop" onClick={() => setSourceModalOpen(false)}>
          <div className="modal-card" onClick={e => e.stopPropagation()} style={{ maxWidth: 540 }}>
            <div className="modal-header">
              <div className="modal-title-group">
                <span style={{ fontSize: 16 }}>📹</span>
                <span className="card-title" style={{ fontSize: 14 }}>Video Source & Camera Connection</span>
              </div>
              <button className="modal-close-btn" onClick={() => setSourceModalOpen(false)}>✕</button>
            </div>

            {/* Tabs */}
            <div className="source-tabs">
              <button
                className={`source-tab-btn ${sourceTab === 'upload' ? 'active' : ''}`}
                onClick={() => setSourceTab('upload')}
              >
                📁 Upload Video File
              </button>
              <button
                className={`source-tab-btn ${sourceTab === 'camera' ? 'active' : ''}`}
                onClick={() => setSourceTab('camera')}
              >
                📹 Live Camera
              </button>
              <button
                className={`source-tab-btn ${sourceTab === 'presets' ? 'active' : ''}`}
                onClick={() => setSourceTab('presets')}
              >
                🎬 Preset Videos
              </button>
            </div>

            <div className="modal-body" style={{ padding: 20 }}>
              {sourceTab === 'upload' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                  <label className="upload-dropzone">
                    <span style={{ fontSize: 32 }}>📁</span>
                    <span style={{ fontWeight: 600, fontSize: 13 }}>Click to select a video file (.mp4, .avi, .mkv)</span>
                    <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>The video will be uploaded and analyzed by the pipeline</span>
                    <input
                      type="file"
                      accept="video/*"
                      style={{ display: 'none' }}
                      onChange={e => {
                        if (e.target.files && e.target.files[0]) {
                          handleUploadVideo(e.target.files[0])
                        }
                      }}
                    />
                  </label>
                  {uploading && (
                    <div style={{ textAlign: 'center', fontSize: 12, color: 'var(--accent)' }}>
                      ⏳ Uploading video & starting analysis pipeline...
                    </div>
                  )}
                </div>
              )}

              {sourceTab === 'camera' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                  {/* Webcam Section */}
                  <div className="form-group">
                    <label className="form-label">USB Webcam / Built-in Camera Index</label>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <select
                        className="form-select"
                        style={{ flex: 1 }}
                        value={webcamIndex}
                        onChange={e => setWebcamIndex(e.target.value)}
                      >
                        <option value="0">Camera Index 0 (Default Webcam)</option>
                        <option value="1">Camera Index 1 (External Camera)</option>
                        <option value="2">Camera Index 2</option>
                      </select>
                      <button
                        className="btn-primary"
                        style={{ width: 'auto', padding: '0 16px' }}
                        onClick={() => handleStartPipeline(webcamIndex, 'webcam')}
                      >
                        Connect Webcam
                      </button>
                    </div>
                  </div>

                  <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14 }}>
                    <div className="form-group">
                      <label className="form-label">RTSP / Network IP Camera Stream URL</label>
                      <input
                        type="text"
                        className="form-input"
                        placeholder="rtsp://admin:12345@192.168.1.100:554/stream1"
                        value={rtspUrl}
                        onChange={e => setRtspUrl(e.target.value)}
                      />
                    </div>
                    <button
                      className="btn-primary"
                      disabled={!rtspUrl.trim()}
                      onClick={() => handleStartPipeline(rtspUrl.trim(), 'rtsp')}
                      style={{ marginTop: 6 }}
                    >
                      Connect RTSP Stream
                    </button>
                  </div>
                </div>
              )}

              {sourceTab === 'presets' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <button
                    className="preset-btn"
                    onClick={() => handleStartPipeline('data/realistic_video.mp4', 'file')}
                  >
                    <span>🎬 Realistic CCTV Surveillance Video (30s)</span>
                    <span style={{ color: 'var(--accent)' }}>Select →</span>
                  </button>
                  <button
                    className="preset-btn"
                    onClick={() => handleStartPipeline('data/test_custom_video.mp4', 'file')}
                  >
                    <span>🎬 Custom Synthetic Video (20s)</span>
                    <span style={{ color: 'var(--accent)' }}>Select →</span>
                  </button>
                  <button
                    className="preset-btn"
                    onClick={() => handleStartPipeline('data/sample_video.mp4', 'file')}
                  >
                    <span>🎬 Sample Video (15s)</span>
                    <span style={{ color: 'var(--accent)' }}>Select →</span>
                  </button>
                </div>
              )}

              {/* Target Detection Classes */}
              <div style={{ marginTop: 16, borderTop: '1px solid var(--border)', paddingTop: 14 }}>
                <div className="form-label" style={{ marginBottom: 8 }}>🎯 Target Detection Classes</div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 8 }}>
                  {[
                    { label: '👤 Persons', ids: [0] },
                    { label: '🚗 Vehicles (Car/Bus/Truck)', ids: [2, 3, 5, 7] },
                    { label: '🎒 Bags & Backpacks', ids: [24, 26, 28] },
                    { label: '🚲 Bicycles & Motorbikes', ids: [1, 3] },
                  ].map(cls => (
                    <label key={cls.label} style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, cursor: 'pointer', color: 'var(--text-primary)' }}>
                      <input
                        type="checkbox"
                        checked={cls.ids.every(id => selectedClasses.includes(id))}
                        onChange={(e) => {
                          if (e.target.checked) {
                            setSelectedClasses(prev => [...new Set([...prev, ...cls.ids])])
                          } else {
                            setSelectedClasses(prev => prev.filter(id => !cls.ids.includes(id)))
                          }
                        }}
                      />
                      {cls.label}
                    </label>
                  ))}
                </div>
              </div>
            </div>

            <div className="modal-footer" style={{ justifyContent: 'space-between' }}>
              <button className="btn-danger" onClick={handleStopPipeline}>
                ⏹️ Stop Stream
              </button>
              <button className="btn-secondary" onClick={() => setSourceModalOpen(false)}>
                Close
              </button>
            </div>
          </div>
        </div>
      )}

    </div>
  )
}
