import { useCallback, useEffect, useRef, useState } from 'react'
import api from './api'
import { REFERENCE_LOCATIONS, formatCoords, getUserLocation } from './geolocation'
import RiskMap from './components/RiskMap'
import PredictionVsObservation from './components/PredictionVsObservation'

const RISK_COLORS = {
  'VERY LOW': '#22c55e',
  LOW: '#84cc16',
  MODERATE: '#eab308',
  HIGH: '#f97316',
  CRITICAL: '#ef4444',
}

const FRESHNESS_ICON = { live: '🟢', delayed: '🟡', unavailable: '🔴' }
const EMPTY_STATIONS = []

function riskColor(level) {
  return RISK_COLORS[level] || RISK_COLORS['VERY LOW']
}

function parseBase(text, fallback = 20) {
  const value = parseFloat(String(text ?? '').replace(/[°%]/g, ''))
  return Number.isFinite(value) ? value : fallback
}

function Loading({ label }) {
  return (
    <div className="loading-block">
      <span className="spinner" /> {label || 'Loading…'}
    </div>
  )
}

function Metric({ label, value, unit }) {
  const unavailable = value == null || value === 'Unavailable'
  return (
    <div className="metric">
      <div className="label">{label}</div>
      <div className={unavailable ? 'value unavailable' : 'value'}>
        {unavailable ? 'Unavailable' : value}
        {!unavailable && unit ? <span className="unit">{unit}</span> : null}
      </div>
    </div>
  )
}

export default function App() {
  const [userLocation, setUserLocation] = useState(null)
  const [locationError, setLocationError] = useState(null)
  const [locating, setLocating] = useState(false)

  const [radiusKm, setRadiusKm] = useState(100)
  const [stationLimit, setStationLimit] = useState(12)

  const [fogData, setFogData] = useState(null)
  const [fogLoading, setFogLoading] = useState(false)
  const [fogError, setFogError] = useState(null)
  const requestIdRef = useRef(0)

  const [timeline, setTimeline] = useState(null)
  const [timelineLoading, setTimelineLoading] = useState(false)

  const [selectedStationId, setSelectedStationId] = useState(null)
  const [historical, setHistorical] = useState(null)
  const [comparison, setComparison] = useState(null)
  const [histLoadedStationId, setHistLoadedStationId] = useState(null)

  const [explanation, setExplanation] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)

  const [pvo, setPvo] = useState(null)
  const [pvoLoadedStationId, setPvoLoadedStationId] = useState(null)

  const [sim, setSim] = useState(null)
  const [simLoading, setSimLoading] = useState(false)
  const [simError, setSimError] = useState(null)

  const loadAll = useCallback(async (lat, lon, radius, limit) => {
    const requestId = ++requestIdRef.current
    setFogLoading(true)
    setFogError(null)
    try {
      const data = await api.fogNearby(lat, lon, radius, limit)
      if (requestId !== requestIdRef.current) return
      setFogData(data)
      if (data.stations?.length) {
        setSelectedStationId((prev) =>
          prev && data.stations.some((s) => s.station.station_id === prev)
            ? prev
            : data.stations[0].station.station_id
        )
      }
    } catch (error) {
      if (requestId !== requestIdRef.current) return
      setFogError(error.message)
      setFogData(null)
    } finally {
      if (requestId === requestIdRef.current) setFogLoading(false)
    }

    setTimelineLoading(true)
    try {
      const nextTimeline = await api.fogTimeline(lat, lon, 6)
      if (requestId === requestIdRef.current) setTimeline(nextTimeline)
    } catch {
      if (requestId === requestIdRef.current) setTimeline(null)
    } finally {
      if (requestId === requestIdRef.current) setTimelineLoading(false)
    }

    try {
      const nextComparison = await api.historicalCompare(lat, lon)
      if (requestId === requestIdRef.current) setComparison(nextComparison)
    } catch {
      if (requestId === requestIdRef.current) setComparison(null)
    }
  }, [])

  const detectLocation = useCallback(async () => {
    setLocating(true)
    setLocationError(null)
    try {
      const location = await getUserLocation()
      setUserLocation(location)
      loadAll(location.latitude, location.longitude, radiusKm, stationLimit)
    } catch (error) {
      setLocationError(error.message)
    } finally {
      setLocating(false)
    }
  }, [loadAll, radiusKm, stationLimit])

  const applyReferenceLocation = useCallback(
    (place) => {
      setLocating(true)
      setLocationError(null)
      setUserLocation({ latitude: place.latitude, longitude: place.longitude, accuracy: null, named: place.name })
      loadAll(place.latitude, place.longitude, radiusKm, stationLimit)
      setLocating(false)
    },
    [loadAll, radiusKm, stationLimit]
  )

  // One-time static data (model explanation, model info)
  useEffect(() => {
    api.fogExplain().then(setExplanation).catch(() => setExplanation(null))
    api.fogModel().then(setModelInfo).catch(() => setModelInfo(null))
  }, [])

  // Historical analysis for the selected station
  useEffect(() => {
    if (!selectedStationId) return
    let cancelled = false
    api.historicalStation(selectedStationId)
      .then((result) => {
        if (!cancelled) setHistorical(result)
      })
      .catch(() => {
        if (!cancelled) setHistorical(null)
      })
      .finally(() => {
        if (!cancelled) setHistLoadedStationId(selectedStationId)
      })
    return () => {
      cancelled = true
    }
  }, [selectedStationId])

  // Historical prediction-vs-observation points for the selected station
  useEffect(() => {
    if (!selectedStationId) return
    let cancelled = false
    api
      .historicalPredictionVsObservation(selectedStationId, 1)
      .then((result) => {
        if (!cancelled) setPvo(result)
      })
      .catch(() => {
        if (!cancelled) setPvo(null)
      })
      .finally(() => {
        if (!cancelled) setPvoLoadedStationId(selectedStationId)
      })
    return () => {
      cancelled = true
    }
  }, [selectedStationId])

  const localized = fogData?.localized
  const stations = fogData?.stations ?? EMPTY_STATIONS
  const selectedStation = stations.find((s) => s.station.station_id === selectedStationId)
  const histLoading = Boolean(selectedStationId && histLoadedStationId !== selectedStationId)
  const pvoLoading = Boolean(selectedStationId && pvoLoadedStationId !== selectedStationId)
  const nearestStation = stations[0]
  const nearestStationInfo = fogData?.nearest_station || nearestStation?.station

  const changeRadius = (value) => {
    setRadiusKm(value)
    if (userLocation) loadAll(userLocation.latitude, userLocation.longitude, value, stationLimit)
  }

  const changeStationLimit = (value) => {
    setStationLimit(value)
    if (userLocation) loadAll(userLocation.latitude, userLocation.longitude, radiusKm, value)
  }

  const runSimulation = async (overrides) => {
    if (!userLocation) return
    setSimLoading(true)
    setSimError(null)
    try {
      const result = await api.simulate({
        latitude: userLocation.latitude,
        longitude: userLocation.longitude,
        radius_km: radiusKm,
        overrides,
      })
      setSim(result)
    } catch (error) {
      setSim(null)
      setSimError(error.message || 'Simulation failed. Please try again.')
    } finally {
      setSimLoading(false)
    }
  }

  const freshness = fogData?.stations?.[0]?.freshness
  const overallFreshness =
    fogData == null
      ? null
      : fogData.stations.some((s) => s.freshness?.status === 'unavailable')
      ? { status: 'unavailable', label: 'Unavailable' }
      : fogData.stations.some((s) => s.freshness?.status === 'delayed')
      ? { status: 'delayed', label: 'Delayed' }
      : { status: 'live', label: 'Live' }

  return (
    <div className="app-shell">
      {/* ---------------------------------------------------------- topbar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">🌫️</div>
          <div>
            <h1>FOG INTELLIGENCE</h1>
            <div className="tagline">AI-powered localized fog &amp; visibility risk analysis</div>
          </div>
        </div>
        <div className="live-pill">
          <span
            className={`live-dot ${fogLoading || locating ? 'loading' : overallFreshness?.status || 'unavailable'}`}
          />
          {fogLoading || locating
            ? 'Updating…'
            : overallFreshness
            ? `Data: ${overallFreshness.label}`
            : 'Waiting for location'}
        </div>
      </header>

      {/* ------------------------------------------------------- location */}
      <section className="card">
        <h2 className="card-title">📍 Your Location</h2>
        <div className="loc-row">
          <button className="primary" onClick={detectLocation} disabled={locating}>
            {locating ? 'Detecting…' : 'Use Live Location'}
          </button>
          <select
            onChange={(e) => {
              const place = REFERENCE_LOCATIONS.find((p) => p.name === e.target.value)
              if (place) applyReferenceLocation(place)
            }}
            defaultValue=""
          >
            <option value="" disabled>
              or choose a reference location…
            </option>
            {REFERENCE_LOCATIONS.map((p) => (
              <option key={p.name} value={p.name}>
                {p.name}
              </option>
            ))}
          </select>
          <label style={{ fontSize: 13, color: 'var(--text-dim)' }}>
            Radius
            <select
              value={radiusKm}
              onChange={(e) => changeRadius(Number(e.target.value))}
              style={{ marginLeft: 8 }}
            >
              <option value={50}>50 km</option>
              <option value={100}>100 km</option>
              <option value={150}>150 km</option>
              <option value={200}>200 km</option>
            </select>
          </label>
          <label style={{ fontSize: 13, color: 'var(--text-dim)' }}>
            Stations
            <select
              value={stationLimit}
              onChange={(e) => changeStationLimit(Number(e.target.value))}
              style={{ marginLeft: 8 }}
            >
              <option value={8}>8</option>
              <option value={12}>12</option>
              <option value={20}>20</option>
              <option value={25}>25</option>
            </select>
          </label>
        </div>
        {userLocation ? (
          <div className="loc-sub">
            <b>{formatCoords(userLocation.latitude, userLocation.longitude)}</b>
            {userLocation.named ? ` · ${userLocation.named}` : ''}
            {nearestStation ? (
              <>
                {' '}· nearest station <b>{nearestStationInfo.name}</b> (
                {nearestStationInfo.distance_km.toFixed(1)} km
                {nearestStationInfo.elevation != null
                  ? `, elevation ${Math.round(nearestStationInfo.elevation)} m`
                  : ''}
                )
              </>
            ) : null}
          </div>
        ) : (
          <div className="loc-sub">
            Your approximate coordinates are used to find nearby GHCNh weather stations and are not stored.
          </div>
        )}
        {locationError ? (
          <div className="error-box" style={{ marginTop: 12 }}>
            {locationError}
          </div>
        ) : null}
      </section>

      {fogError ? (
        <section className="card" style={{ marginTop: 18 }}>
          <div className="error-box">{fogError}</div>
        </section>
      ) : null}

      {fogData ? (
        <>
          <div className="grid-2" style={{ marginTop: 18 }}>
            {/* ------------------------------------------------- risk card */}
            <section className="card">
              <h2 className="card-title">🌫️ Local Fog Risk</h2>
              <div className="risk-hero">
                <div
                  className="risk-percent"
                  style={{ color: riskColor(localized.risk_level) }}
                >
                  {(localized.fog_probability * 100).toFixed(0)}%
                </div>
                <span
                  className="risk-band-chip"
                  style={{
                    color: riskColor(localized.risk_level),
                    background: `${riskColor(localized.risk_level)}22`,
                  }}
                >
                  {localized.risk_level}
                </span>
                <div className="risk-meta">
                  <div>
                    Predicted class: <b>{localized.predicted_class}</b>
                  </div>
                  <div>
                    Estimated visibility risk: <b>{localized.visibility_risk}</b>
                  </div>
                  <div>
                    Last updated:{' '}
                    <b>
                      {freshness ? `${FRESHNESS_ICON[freshness.status] ?? ''} ${fogData.stations[0]?.age_text}` : '—'}
                    </b>
                  </div>
                  <div>
                    Decision threshold: <b>{(localized.model_threshold * 100).toFixed(0)}%</b>
                  </div>
                </div>
              </div>
              <div className="risk-track">
                <div
                  className="risk-marker"
                  style={{ left: `${Math.min(100, localized.fog_probability * 100)}%` }}
                />
              </div>
              <div className="risk-scale">
                <span>0%</span>
                <span>50%</span>
                <span>100%</span>
              </div>
              <div className="visibility-risk">
                <b>Visibility risk: {localized.visibility_risk}</b>
                <div style={{ marginTop: 4, fontSize: 12 }}>
                  {localized.visibility_risk_note}
                </div>
              </div>
              {fogData.partial_errors?.length ? (
                <div className="warn-box" style={{ marginTop: 12 }}>
                  Some nearby stations could not be updated: {fogData.partial_errors.length} skipped.
                </div>
              ) : null}
              <div className="info-note">
                Localized risk = inverse-distance-weighted average of nearby-station fog
                probabilities. Spatial estimate, not a direct observation at your exact location.
              </div>
            </section>

            {/* ------------------------------------------------------- map */}
            <section className="card map-card">
              <h2 className="card-title">
                🗺️ Fog Risk Map
                <span className="spacer" />
                <span className="card-note">Estimated Fog Risk surface from station predictions</span>
              </h2>
              <RiskMap
                userLocation={userLocation}
                stations={stations}
                selectedId={selectedStationId}
                onSelect={(s) => setSelectedStationId(s.station.station_id)}
              />
              <div className="map-legend">
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: RISK_COLORS['VERY LOW'] }} />
                  Very Low
                </span>
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: RISK_COLORS['LOW'] }} />
                  Low
                </span>
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: RISK_COLORS['MODERATE'] }} />
                  Moderate
                </span>
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: RISK_COLORS['HIGH'] }} />
                  High
                </span>
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: RISK_COLORS['CRITICAL'] }} />
                  Critical
                </span>
                <span style={{ flex: 1 }} />
                <span style={{ fontSize: 11.5 }}>📍 your location · ● GHCNh stations</span>
              </div>
            </section>
          </div>

          {/* -------------------------------------------- nearby stations */}
          <section className="grid-thirds">
            <div className="card">
              <h2 className="card-title">📡 Nearby Weather Stations</h2>
              {fogLoading ? (
                <Loading label="Predicting per-station risk…" />
              ) : (
                <div className="station-list">
                  {stations.map((s) => (
                    <button
                      key={s.station.station_id}
                      className={`station-item ${s.station.station_id === selectedStationId ? 'selected' : ''}`}
                      onClick={() => setSelectedStationId(s.station.station_id)}
                    >
                      <span className="risk-dot" style={{ background: riskColor(s.risk_level) }} />
                      <span>
                        <div className="s-name">{s.station.name}</div>
                        <div className="s-sub">
                          {s.station.distance_km.toFixed(1)} km
                          {s.has_history ? ' · GHCNh history' : ''}
                          {s.weather_note ? ' · ⚠️ stale' : ''}
                        </div>
                      </span>
                      <span className="spacer" />
                      <span>
                        <div className="s-prob" style={{ color: riskColor(s.risk_level) }}>
                          {(s.fog_probability * 100).toFixed(0)}%
                        </div>
                        <div className="s-risk" style={{ color: riskColor(s.risk_level) }}>
                          {s.risk_level}
                        </div>
                      </span>
                    </button>
                  ))}
                </div>
              )}
              {selectedStation ? (
                <div className="station-detail">
                  <h4>{selectedStation.station.name} — live conditions</h4>
                  <div className="metric-grid">
                    <Metric label="Temperature" value={selectedStation.conditions?.temperature} />
                    <Metric label="Humidity" value={selectedStation.conditions?.relative_humidity} />
                    <Metric label="Dew point" value={selectedStation.conditions?.dew_point} />
                    <Metric label="Dew depression" value={selectedStation.conditions?.dew_point_depression} />
                    <Metric label="Wind" value={selectedStation.conditions?.wind_speed} />
                    <Metric label="Pressure" value={selectedStation.conditions?.pressure} />
                  </div>
                  <div className="info-note" style={{ marginTop: 8 }}>
                    Updated {selectedStation.age_text} · provider {selectedStation.conditions?.provider} ·
                    threshold {(selectedStation.model_threshold * 100).toFixed(0)}%
                  </div>
                </div>
              ) : null}
            </div>

            {/* --------------------------------------------- live conditions */}
            <div className="card">
              <h2 className="card-title">🌡️ Live Conditions</h2>
              <Metric label="Station" value={<span style={{ fontSize: 15 }}>{nearestStation?.station.name}</span>} />
              <div style={{ height: 10 }} />
              <div className="metric-grid">
                <Metric label="Temperature" value={nearestStation?.conditions?.temperature} />
                <Metric label="Humidity" value={nearestStation?.conditions?.relative_humidity} />
                <Metric label="Dew Point" value={nearestStation?.conditions?.dew_point} />
                <Metric label="Dew Point Depression" value={nearestStation?.conditions?.dew_point_depression} />
                <Metric label="Wind Speed" value={nearestStation?.conditions?.wind_speed} />
                <Metric label="Wind Direction" value={nearestStation?.conditions?.wind_direction} />
                <Metric label="Pressure" value={nearestStation?.conditions?.pressure} />
                <Metric label="Elevation" value={nearestStation?.station.elevation != null ? `${Math.round(nearestStation.station.elevation)} m` : null} />
              </div>
              {nearestStation?.conditions?.visibility ? (
                <>
                  <div style={{ height: 10 }} />
                  <Metric label="Observed visibility (live provider)" value={nearestStation.conditions.visibility} />
                </>
              ) : null}
              <div className="info-note">
                Values marked “Unavailable” are missing from the live feed and are never fabricated.
                {nearestStation?.weather_note ? ` ${nearestStation.weather_note}` : ''}
              </div>
            </div>

            {/* ------------------------------------------------- timeline */}
            <div className="card">
              <h2 className="card-title">📈 Fog Risk Projection</h2>
              {timelineLoading ? (
                <Loading label="Building timeline…" />
              ) : timeline ? (
                <>
                  <div className="timeline">
                    {timeline.steps.map((step) => (
                      <div className="tl-step" key={step.time}>
                        <div className="tl-time">
                          {new Date(step.time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                        </div>
                        <div className="tl-prob" style={{ color: riskColor(step.risk_level) }}>
                          {(step.fog_probability * 100).toFixed(0)}%
                        </div>
                        <div className="tl-risk" style={{ color: riskColor(step.risk_level) }}>
                          {step.risk_level}
                        </div>
                      </div>
                    ))}
                  </div>
                  <div className="info-note">
                    {timeline.mode_label} Model horizons use subsequent observations, not elapsed wall-clock hours.
                    {timeline.steps.some((s) => s.data_mode === 'forecast')
                      ? ' · provider: wttr.in hourly forecast'
                      : ''}
                  </div>
                </>
              ) : (
                <div className="warn-box">Timeline unavailable: live weather could not be fetched.</div>
              )}
            </div>
          </section>

          {/* ------------------------------------------------ explainability */}
          <section className="grid-2">
            <div className="card">
              <h2 className="card-title">🧠 Why This Prediction?</h2>
              {explanation ? (
                <>
                  <div className="bar-list">
                    {Object.entries(explanation.groups)
                      .slice(0, 8)
                      .map(([label, value]) => (
                        <div className="bar-row" key={label}>
                          <span className="bar-label">{label}</span>
                          <span className="bar-track">
                            <span
                              className="bar-fill"
                              style={{
                                width: `${(value * 100).toFixed(1)}%`,
                                background: explanation.kind.includes('importance')
                                  ? undefined
                                  : riskColor('MODERATE'),
                              }}
                            />
                          </span>
                          <span className="bar-value">{(value * 100).toFixed(0)}%</span>
                        </div>
                      ))}
                  </div>
                  <div className="info-note">
                    <b>{explanation.kind}</b> — {explanation.explanation}
                  </div>
                </>
              ) : (
                <Loading label="Loading model explanation…" />
              )}
            </div>

            {/* -------------------------------------------------- historical */}
            <div className="card">
              <h2 className="card-title">
                📊 Historical Analysis
                <span className="spacer" />
                <span className="card-note">
                  {historical?.data_kind ? `GHCNh · through ${historical.record_end?.slice(0, 10)}` : ''}
                </span>
              </h2>
              {histLoading ? (
                <Loading label="Loading station history…" />
              ) : historical?.available ? (
                <>
                  <div className="hist-grid">
                    <Metric
                      label="Fog frequency"
                      value={`${historical.fog_frequency_percent.toFixed(1)}%`}
                    />
                    <Metric label="Fog events" value={historical.fog_events.toLocaleString()} />
                    <Metric label="Observations" value={historical.observations.toLocaleString()} />
                  </div>
                  <table className="comparison-table">
                    <thead>
                      <tr>
                        <th>During historical fog</th>
                        <th>Current (live)</th>
                        <th>Fog climatology</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Avg temperature</td>
                        <td>{comparison?.current_conditions?.temperature ?? '—'}</td>
                        <td>
                          {historical.avg_temperature_during_fog != null
                            ? `${historical.avg_temperature_during_fog} °C`
                            : '—'}
                        </td>
                      </tr>
                      <tr>
                        <td>Avg humidity</td>
                        <td>{comparison?.current_conditions?.relative_humidity ?? '—'}</td>
                        <td>
                          {historical.avg_humidity_during_fog != null
                            ? `${historical.avg_humidity_during_fog} %`
                            : '—'}
                        </td>
                      </tr>
                      <tr>
                        <td>Avg wind speed</td>
                        <td>{comparison?.current_conditions?.wind_speed ?? '—'}</td>
                        <td>
                          {historical.avg_wind_speed_during_fog != null
                            ? `${historical.avg_wind_speed_during_fog} m/s`
                            : '—'}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                  <div className="info-note">
                    Historical statistics come from GHCNh observations (1944–2026), clearly separated
                    from live conditions above.
                  </div>
                </>
              ) : (
                <div className="warn-box">
                  {historical?.message ||
                    'No GHCNh training history for this station; historical analysis is unavailable.'}
                </div>
              )}
            </div>
          </section>

          {/* ---------------------------------------------- prediction vs observation */}
          <section className="card" style={{ marginTop: 18 }}>
            <h2 className="card-title">
              📈 Prediction vs Observation
              <span className="spacer" />
              <span className="card-note">model probability against observed fog labels</span>
            </h2>
            {pvoLoading ? (
              <Loading label="Loading historical predictions…" />
            ) : pvo?.available ? (
              <PredictionVsObservation data={pvo} horizon={1} />
            ) : (
              <div className="warn-box">
                Prediction-vs-observation history is unavailable for this station.
              </div>
            )}
          </section>

          {/* -------------------------------------------------- simulator */}
          <section className="card">
            <h2 className="card-title">
              🔬 What-If Simulator <span className="card-note">· Simulation (production model untouched)</span>
            </h2>
            <Simulator
              key={selectedStationId}
              base={nearestStation}
              onRun={runSimulation}
              loading={simLoading}
              result={sim}
              error={simError}
            />
          </section>

          {/* -------------------------------------------------- advisory */}
          <section className="card">
            <h2 className="card-title">⚠️ Travel Advisory</h2>
            <div className="advisory-text">
              <span
                className="risk-band-chip"
                style={{
                  color: riskColor(localized.risk_level),
                  background: `${riskColor(localized.risk_level)}22`,
                  marginRight: 10,
                }}
              >
                {localized.risk_level}
              </span>
              {localized.advisory}
            </div>
            <div className="disclaimer">
              This is an AI-based risk estimate and should not replace official weather or
              road-safety warnings.
            </div>
          </section>

          {/* ---------------------------------------------------- sources */}
          <section className="card">
            <h2 className="card-title">ℹ️ Data Sources</h2>
            <div className="sources-grid">
              <div className="source-item">
                <div className="s-kind">Historical</div>
                <div className="s-name">NOAA GHCNh</div>
                <div className="s-desc">
                  Training dataset · 4 stations · 1944–2026 · {modelInfo && modelInfo.split?.train ? `${modelInfo.split.train.toLocaleString()}+ observations` : ''}
                </div>
              </div>
              <div className="source-item">
                <div className="s-kind">Live</div>
                <div className="s-name">{nearestStation?.conditions?.provider || 'wttr.in'}</div>
                <div className="s-desc">
                  Live observations · updated {nearestStation?.age_text || '—'} · cached 10 min
                </div>
              </div>
              <div className="source-item">
                <div className="s-kind">Model</div>
                <div className="s-name">{modelInfo?.model_version || 'fog_forecast.joblib'}</div>
                <div className="s-desc">
                  {modelInfo
                    ? `RandomForest · test ROC-AUC ${modelInfo.metrics?.['1']?.test?.roc_auc?.toFixed(2) ?? 'n/a'} · PR-AUC ${modelInfo.metrics?.['1']?.test?.pr_auc?.toFixed(2) ?? 'n/a'} · visibility excluded from features`
                    : 'saved model bundle'}
                </div>
              </div>
              <div className="source-item">
                <div className="s-kind">Stations</div>
                <div className="s-name">GHCNh station catalogue</div>
                <div className="s-desc">38,868 stations · Haversine nearest lookup</div>
              </div>
            </div>
            <div className="info-note">
              Fog probabilities are model estimates, not guaranteed probabilities. Spatial risk is
              interpolated between stations; not every map point has a weather sensor.
            </div>
          </section>
        </>
      ) : fogLoading ? (
        <section className="card" style={{ marginTop: 18 }}>
          <Loading label="Acquiring live weather and predicting fog risk…" />
        </section>
      ) : !fogError ? (
        <section className="card empty-state" style={{ marginTop: 18 }}>
          <div className="icon">🌫️</div>
          <div>Detect your location to see localized fog risk, nearby stations, and live conditions.</div>
        </section>
      ) : null}
    </div>
  )
}

/* ------------------------------------------------------------ simulator */

function Simulator({ base, onRun, loading, result, error }) {
  const [temperature, setTemperature] = useState(() => parseBase(base?.conditions?.temperature))
  const [humidity, setHumidity] = useState(() => parseBase(base?.conditions?.relative_humidity, 60))
  const [wind, setWind] = useState(() => parseBase(base?.conditions?.wind_speed, 3))
  const [pressure, setPressure] = useState(() => parseBase(base?.conditions?.pressure, 1013))

  const buildOverrides = () => {
    const overrides = {}
    if (temperature != null) overrides.temperature = temperature
    if (humidity != null) overrides.relative_humidity = humidity
    if (wind != null) overrides.wind_speed = wind
    if (pressure != null) overrides.pressure = pressure
    return overrides
  }
  const originalProbability = result?.original?.fog_probability
  const simulatedProbability = result?.simulated?.fog_probability
  const probabilityChange =
    Number.isFinite(originalProbability) && Number.isFinite(simulatedProbability)
      ? (simulatedProbability - originalProbability) * 100
      : null

  return (
    <div>
      <div className="sim-grid">
        <div className="sim-field">
          <label>
            Temperature <b>{temperature} °C</b>
          </label>
          <input
            type="range"
            min={-10}
            max={45}
            step={0.5}
            value={temperature ?? 20}
            onChange={(e) => {
              setTemperature(Number(e.target.value))
            }}
          />
        </div>
        <div className="sim-field">
          <label>
            Humidity <b>{humidity} %</b>
          </label>
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={humidity ?? 60}
            onChange={(e) => {
              setHumidity(Number(e.target.value))
            }}
          />
        </div>
        <div className="sim-field">
          <label>
            Wind speed <b>{wind} m/s</b>
          </label>
          <input
            type="range"
            min={0}
            max={25}
            step={0.1}
            value={wind ?? 3}
            onChange={(e) => {
              setWind(Number(e.target.value))
            }}
          />
        </div>
        <div className="sim-field">
          <label>
            Pressure <b>{pressure} hPa</b>
          </label>
          <input
            type="range"
            min={950}
            max={1050}
            step={1}
            value={pressure ?? 1013}
            onChange={(e) => {
              setPressure(Number(e.target.value))
            }}
          />
        </div>
      </div>
      <div style={{ marginTop: 14, display: 'flex', gap: 10, alignItems: 'center' }}>
        <button className="primary" onClick={() => onRun(buildOverrides())} disabled={loading}>
          {loading ? 'Simulating…' : 'Run Simulation'}
        </button>
        <span className="info-note" style={{ marginTop: 0 }}>
          Simulated risk re-runs the saved model on adjusted values.
        </span>
      </div>
      {error ? <div className="warn-box" role="alert" style={{ marginTop: 12 }}>{error}</div> : null}
      {result ? (
        result.status === 'ok' ? <div className="sim-result">
          <div>
            <div className="sim-label">Original risk</div>
            <div className="sim-val" style={{ color: riskColor(result.original.risk_level) }}>
              {(result.original.fog_probability * 100).toFixed(2)}%
            </div>
            <div className="s-risk" style={{ color: riskColor(result.original.risk_level) }}>
              {result.original.risk_level}
            </div>
          </div>
          <div className="sim-arrow">→</div>
          <div>
            <div className="sim-label">Simulated risk</div>
            <div className="sim-val" style={{ color: riskColor(result.simulated.risk_level) }}>
              {(result.simulated.fog_probability * 100).toFixed(2)}%
            </div>
            <div className="s-risk" style={{ color: riskColor(result.simulated.risk_level) }}>
              {result.simulated.risk_level}
            </div>
          </div>
          {probabilityChange != null ? (
            <div className="sim-change" role="status">
              Change: {probabilityChange >= 0 ? '+' : ''}{probabilityChange.toFixed(4)} percentage points.
              Risk band can remain the same when the change does not cross a band threshold.
            </div>
          ) : null}
        </div> : <div className="info-note" role="status" style={{ marginTop: 12 }}>
          {result.note || 'A simulation result is unavailable for this station.'}
        </div>
      ) : null}
    </div>
  )
}
