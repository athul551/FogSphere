// Centralized API client. All business logic lives in the backend; the
// frontend only fetches and renders. No API keys are ever used here.

const BASE = '/api'

async function request(path, options = {}) {
  const response = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  let payload = null
  try {
    payload = await response.json()
  } catch {
    payload = null
  }
  if (!response.ok) {
    const detail = payload?.detail || payload?.message || `HTTP ${response.status}`
    const error = new Error(detail)
    error.status = response.status
    throw error
  }
  return payload
}

export const api = {
  health: () => request('/health'),
  riskBands: () => request('/risk-bands'),

  nearbyStations: (lat, lon, radiusKm) =>
    request(`/stations/nearby?lat=${lat}&lon=${lon}${radiusKm ? `&radius_km=${radiusKm}` : ''}`),

  currentWeather: (lat, lon) => request(`/weather/current?lat=${lat}&lon=${lon}`),

  fogPredict: (lat, lon, horizon = 1) =>
    request(`/fog/predict?lat=${lat}&lon=${lon}&horizon=${horizon}`),

  fogNearby: (lat, lon, radiusKm, limit) => {
    const params = new URLSearchParams({ lat, lon })
    if (radiusKm) params.set('radius_km', radiusKm)
    if (limit) params.set('limit', limit)
    return request(`/fog/nearby-stations?${params}`)
  },

  fogTimeline: (lat, lon, hours = 6) =>
    request(`/fog/timeline?lat=${lat}&lon=${lon}&hours=${hours}`),

  fogExplain: () => request('/fog/explain'),
  fogModel: () => request('/fog/model'),

  simulate: (body) =>
    request('/fog/simulate', { method: 'POST', body: JSON.stringify(body) }),

  historicalStation: (stationId) => request(`/historical/station/${stationId}`),
  historicalCompare: (lat, lon) => request(`/historical/compare?lat=${lat}&lon=${lon}`),
  historicalStations: () => request('/historical/stations'),
  historicalPredictionVsObservation: (stationId, horizon = 1) =>
    request(`/historical/prediction-vs-observation?station_id=${stationId}&horizon=${horizon}`),
}

export default api
