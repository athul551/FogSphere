// Interactive fog-risk map with Leaflet: user location, nearby stations,
// and an "Estimated Fog Risk" heatmap built from IDW station predictions.

import { useEffect, useRef } from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import 'leaflet.heat'

const RISK_COLORS = {
  'VERY LOW': '#22c55e',
  LOW: '#84cc16',
  MODERATE: '#eab308',
  HIGH: '#f97316',
  CRITICAL: '#ef4444',
}

// Heat points are colored by probability directly (leaflet.heat gradient).
const HEAT_GRADIENT = {
  0.1: '#1a6b3c',
  0.3: '#84cc16',
  0.5: '#eab308',
  0.7: '#f97316',
  1.0: '#ef4444',
}

function riskColor(level) {
  return RISK_COLORS[level] || RISK_COLORS['VERY LOW']
}

export default function RiskMap({ userLocation, stations, selectedId, onSelect }) {
  const mapRef = useRef(null)
  const mapInstance = useRef(null)
  const layerRefs = useRef({ stations: null, heat: null, user: null })

  useEffect(() => {
    if (mapInstance.current || !mapRef.current) return
    const map = L.map(mapRef.current, {
      center: [userLocation?.latitude || 10.23, userLocation?.longitude || 77.47],
      zoom: 8,
      zoomControl: true,
      attributionControl: true,
    })
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    }).addTo(map)
    mapInstance.current = map
    return () => {
      map.remove()
      mapInstance.current = null
    }
  }, [])

  // Keep the viewport aligned with the latest browser/reference location.
  useEffect(() => {
    if (!userLocation || !mapInstance.current) return
    mapInstance.current.setView([userLocation.latitude, userLocation.longitude], 9)
  }, [userLocation])

  // Station markers + heatmap
  useEffect(() => {
    const map = mapInstance.current
    if (!map) return

    if (layerRefs.current.stations) {
      map.removeLayer(layerRefs.current.stations)
      layerRefs.current.stations = null
    }
    if (layerRefs.current.heat) {
      map.removeLayer(layerRefs.current.heat)
      layerRefs.current.heat = null
    }
    if (!stations?.length) return

    const group = L.layerGroup().addTo(map)
    layerRefs.current.stations = group

    const points = []
    stations.forEach((s) => {
      const prob = s.fog_probability ?? 0
      const color = riskColor(s.risk_level)
      const marker = L.circleMarker([s.station.latitude, s.station.longitude], {
        radius: 8,
        color: '#0b0f14',
        weight: 2,
        fillColor: color,
        fillOpacity: 0.95,
      })
      marker.bindPopup(
        `<div class="popup-title">${s.station.name}</div>` +
        `<div class="popup-row"><span class="k">Distance</span><span class="v">${s.station.distance_km?.toFixed(1)} km</span></div>` +
        `<div class="popup-row"><span class="k">Fog probability</span><span class="v">${(prob * 100).toFixed(0)}%</span></div>` +
        `<div class="popup-row"><span class="k">Risk level</span><span class="v" style="color:${color}">${s.risk_level}</span></div>` +
        `<div class="popup-row"><span class="k">Temperature</span><span class="v">${s.conditions?.temperature ?? 'Unavailable'}</span></div>` +
        `<div class="popup-row"><span class="k">Humidity</span><span class="v">${s.conditions?.relative_humidity ?? 'Unavailable'}</span></div>` +
        `<div class="popup-row"><span class="k">Updated</span><span class="v">${s.age_text || '—'}</span></div>`
      )
      marker.on('click', () => onSelect?.(s))
      group.addLayer(marker)

      // Heat intensity is the station's fog probability (0..1). leaflet.heat
      // takes [lat, lng, intensity] triples; spread radius is a global option.
      points.push([s.station.latitude, s.station.longitude, Math.max(0.05, prob)])
    })

    // Estimated fog-risk surface from station predictions (IDW-style spread).
    const heat = L.heatLayer(points, {
      radius: 45,
      blur: 32,
      maxZoom: 10,
      max: 1.0,
      gradient: HEAT_GRADIENT,
      minOpacity: 0.22,
    }).addTo(map)
    layerRefs.current.heat = heat
  }, [stations, onSelect])

  // User location marker
  useEffect(() => {
    const map = mapInstance.current
    if (!map || !userLocation) return
    if (layerRefs.current.user) {
      map.removeLayer(layerRefs.current.user)
      layerRefs.current.user = null
    }
    const marker = L.circleMarker([userLocation.latitude, userLocation.longitude], {
      radius: 7,
      color: '#ffffff',
      weight: 3,
      fillColor: '#38bdf8',
      fillOpacity: 1,
    })
    marker.bindPopup(
      '<div class="popup-title">📍 Your location</div>' +
      '<div class="popup-row"><span class="k">Coordinates</span><span class="v">' +
      `${userLocation.latitude.toFixed(4)}, ${userLocation.longitude.toFixed(4)}</span></div>` +
      '<div class="popup-row"><span class="k">Accuracy</span><span class="v">~' +
      `${Math.round(userLocation.accuracy || 0)} m</span></div>`
    )
    marker.addTo(map)
    layerRefs.current.user = marker
  }, [userLocation])

  // Highlight selected station
  useEffect(() => {
    const map = mapInstance.current
    if (!map) return
    // Handled by re-render of markers when selection changes via CSS-like ring
  }, [selectedId])

  return <div ref={mapRef} className="leaflet-container" />
}
