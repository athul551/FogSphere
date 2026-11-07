// Historical prediction-vs-observation chart: model fog probability per
// horizon plotted against observed fog labels from the GHCNh record.

import { useMemo } from 'react'

function PredictionVsObservation({ data, horizon }) {
  const points = useMemo(() => {
    if (!data?.available || !Array.isArray(data?.points)) return []
    return [...data.points]
      .sort((a, b) => new Date(a.date).getTime() - new Date(b.date).getTime())
      .map((p) => ({
        date: p.date,
        probability: p.fog_probability ?? 0,
        observed: p.fog_observed === 1 || p.fog_observed === true,
        predicted: p.predicted_fog === true || p.predicted_fog,
        threshold: p.threshold ?? 0,
      }))
  }, [data])

  const W = 640
  const H = 220
  const PAD = { top: 16, right: 16, bottom: 28, left: 44 }

  if (points.length < 2) {
    return <div className="info-note">Not enough historical prediction points to chart yet.</div>
  }

  const probabilities = points.map((p) => p.probability)
  const observedCount = points.filter((p) => p.observed).length
  const maxProb = Math.max(...probabilities, 0.01)
  const minProb = Math.min(...probabilities, 0)
  const threshold = points[0]?.threshold ?? 0
  const top = Math.max(maxProb * 1.15, threshold * 1.15, 0.05)
  const bottom = Math.min(minProb * 0.85, threshold * 0.85, 0)

  const x = (index) => PAD.left + (index / (points.length - 1)) * (W - PAD.left - PAD.right)
  const y = (value) => PAD.top + (1 - (value - bottom) / (top - bottom || 1)) * (H - PAD.top - PAD.bottom)

  const path = points
    .map((p, index) => `${index === 0 ? 'M' : 'L'}${x(index).toFixed(1)},${y(p.probability).toFixed(1)}`)
    .join(' ')

  const observedIndexes = points.map((p, i) => (p.observed ? i : -1)).filter((i) => i >= 0)

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="pvo-chart" role="img" aria-label="Prediction versus observation chart">
      <line
        x1={PAD.left}
        x2={W - PAD.right}
        y1={y(threshold)}
        y2={y(threshold)}
        stroke="#6b7280"
        strokeDasharray="4 4"
      />
      <path d={path} fill="none" stroke="#38bdf8" strokeWidth="2" />
      {observedIndexes.map((i) => (
        <circle
          key={i}
          cx={x(i)}
          cy={y(points[i].probability)}
          r="3.5"
          fill={points[i].predicted ? '#f97316' : '#22c55e'}
          stroke="#0b0f14"
          strokeWidth="1"
        />
      ))}
      <text x={PAD.left - 6} y={y(maxProb) + 4} textAnchor="end" fontSize="10" fill="#9aa7b4">
        {(maxProb * 100).toFixed(0)}%
      </text>
      <text x={PAD.left - 6} y={y(bottom) + 4} textAnchor="end" fontSize="10" fill="#9aa7b4">
        {(bottom * 100).toFixed(0)}%
      </text>
      <text x={x(points.length - 1)} y={H - 8} textAnchor="end" fontSize="10" fill="#9aa7b4">
        oldest → newest
      </text>
      <text x={PAD.left} y={H - 8} textAnchor="start" fontSize="10" fill="#9aa7b4">
        observed fog events marked by dot color (predicted vs actual)
      </text>
      <text x={PAD.left} y={PAD.top - 6} fontSize="10" fill="#9aa7b4">
        {`horizon ${horizon}h · probability band · threshold ${Math.round(threshold * 100)}%`}
      </text>
      <text x={W - PAD.right} y={H - 8} textAnchor="end" fontSize="10" fill="#6b7280">
        {observedCount} observed fog points
      </text>
    </svg>
  )
}

export default PredictionVsObservation
