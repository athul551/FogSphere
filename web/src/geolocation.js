// Geolocation helpers with graceful error mapping.

export function getUserLocation() {
  return new Promise((resolve, reject) => {
    if (!('geolocation' in navigator)) {
      reject(new Error('Geolocation is not supported by this browser.'))
      return
    }
    let bestPosition = null
    let settled = false
    let watchId
    const finish = (position, error) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      if (watchId != null) navigator.geolocation.clearWatch(watchId)
      if (position) {
        resolve({
          latitude: position.coords.latitude,
          longitude: position.coords.longitude,
          accuracy: position.coords.accuracy,
        })
        return
      }
      if (error?.code === error.PERMISSION_DENIED) {
        reject(new Error('Location permission denied. Please allow location access or search a station manually.'))
      } else if (error?.code === error.POSITION_UNAVAILABLE) {
        reject(new Error('Location unavailable. Your device could not determine its position.'))
      } else {
        reject(new Error('Location request timed out. Please try again.'))
      }
    }
    const timer = setTimeout(() => finish(bestPosition), 25000)
    watchId = navigator.geolocation.watchPosition(
      (position) => {
        if (!bestPosition || position.coords.accuracy < bestPosition.coords.accuracy) {
          bestPosition = position
        }
        if (position.coords.accuracy <= 100) finish(position)
      },
      (error) => {
        if (error.code === error.PERMISSION_DENIED) finish(null, error)
      },
      { enableHighAccuracy: true, timeout: 25000, maximumAge: 0 }
    )
  })
}

// Fallback manual search — a small set of known locations so the app remains
// usable without GPS. Coordinates are public reference points, not user data.
export const REFERENCE_LOCATIONS = [
  { name: 'Kodaikanal', latitude: 10.2333, longitude: 77.4667 },
  { name: 'Kochi', latitude: 9.9312, longitude: 76.2673 },
  { name: 'Palakkad', latitude: 10.7667, longitude: 76.65 },
  { name: 'Alappuzha', latitude: 9.4984, longitude: 76.3388 },
  { name: 'Valparai', latitude: 10.327, longitude: 76.9564 },
  { name: 'Madurai', latitude: 9.9252, longitude: 78.1198 },
]

export function formatCoords(latitude, longitude) {
  if (latitude == null || longitude == null) return '—'
  return `${latitude.toFixed(4)}, ${longitude.toFixed(4)}`
}
