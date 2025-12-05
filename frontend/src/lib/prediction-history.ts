export interface PredictionHistory {
  id: string
  customer_id: string
  churn_probability: number
  churn_prediction: string
  risk_level: string
  confidence: string
  contract: string
  timestamp: number
}

const STORAGE_KEY = "churn_prediction_history"
const MAX_HISTORY = 20

export function savePrediction(
  prediction: {
    customer_id: string
    churn_probability: number
    churn_prediction: string
    risk_level: string
    confidence: string
  },
  contract: string
): void {
  if (typeof window === "undefined") return

  const history = getPredictionHistory()
  
  const newEntry: PredictionHistory = {
    id: `pred-${Date.now()}`,
    ...prediction,
    contract,
    timestamp: Date.now(),
  }

  // Add new prediction at the beginning
  history.unshift(newEntry)

  // Keep only the last MAX_HISTORY predictions
  const trimmedHistory = history.slice(0, MAX_HISTORY)

  localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmedHistory))
  
  // Dispatch custom event to notify other components
  window.dispatchEvent(new CustomEvent("prediction-updated"))
}

export function getPredictionHistory(): PredictionHistory[] {
  if (typeof window === "undefined") return []

  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    return stored ? JSON.parse(stored) : []
  } catch {
    return []
  }
}

export function clearPredictionHistory(): void {
  if (typeof window === "undefined") return
  localStorage.removeItem(STORAGE_KEY)
  window.dispatchEvent(new CustomEvent("prediction-updated"))
}
