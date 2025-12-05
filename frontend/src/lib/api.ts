// API Configuration
// Uses environment variable in production, falls back to localhost for development

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

// API Endpoints
export const API_ENDPOINTS = {
  predict: `${API_BASE_URL}/predict`,
  health: `${API_BASE_URL}/health`,
  batch: `${API_BASE_URL}/batch-predict`,
} as const;

// Typed fetch wrapper with error handling
export async function apiRequest<T>(
  endpoint: string,
  options?: RequestInit
): Promise<T> {
  const response = await fetch(endpoint, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Request failed' }));
    throw new Error(error.detail || `HTTP ${response.status}`);
  }

  return response.json();
}

// Predict API call
export async function predictChurn(data: Record<string, unknown>) {
  return apiRequest<{
    prediction: number;
    probability: number;
    risk_level: string;
    customer_id: string;
  }>(API_ENDPOINTS.predict, {
    method: 'POST',
    body: JSON.stringify(data),
  });
}

// Health check
export async function checkHealth() {
  return apiRequest<{
    status: string;
    model_loaded: boolean;
    model_type: string | null;
  }>(API_ENDPOINTS.health);
}
