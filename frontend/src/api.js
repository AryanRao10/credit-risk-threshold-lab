const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

async function requestJson(path) {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`API error (${response.status}): ${detail}`);
  }
  return response.json();
}

export function fetchModelSummary() {
  return requestJson("/api/model-summary");
}

export function fetchEvaluation(threshold, capacityK) {
  return requestJson(`/api/evaluate?threshold=${threshold}&capacity_k=${capacityK}`);
}

export function fetchOptimalThreshold(capacityK) {
  return requestJson(`/api/optimal-threshold?capacity_k=${capacityK}`);
}

export function fetchComparison(thresholdA, thresholdB, capacityK) {
  return requestJson(
    `/api/compare?threshold_a=${thresholdA}&threshold_b=${thresholdB}&capacity_k=${capacityK}`
  );
}

export function fetchCurve(capacityK) {
  return requestJson(`/api/curve?capacity_k=${capacityK}`);
}

export function fetchAccounts(threshold, limit = 10) {
  return requestJson(`/api/accounts?threshold=${threshold}&limit=${limit}`);
}
