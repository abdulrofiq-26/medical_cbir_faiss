const API_BASE = import.meta.env.VITE_API_BASE || '';

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...options.headers },
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || `Request failed (${response.status})`);
  }
  return response.json();
}

export const imageUrl = (path) => path?.startsWith('http') || path?.startsWith('data:') ? path : `${API_BASE}${path || ''}`;
export const searchUploadedImage = (file, model, topK) => {
  const body = new FormData();
  body.append('file', file);
  body.append('model', model);
  body.append('top_k', String(topK));
  return fetch(`${API_BASE}/api/search-upload`, { method: 'POST', body }).then(async (response) => {
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || `Request failed (${response.status})`);
    }
    return response.json();
  });
};
export const getDatasetSummary = () => request('/api/dataset-summary');
export const getDashboardStats = () => request('/api/dashboard-stats');
export const searchSimilar = (payload) => request('/api/search', { method: 'POST', body: JSON.stringify(payload) });
export const evaluateDataset = (payload) => request('/api/evaluate', { method: 'POST', body: JSON.stringify(payload) });
