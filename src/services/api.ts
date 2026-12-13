import axios from 'axios';

const ENV_API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');
const STORAGE_KEY_URL = 'afi_backend_url';
const STORAGE_KEY_ROLE = 'afi_actor_role';

let inMemoryApiKey = '';

export interface HealthCheckResponse {
  status: 'healthy' | 'degraded';
  service: string;
  version: string;
  environment: string;
  database_status: 'connected' | 'error';
  database_dialect: string;
  database_error?: string | null;
  timestamp: string;
}

export class BackendNotConfiguredError extends Error {
  constructor() {
    super(
      'Backend API URL is not configured. Set VITE_API_BASE_URL or enter your deployed FastAPI URL in Settings.'
    );
    this.name = 'BackendNotConfiguredError';
  }
}

export function getEnvBackendUrl(): string {
  return ENV_API_BASE_URL;
}

export function getStoredBackendUrl(): string {
  return (localStorage.getItem(STORAGE_KEY_URL) || '').trim().replace(/\/+$/, '');
}

export function getBackendUrl(): string {
  return getStoredBackendUrl() || ENV_API_BASE_URL;
}

export function isBackendConfigured(): boolean {
  return Boolean(getBackendUrl());
}

export function getBackendUrlSource(): 'settings_override' | 'env_var' | 'unconfigured' {
  if (getStoredBackendUrl()) return 'settings_override';
  if (ENV_API_BASE_URL) return 'env_var';
  return 'unconfigured';
}

export function setBackendUrl(url: string): void {
  const cleaned = url.trim().replace(/\/+$/, '');
  if (!cleaned) {
    localStorage.removeItem(STORAGE_KEY_URL);
  } else {
    localStorage.setItem(STORAGE_KEY_URL, cleaned);
  }
  window.dispatchEvent(new CustomEvent('afi:backend-updated'));
}

export function resetBackendUrlToEnv(): void {
  localStorage.removeItem(STORAGE_KEY_URL);
  window.dispatchEvent(new CustomEvent('afi:backend-updated'));
}

export function getActorRole(): string {
  return localStorage.getItem(STORAGE_KEY_ROLE) || 'admin';
}

export function setActorRole(role: string): void {
  localStorage.setItem(STORAGE_KEY_ROLE, role);
}

export function setApiKeyInMemory(key: string): void {
  inMemoryApiKey = key;
}

export const apiClient = axios.create({
  timeout: 120000,
});

apiClient.interceptors.request.use((config) => {
  const baseUrl = getBackendUrl();
  if (!baseUrl) {
    return Promise.reject(new BackendNotConfiguredError());
  }
  config.baseURL = baseUrl;
  config.headers = config.headers || {};
  config.headers['X-User-Role'] = getActorRole();
  config.headers['X-Actor'] = 'mtech_researcher';
  if (inMemoryApiKey) {
    config.headers['X-API-Key'] = inMemoryApiKey;
  }
  return config;
});

export function extractApiError(err: unknown): string {
  if (err instanceof BackendNotConfiguredError) {
    return err.message;
  }
  if (axios.isAxiosError(err)) {
    const targetUrl = getBackendUrl();
    if (!err.response) {
      return `Unable to reach the FastAPI backend at ${targetUrl || '(unconfigured)'}. Verify the server is running, HTTPS/CORS is enabled, and the URL in Settings is correct.`;
    }
    const detail = err.response.data?.detail;
    if (typeof detail === 'string') return detail;
    return `API error (${err.response.status}): ${err.message}`;
  }
  return err instanceof Error ? err.message : 'Unexpected error occurred.';
}

export async function checkBackendConnection(): Promise<{
  ok: boolean;
  latencyMs: number;
  health?: HealthCheckResponse;
  error?: string;
}> {
  if (!isBackendConfigured()) {
    return {
      ok: false,
      latencyMs: 0,
      error: 'No backend URL configured. Set VITE_API_BASE_URL or save your FastAPI URL in Settings.',
    };
  }
  const t0 = performance.now();
  try {
    const res = await apiClient.get<HealthCheckResponse>('/api/health');
    const latencyMs = Math.round(performance.now() - t0);
    return { ok: true, latencyMs, health: res.data };
  } catch (err) {
    const latencyMs = Math.round(performance.now() - t0);
    return { ok: false, latencyMs, error: extractApiError(err) };
  }
}

export const api = {
  health: () => apiClient.get<HealthCheckResponse>('/api/health'),

  // Dashboard
  getDashboardOverview: (params?: { dataset_id?: number; time_start?: number; time_end?: number }) =>
    apiClient.get('/api/dashboard/overview', { params }),
  getFraudTrends: (params?: { dataset_id?: number; time_start?: number; time_end?: number }) =>
    apiClient.get('/api/dashboard/fraud-trends', { params }),
  getDriftSummary: (dataset_id?: number) =>
    apiClient.get('/api/dashboard/drift-summary', { params: { dataset_id } }),
  getModelPerformanceSummary: () => apiClient.get('/api/dashboard/model-performance'),

  // Datasets
  listDatasets: () => apiClient.get('/api/datasets'),
  uploadDataset: (formData: FormData) =>
    apiClient.post('/api/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    }),
  getDatasetStats: (id: number) => apiClient.get(`/api/datasets/${id}/statistics`),
  previewDataset: (id: number, limit = 25) => apiClient.get(`/api/datasets/${id}/preview`, { params: { limit } }),
  activateDataset: (id: number) => apiClient.post(`/api/datasets/${id}/activate`),
  deleteDataset: (id: number) => apiClient.delete(`/api/datasets/${id}`),
  getTemplateDownloadUrl: () => {
    const base = getBackendUrl();
    return base ? `${base}/api/datasets/template` : '#';
  },

  // Preprocessing & Features
  runPreprocessing: (payload: Record<string, any>) => apiClient.post('/api/preprocessing/run', payload),
  getPreprocessingStatus: (datasetId: number) => apiClient.get(`/api/preprocessing/status/${datasetId}`),
  getProcessedDownloadUrl: (datasetId: number) => {
    const base = getBackendUrl();
    return base ? `${base}/api/preprocessing/download/${datasetId}` : '#';
  },
  generateFeatures: (payload: Record<string, any>) => apiClient.post('/api/features/generate', payload),
  getFeatureImportance: (dataset_id?: number) => apiClient.get('/api/features/importance', { params: { dataset_id } }),
  runImbalanceBenchmark: (payload: Record<string, any>) => apiClient.post('/api/features/imbalance-benchmark', payload),

  // Models & Predictions
  trainModel: (payload: Record<string, any>) => apiClient.post('/api/models/train', payload),
  listModels: () => apiClient.get('/api/models'),
  activateModel: (versionId: number) => apiClient.post(`/api/models/${versionId}/activate`),
  predictWithModel: (versionId: number, payload: Record<string, any>) =>
    apiClient.post(`/api/models/${versionId}/predict`, payload),

  // Transactions
  listTransactions: (params: Record<string, any>) => apiClient.get('/api/transactions', { params }),
  getTransactionDetail: (id: number) => apiClient.get(`/api/transactions/${id}`),
  predictTransaction: (payload: Record<string, any>) => apiClient.post('/api/transactions/predict', payload),
  updateInvestigation: (id: number, payload: Record<string, any>) =>
    apiClient.patch(`/api/transactions/${id}/investigation`, payload),

  // Drift & Adaptation
  startDriftMonitoring: (payload: Record<string, any>) => apiClient.post('/api/drift/start', payload),
  getDriftStatus: (dataset_id?: number) => apiClient.get('/api/drift/status', { params: { dataset_id } }),
  listDriftEvents: (dataset_id?: number) => apiClient.get('/api/drift/events', { params: { dataset_id } }),
  triggerAdaptation: (payload: Record<string, any>) => apiClient.post('/api/adaptation/trigger', payload),
  getAdaptationHistory: () => apiClient.get('/api/adaptation/history'),
  rollbackModel: (payload: Record<string, any>) => apiClient.post('/api/adaptation/rollback', payload),

  // Explainability
  getGlobalShap: (params?: { dataset_id?: number; model_version_id?: number }) =>
    apiClient.get('/api/explainability/global', { params }),
  explainTransactionShap: (payload: { transaction_id: number; model_version_id?: number }) =>
    apiClient.post('/api/explainability/shap', payload),

  // Experiments
  runExperiment: (payload: Record<string, any>) => apiClient.post('/api/experiments/run', payload),
  runAblationSuite: (dataset_id: number, algorithm = 'xgboost') =>
    apiClient.post('/api/experiments/run-ablation-suite', null, { params: { dataset_id, algorithm } }),
  listExperiments: (dataset_id?: number) => apiClient.get('/api/experiments', { params: { dataset_id } }),
  compareExperiments: (ids?: string) => apiClient.get('/api/experiments/compare', { params: { ids } }),

  // Reports
  generateReport: (payload: Record<string, any>) => apiClient.post('/api/reports/generate', payload),
  listReports: () => apiClient.get('/api/reports'),
  getReportDownloadUrl: (id: number) => {
    const base = getBackendUrl();
    return base ? `${base}/api/reports/${id}/download` : '#';
  },

  // Settings
  getSettings: () => apiClient.get('/api/settings'),
  updateSettings: (settings: Record<string, any>) => apiClient.put('/api/settings', { settings }),
  getAuditLogs: () => apiClient.get('/api/settings/audit-logs'),
};
