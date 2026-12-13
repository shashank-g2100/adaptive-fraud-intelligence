import React, { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Loader2, RefreshCw, XCircle } from 'lucide-react';
import {
  api,
  checkBackendConnection,
  extractApiError,
  getActorRole,
  getBackendUrl,
  getBackendUrlSource,
  getEnvBackendUrl,
  HealthCheckResponse,
  resetBackendUrlToEnv,
  setActorRole,
  setApiKeyInMemory,
  setBackendUrl,
} from '../services/api';
import {
  ActionButton,
  ErrorBanner,
  Panel,
  PanelHeader,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function SettingsPage() {
  const [backendUrlInput, setBackendUrlInput] = useState(getBackendUrl());
  const [role, setRoleInput] = useState(getActorRole());
  const [apiKey, setApiKey] = useState('');

  const [connState, setConnState] = useState<'idle' | 'checking' | 'connected' | 'failed'>('idle');
  const [connLatency, setConnLatency] = useState<number | null>(null);
  const [healthInfo, setHealthInfo] = useState<HealthCheckResponse | null>(null);
  const [connError, setConnError] = useState<string | null>(null);

  const [threshold, setThreshold] = useState(0.5);
  const [lowMax, setLowMax] = useState(0.25);
  const [mediumMax, setMediumMax] = useState(0.5);
  const [highMax, setHighMax] = useState(0.75);
  const [auditLogs, setAuditLogs] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadBackendData = useCallback(async () => {
    try {
      const [sRes, aRes] = await Promise.all([api.getSettings(), api.getAuditLogs()]);
      const s = sRes.data;
      if (s.classification_threshold) setThreshold(s.classification_threshold);
      if (s.risk_thresholds) {
        setLowMax(s.risk_thresholds.low_max);
        setMediumMax(s.risk_thresholds.medium_max);
        setHighMax(s.risk_thresholds.high_max);
      }
      setAuditLogs(aRes.data || []);
    } catch {
      // Backend not connected yet
    }
  }, []);

  const runHealthCheck = useCallback(async () => {
    setConnState('checking');
    setConnError(null);
    const res = await checkBackendConnection();
    setConnLatency(res.latencyMs);
    if (res.ok && res.health) {
      setConnState('connected');
      setHealthInfo(res.health);
      await loadBackendData();
    } else {
      setConnState('failed');
      setHealthInfo(null);
      setConnError(res.error || 'Health check failed.');
    }
  }, [loadBackendData]);

  useEffect(() => {
    runHealthCheck();
  }, [runHealthCheck]);

  const handleSaveConnection = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSuccess(null);

    const trimmed = backendUrlInput.trim();
    if (trimmed && !/^https?:\/\/.+/i.test(trimmed)) {
      setError('Backend URL must start with https:// or http:// (for example, your Cloud Run service URL).');
      return;
    }

    setBackendUrl(trimmed);
    setActorRole(role);
    if (apiKey.trim()) setApiKeyInMemory(apiKey.trim());

    await runHealthCheck();
  };

  const handleResetToEnv = async () => {
    resetBackendUrlToEnv();
    setBackendUrlInput(getEnvBackendUrl());
    setError(null);
    setSuccess(null);
    await runHealthCheck();
  };

  const handleSaveThresholds = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSuccess(null);
    try {
      await api.updateSettings({
        classification_threshold: threshold,
        risk_thresholds: { low_max: lowMax, medium_max: mediumMax, high_max: highMax },
      });
      setSuccess('System risk thresholds updated in PostgreSQL.');
      await loadBackendData();
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  const envUrl = getEnvBackendUrl();
  const source = getBackendUrlSource();

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      {/* Live Health & Connection Status Card */}
      <Panel>
        <PanelHeader
          title="Backend Connection Diagnostics (GET /api/health)"
          subtitle={`Source: ${
            source === 'settings_override'
              ? 'Custom URL saved in Settings'
              : source === 'env_var'
              ? 'VITE_API_BASE_URL build environment variable'
              : 'Not configured'
          }`}
          action={
            <ActionButton variant="secondary" size="sm" onClick={runHealthCheck} disabled={connState === 'checking'}>
              <RefreshCw className={`w-3.5 h-3.5 ${connState === 'checking' ? 'animate-spin' : ''}`} />
              Check Connection
            </ActionButton>
          }
        />
        <div className="p-5 text-xs space-y-3">
          {connState === 'checking' && (
            <div className="flex items-center gap-2 text-slate-600">
              <Loader2 className="w-4 h-4 animate-spin text-sky-600" />
              <span>Checking FastAPI health endpoint at {getBackendUrl() || '(none)'}...</span>
            </div>
          )}

          {connState === 'connected' && healthInfo && (
            <div className="bg-emerald-50 border border-emerald-200 rounded-xl p-4 text-emerald-900 space-y-2">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                <span>Connected to {healthInfo.service}</span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1 font-mono">
                <div>API Status: {healthInfo.status}</div>
                <div>PostgreSQL: {healthInfo.database_status} ({healthInfo.database_dialect})</div>
                <div>Latency: {connLatency} ms</div>
                <div>Version: {healthInfo.version}</div>
              </div>
              {healthInfo.database_error && (
                <div className="text-amber-800 bg-amber-50 border border-amber-200 rounded p-2 font-mono">
                  Database Error: {healthInfo.database_error}
                </div>
              )}
            </div>
          )}

          {connState === 'failed' && (
            <div className="bg-red-50 border border-red-200 rounded-xl p-4 text-red-900 space-y-1.5">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <XCircle className="w-4 h-4 text-red-600" />
                <span>Backend Connection Failed</span>
              </div>
              <p>{connError}</p>
            </div>
          )}

          <div className="text-slate-500 font-mono">
            VITE_API_BASE_URL (build-time env): {envUrl || '(not set)'}
          </div>
        </div>
      </Panel>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel>
          <PanelHeader
            title="Python FastAPI Backend & RBAC Connection"
            subtitle="Enter your Google Cloud Run or local FastAPI URL (shared by all 12 modules)"
          />
          <form onSubmit={handleSaveConnection} className="p-5 space-y-4 text-xs">
            <div>
              <label className="block font-medium text-slate-700 mb-1">FastAPI Backend Base URL</label>
              <input
                type="url"
                value={backendUrlInput}
                onChange={(e) => setBackendUrlInput(e.target.value)}
                placeholder="https://adaptive-fraud-api-xxxxxxxxxx.a.run.app"
                className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono text-sm"
              />
            </div>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block font-medium text-slate-700 mb-1">RBAC Role</label>
                <select
                  value={role}
                  onChange={(e) => setRoleInput(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
                >
                  <option value="admin">Admin (Full Access + Rollback)</option>
                  <option value="analyst">Analyst (Train, Drift, Investigate)</option>
                  <option value="viewer">Viewer (Read-Only)</option>
                </select>
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">API Key (Optional, Memory Only)</label>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="If REQUIRE_AUTH=true"
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono text-sm"
                />
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <ActionButton type="submit">Save & Test Connection</ActionButton>
              {source === 'settings_override' && (
                <ActionButton type="button" variant="secondary" onClick={handleResetToEnv}>
                  Reset to VITE_API_BASE_URL
                </ActionButton>
              )}
            </div>
          </form>
        </Panel>

        <Panel>
          <PanelHeader
            title="Risk Band & Classification Thresholds"
            subtitle="Separates probability risk tiers from the binary classification cutoff"
          />
          <form onSubmit={handleSaveThresholds} className="p-5 space-y-4 text-xs">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Binary Cutoff</label>
                <input type="number" step="0.05" value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="w-full px-2.5 py-2 border border-slate-300 rounded-lg font-mono" />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Low Max</label>
                <input type="number" step="0.05" value={lowMax} onChange={(e) => setLowMax(Number(e.target.value))} className="w-full px-2.5 py-2 border border-slate-300 rounded-lg font-mono" />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Medium Max</label>
                <input type="number" step="0.05" value={mediumMax} onChange={(e) => setMediumMax(Number(e.target.value))} className="w-full px-2.5 py-2 border border-slate-300 rounded-lg font-mono" />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">High Max</label>
                <input type="number" step="0.05" value={highMax} onChange={(e) => setHighMax(Number(e.target.value))} className="w-full px-2.5 py-2 border border-slate-300 rounded-lg font-mono" />
              </div>
            </div>
            <ActionButton type="submit" variant="secondary">Save Thresholds</ActionButton>
          </form>
        </Panel>
      </div>

      {/* Security Audit Logs */}
      <Panel>
        <PanelHeader title="Security & Model Operations Audit Log" subtitle="Immutable log of dataset, training, adaptation, and rollback actions" />
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Timestamp</th>
                <th className="py-2.5 px-4 font-semibold">Actor</th>
                <th className="py-2.5 px-4 font-semibold">Role</th>
                <th className="py-2.5 px-4 font-semibold">Action</th>
                <th className="py-2.5 px-4 font-semibold">Resource</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {auditLogs.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-slate-500">
                    No audit log entries recorded yet.
                  </td>
                </tr>
              ) : (
                auditLogs.map((l) => (
                  <tr key={l.id} className="hover:bg-slate-50">
                    <td className="py-2.5 px-4 font-mono text-slate-500">{new Date(l.created_at).toLocaleString()}</td>
                    <td className="py-2.5 px-4 font-medium">{l.actor}</td>
                    <td className="py-2.5 px-4 font-mono">{l.role}</td>
                    <td className="py-2.5 px-4 font-mono text-sky-700">{l.action}</td>
                    <td className="py-2.5 px-4 font-mono">{l.resource_type} · {l.resource_id || '-'}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
