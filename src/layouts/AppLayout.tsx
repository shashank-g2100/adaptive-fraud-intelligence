import React, { useCallback, useEffect, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  Bell,
  Clock,
  Cpu,
  Database,
  FileText,
  FlaskConical,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Search,
  Settings,
  ShieldAlert,
  Sparkles,
  User,
  X,
} from 'lucide-react';
import {
  api,
  checkBackendConnection,
  getActorRole,
  getBackendUrl,
  HealthCheckResponse,
  isBackendConfigured,
} from '../services/api';
import { Dataset, DriftEventItem } from '../types';

interface AppLayoutProps {
  children: React.ReactNode;
  activeDatasetId?: number;
  onDatasetChange?: (id: number | undefined) => void;
  timeRange: { start?: number; end?: number };
  onTimeRangeChange: (range: { start?: number; end?: number }) => void;
}

type ConnectionStatus = 'checking' | 'connected' | 'unconfigured' | 'unreachable';

const NAV_ITEMS = [
  { path: '/', label: 'Dashboard', icon: LayoutDashboard },
  { path: '/transactions', label: 'Transaction Analysis', icon: Search },
  { path: '/fraud-detection', label: 'Fraud Detection', icon: ShieldAlert },
  { path: '/temporal-analytics', label: 'Temporal Analytics', icon: Clock },
  { path: '/drift-monitoring', label: 'Concept Drift Monitoring', icon: Activity },
  { path: '/adaptive-models', label: 'Adaptive Model Management', icon: RefreshCw },
  { path: '/explainability', label: 'Explainable AI', icon: Sparkles },
  { path: '/model-performance', label: 'Model Performance', icon: BarChart3 },
  { path: '/datasets', label: 'Dataset Management', icon: Database },
  { path: '/experiments', label: 'Experiments', icon: FlaskConical },
  { path: '/reports', label: 'Reports', icon: FileText },
  { path: '/settings', label: 'Settings', icon: Settings },
];

export default function AppLayout({
  children,
  activeDatasetId,
  onDatasetChange,
  timeRange,
  onTimeRangeChange,
}: AppLayoutProps) {
  const location = useLocation();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('checking');
  const [healthInfo, setHealthInfo] = useState<HealthCheckResponse | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [alerts, setAlerts] = useState<DriftEventItem[]>([]);
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);

  const verifyConnection = useCallback(async () => {
    if (!isBackendConfigured()) {
      setConnectionStatus('unconfigured');
      setHealthInfo(null);
      setConnectionError(null);
      setDatasets([]);
      setAlerts([]);
      return;
    }

    setConnectionStatus('checking');
    setConnectionError(null);

    const res = await checkBackendConnection();
    if (!res.ok || !res.health) {
      setConnectionStatus('unreachable');
      setHealthInfo(null);
      setConnectionError(res.error || 'FastAPI health check failed.');
      return;
    }

    setConnectionStatus('connected');
    setHealthInfo(res.health);

    try {
      const [dsRes, drRes] = await Promise.all([api.listDatasets(), api.listDriftEvents()]);
      setDatasets(dsRes.data || []);
      setAlerts((drRes.data || []).slice(0, 6));
    } catch {
      // Health check succeeded; keep connected state even if data queries fail transiently
    }
  }, []);

  useEffect(() => {
    verifyConnection();
  }, [location.pathname, verifyConnection]);

  useEffect(() => {
    const handler = () => verifyConnection();
    window.addEventListener('afi:backend-updated', handler);
    return () => window.removeEventListener('afi:backend-updated', handler);
  }, [verifyConnection]);

  const currentNav = NAV_ITEMS.find((n) =>
    n.path === '/' ? location.pathname === '/' : location.pathname.startsWith(n.path)
  );
  const pageTitle = currentNav ? currentNav.label : 'Transaction Investigation';
  const configuredUrl = getBackendUrl();

  const statusText = {
    checking: 'Checking...',
    connected: healthInfo?.database_status === 'connected' ? 'Connected' : 'API Connected (DB Error)',
    unconfigured: 'Not Configured',
    unreachable: 'Unreachable',
  }[connectionStatus];

  const statusColor = {
    checking: 'text-slate-300',
    connected: healthInfo?.database_status === 'connected' ? 'text-emerald-400' : 'text-amber-400',
    unconfigured: 'text-amber-400',
    unreachable: 'text-red-400',
  }[connectionStatus];

  return (
    <div className="min-h-screen flex bg-[#F8FAFC] text-slate-900">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-slate-950/50 z-30 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Dark Navy Sidebar */}
      <aside
        className={`fixed lg:static inset-y-0 left-0 z-40 w-[264px] shrink-0 bg-[#0B1324] text-slate-200 border-r border-slate-800 flex flex-col transition-transform duration-200 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        <div className="h-16 px-5 flex items-center justify-between border-b border-slate-800/80">
          <Link to="/" className="flex items-center gap-2.5 whitespace-nowrap shrink-0">
            <Cpu className="w-5 h-5 text-cyan-400 shrink-0" />
            <span className="text-sm font-semibold tracking-tight text-white">
              ADAPTIVE FRAUD INTELLIGENCE
            </span>
          </Link>
          <button
            onClick={() => setSidebarOpen(false)}
            className="lg:hidden p-1.5 text-slate-400 hover:text-white cursor-pointer"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active =
              item.path === '/'
                ? location.pathname === '/'
                : location.pathname.startsWith(item.path);
            return (
              <Link
                key={item.path}
                to={item.path}
                onClick={() => setSidebarOpen(false)}
                className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-sky-600/20 text-cyan-300 border border-sky-500/30'
                    : 'text-slate-300 hover:text-white hover:bg-slate-800/60 border border-transparent'
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-cyan-400' : 'text-slate-400'}`} />
                <span className="truncate">{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="px-4 py-3.5 border-t border-slate-800 text-xs text-slate-400 space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span>FastAPI Engine</span>
            <span className={`font-medium ${statusColor}`}>{statusText}</span>
          </div>
          <div className="truncate text-[11px] text-slate-500 font-mono">
            {configuredUrl || 'Set VITE_API_BASE_URL or Settings'}
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar */}
        <header className="h-16 bg-white border-b border-slate-200 px-4 lg:px-6 flex items-center justify-between gap-4 sticky top-0 z-20">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden p-2 rounded-lg border border-slate-200 text-slate-700 hover:bg-slate-50 cursor-pointer"
              aria-label="Open navigation"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-slate-400 hidden sm:inline whitespace-nowrap">Research Console</span>
              <span className="text-slate-300 hidden sm:inline">/</span>
              <h1 className="text-base font-semibold text-slate-900 truncate">{pageTitle}</h1>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {/* Global Dataset Selector */}
            {datasets.length > 0 && onDatasetChange && (
              <select
                aria-label="Active dataset filter"
                value={activeDatasetId ?? ''}
                onChange={(e) => onDatasetChange(e.target.value ? Number(e.target.value) : undefined)}
                className="hidden md:block text-xs bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-slate-700 focus:outline-none focus:ring-2 focus:ring-sky-500 max-w-[180px]"
              >
                <option value="">Active Dataset (Auto)</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.row_count.toLocaleString()})
                  </option>
                ))}
              </select>
            )}

            {/* Global Time-Window Filter */}
            <div className="hidden xl:flex items-center gap-1.5 text-xs">
              <span className="text-slate-500">Time (s):</span>
              <input
                type="number"
                placeholder="Min"
                value={timeRange.start ?? ''}
                onChange={(e) =>
                  onTimeRangeChange({
                    ...timeRange,
                    start: e.target.value ? Number(e.target.value) : undefined,
                  })
                }
                className="w-20 px-2 py-1.5 bg-slate-50 border border-slate-200 rounded-lg font-mono tabular-nums"
              />
              <span className="text-slate-400">-</span>
              <input
                type="number"
                placeholder="Max"
                value={timeRange.end ?? ''}
                onChange={(e) =>
                  onTimeRangeChange({
                    ...timeRange,
                    end: e.target.value ? Number(e.target.value) : undefined,
                  })
                }
                className="w-20 px-2 py-1.5 bg-slate-50 border border-slate-200 rounded-lg font-mono tabular-nums"
              />
            </div>

            {/* Notifications */}
            <div className="relative">
              <button
                onClick={() => {
                  setNotifOpen(!notifOpen);
                  setProfileOpen(false);
                }}
                className="p-2 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50 hover:text-slate-900 relative cursor-pointer"
                aria-label="Drift and alert notifications"
              >
                <Bell className="w-4 h-4" />
                {alerts.length > 0 && (
                  <span className="absolute -top-1 -right-1 w-4 h-4 bg-red-600 text-white text-[10px] font-mono rounded-full flex items-center justify-center">
                    {alerts.length}
                  </span>
                )}
              </button>

              {notifOpen && (
                <div className="absolute right-0 mt-2 w-80 bg-white border border-slate-200 rounded-xl shadow-lg z-50 overflow-hidden">
                  <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-900">Recent Drift & Security Alerts</span>
                    <button
                      onClick={() => {
                        setNotifOpen(false);
                        navigate('/drift-monitoring');
                      }}
                      className="text-xs text-sky-600 hover:underline cursor-pointer"
                    >
                      View all
                    </button>
                  </div>
                  <div className="max-h-72 overflow-y-auto divide-y divide-slate-100">
                    {alerts.length === 0 ? (
                      <div className="p-4 text-xs text-slate-500">No drift events recorded yet.</div>
                    ) : (
                      alerts.map((a) => (
                        <div key={a.id} className="p-3 text-xs hover:bg-slate-50">
                          <div className="font-medium text-slate-900">
                            {a.detector_name} · {a.drift_status}
                          </div>
                          <div className="text-slate-600 mt-0.5 line-clamp-2">{a.detection_reason}</div>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* Analyst Profile */}
            <div className="relative">
              <button
                onClick={() => {
                  setProfileOpen(!profileOpen);
                  setNotifOpen(false);
                }}
                className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg border border-slate-200 text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
              >
                <User className="w-4 h-4 text-slate-500" />
                <span className="hidden sm:inline capitalize">{getActorRole()}</span>
              </button>

              {profileOpen && (
                <div className="absolute right-0 mt-2 w-56 bg-white border border-slate-200 rounded-xl shadow-lg z-50 p-3 text-xs">
                  <div className="font-semibold text-slate-900">M.Tech Cybersecurity Lab</div>
                  <div className="text-slate-500 mt-0.5">Role: {getActorRole().toUpperCase()}</div>
                  <div className="border-t border-slate-100 my-2.5" />
                  <button
                    onClick={() => {
                      setProfileOpen(false);
                      navigate('/settings');
                    }}
                    className="w-full text-left px-2 py-1.5 rounded hover:bg-slate-100 text-slate-700 cursor-pointer"
                  >
                    Backend & Security Settings
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Page Viewport */}
        <main className="flex-1 p-4 lg:p-6 max-w-[1600px] w-full mx-auto">
          {connectionStatus === 'unconfigured' && location.pathname !== '/settings' && (
            <div className="mb-5 bg-slate-900 text-slate-100 border border-slate-700 rounded-xl p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div className="text-xs space-y-1">
                <div className="font-semibold text-sm text-cyan-300">
                  Python FastAPI Backend URL Not Configured
                </div>
                <p className="text-slate-300 leading-relaxed">
                  Hosted preview environments cannot reach a local <code className="font-mono text-cyan-200">localhost</code> port.
                  Deploy the <code className="font-mono text-cyan-200">backend/</code> FastAPI service (e.g., on Google Cloud Run) and set{' '}
                  <code className="bg-slate-800 px-1.5 py-0.5 rounded font-mono text-cyan-200">VITE_API_BASE_URL</code> or enter your HTTPS service URL in Settings.
                </p>
              </div>
              <Link
                to="/settings"
                className="px-3.5 py-2 bg-sky-600 hover:bg-sky-500 text-white text-xs font-medium rounded-lg whitespace-nowrap shrink-0 text-center"
              >
                Configure Backend URL
              </Link>
            </div>
          )}

          {connectionStatus === 'unreachable' && location.pathname !== '/settings' && (
            <div className="mb-5 bg-slate-900 text-slate-100 border border-red-800/70 rounded-xl p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div className="text-xs space-y-1">
                <div className="font-semibold text-sm text-red-300">
                  FastAPI Backend Unreachable ({configuredUrl})
                </div>
                <p className="text-slate-300 leading-relaxed">
                  {connectionError}
                </p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  onClick={verifyConnection}
                  className="px-3.5 py-2 bg-slate-800 hover:bg-slate-700 text-white text-xs font-medium rounded-lg whitespace-nowrap cursor-pointer"
                >
                  Retry
                </button>
                <Link
                  to="/settings"
                  className="px-3.5 py-2 bg-sky-600 hover:bg-sky-500 text-white text-xs font-medium rounded-lg whitespace-nowrap"
                >
                  Backend Settings
                </Link>
              </div>
            </div>
          )}

          {children}
        </main>
      </div>
    </div>
  );
}
