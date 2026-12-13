import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, extractApiError } from '../services/api';
import { DashboardOverview, DriftEventItem } from '../types';
import {
  ActionButton,
  EmptyState,
  ErrorBanner,
  MetricTile,
  Panel,
  PanelHeader,
  SemanticText,
  SkeletonTable,
} from '../components/ui/Primitives';

interface DashboardPageProps {
  datasetId?: number;
  timeRange: { start?: number; end?: number };
}

export default function DashboardPage({ datasetId, timeRange }: DashboardPageProps) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [overview, setOverview] = useState<DashboardOverview | null>(null);
  const [trends, setTrends] = useState<any[]>([]);
  const [modelPerf, setModelPerf] = useState<any[]>([]);
  const [driftEvents, setDriftEvents] = useState<DriftEventItem[]>([]);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const params = {
        dataset_id: datasetId,
        time_start: timeRange.start,
        time_end: timeRange.end,
      };
      const [ovRes, trRes, mpRes, drRes] = await Promise.all([
        api.getDashboardOverview(params),
        api.getFraudTrends(params),
        api.getModelPerformanceSummary(),
        api.getDriftSummary(datasetId),
      ]);
      setOverview(ovRes.data);
      setTrends(trRes.data.series || []);
      setModelPerf(mpRes.data.models || []);
      setDriftEvents(drRes.data.events || []);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, [datasetId, timeRange.start, timeRange.end]);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          {Array.from({ length: 10 }).map((_, i) => (
            <div key={i} className="h-24 bg-white border border-slate-200 rounded-xl animate-pulse" />
          ))}
        </div>
        <Panel>
          <SkeletonTable rows={6} />
        </Panel>
      </div>
    );
  }

  if (error) {
    return <ErrorBanner message={error} />;
  }

  if (!overview || !overview.has_dataset) {
    return (
      <EmptyState
        title="No Active Transaction Dataset Loaded"
        description="Upload the European Credit Card Fraud Detection dataset (creditcard.csv) or download the sample template in Dataset Management to begin preprocessing, temporal feature engineering, and fraud modeling."
        action={
          <Link to="/datasets">
            <ActionButton>Go to Dataset Management</ActionButton>
          </Link>
        }
      />
    );
  }

  const donutData = [
    { name: 'Legitimate', value: overview.legitimate_transactions, color: '#16A34A' },
    { name: 'Fraudulent', value: overview.fraud_detected, color: '#DC2626' },
  ];

  const riskColors: Record<string, string> = {
    Low: '#16A34A',
    Medium: '#0284C7',
    High: '#D97706',
    Critical: '#DC2626',
  };

  return (
    <div className="space-y-6">
      {/* Header Metadata Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="text-xs text-slate-600 flex items-center gap-2">
          <span className="font-semibold text-slate-900">{overview.dataset_name}</span>
          <span aria-hidden="true">·</span>
          <span>Active Model: {overview.current_model_version}</span>
          <span aria-hidden="true">·</span>
          <span>Algorithm: {overview.current_model_algorithm}</span>
        </div>
        <ActionButton variant="secondary" size="sm" onClick={loadData}>
          Refresh Metrics
        </ActionButton>
      </div>

      {/* 10 Required KPI Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-5 gap-4">
        <MetricTile
          label="Total Transactions Analysed"
          value={overview.total_transactions.toLocaleString()}
          context="Chronological records"
        />
        <MetricTile
          label="Fraudulent Transactions Detected"
          value={overview.fraud_detected.toLocaleString()}
          tone="critical"
          context="Confirmed / detected class 1"
        />
        <MetricTile
          label="Legitimate Transactions"
          value={overview.legitimate_transactions.toLocaleString()}
          tone="good"
          context="Class 0 volume"
        />
        <MetricTile
          label="Fraud Detection Rate"
          value={`${overview.fraud_detection_rate.toFixed(3)}%`}
          tone="warn"
          context="Dataset fraud prevalence"
        />
        <MetricTile
          label="Current Model Precision"
          value={overview.precision.toFixed(4)}
          tone="accent"
          context="Test split precision"
        />
        <MetricTile
          label="Current Model Recall"
          value={overview.recall.toFixed(4)}
          tone="accent"
          context="Test split sensitivity"
        />
        <MetricTile
          label="PR-AUC"
          value={overview.pr_auc.toFixed(4)}
          tone="good"
          context="Primary imbalanced metric"
        />
        <MetricTile
          label="False Positive Rate"
          value={overview.false_positive_rate.toFixed(5)}
          tone="warn"
          context="Legitimate flagged rate"
        />
        <MetricTile
          label="Number of Drift Events"
          value={overview.drift_events_count}
          tone={overview.drift_events_count > 0 ? 'warn' : 'neutral'}
          context="ADWIN / DDM / EDDM / PSI"
        />
        <MetricTile
          label="Current Model Version"
          value={overview.current_model_version}
          context={overview.current_model_algorithm}
        />
      </div>

      {/* A & B: Transaction Overview + Fraud Trends */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel>
          <PanelHeader
            title="A. Transaction Overview"
            subtitle="Chronological transaction volume across time buckets"
          />
          <div className="p-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bucket" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Line type="monotone" dataKey="total" name="Total Tx" stroke="#0284C7" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title="B. Fraud Trends"
            subtitle="Legitimate versus fraudulent transactions over chronological intervals"
          />
          <div className="p-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bucket" tick={{ fontSize: 11 }} />
                <YAxis yAxisId="left" tick={{ fontSize: 11 }} />
                <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line yAxisId="left" type="monotone" dataKey="legit" name="Legitimate" stroke="#16A34A" strokeWidth={2} dot={false} />
                <Line yAxisId="right" type="monotone" dataKey="fraud" name="Fraudulent" stroke="#DC2626" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      </div>

      {/* C, D, E: Donut, Amount Histogram, Risk Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Panel>
          <PanelHeader title="C. Fraud Distribution" subtitle="Legitimate vs Fraudulent split" />
          <div className="p-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={donutData} dataKey="value" nameKey="name" innerRadius={55} outerRadius={85} paddingAngle={2}>
                  {donutData.map((d) => (
                    <Cell key={d.name} fill={d.color} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel>
          <PanelHeader title="D. Transaction Amount Analysis" subtitle="Log-binned amount distribution" />
          <div className="p-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={overview.amount_histogram}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bin_label" tick={{ fontSize: 10 }} interval={1} angle={-20} textAnchor="end" height={45} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" name="Transactions" fill="#0891B2" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel>
          <PanelHeader title="E. Fraud Risk Distribution" subtitle="Low, Medium, High, and Critical tiers" />
          <div className="p-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={overview.risk_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="level" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" name="Count" radius={[4, 4, 0, 0]}>
                  {overview.risk_distribution.map((r) => (
                    <Cell key={r.level} fill={riskColors[r.level] || '#0284C7'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      </div>

      {/* F & G: Model Performance + Drift Monitoring Timeline */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel>
          <PanelHeader
            title="F. Model Performance"
            subtitle="Comparison of Precision, Recall, F1-score, and PR-AUC across versions"
            action={
              <Link to="/fraud-detection" className="text-xs text-sky-600 hover:underline font-medium">
                Train Model
              </Link>
            }
          />
          <div className="p-4 h-72">
            {modelPerf.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                No trained model versions yet. Train a classifier in Fraud Detection.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={modelPerf}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="algorithm" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="precision" name="Precision" fill="#0284C7" />
                  <Bar dataKey="recall" name="Recall" fill="#0891B2" />
                  <Bar dataKey="f1_score" name="F1-Score" fill="#1E293B" />
                  <Bar dataKey="pr_auc" name="PR-AUC" fill="#16A34A" />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title="G. Drift Monitoring Timeline"
            subtitle="Detected concept drift, data drift, and degradation events"
            action={
              <Link to="/drift-monitoring" className="text-xs text-sky-600 hover:underline font-medium">
                Run Monitor
              </Link>
            }
          />
          <div className="p-4 max-h-72 overflow-y-auto divide-y divide-slate-100">
            {driftEvents.length === 0 ? (
              <div className="py-16 text-center text-xs text-slate-500">
                No drift events detected yet. Run Concept Drift Monitoring to evaluate stream stability.
              </div>
            ) : (
              driftEvents.map((ev: any) => (
                <div key={ev.id} className="py-2.5 flex items-center justify-between gap-4 text-xs">
                  <div className="min-w-0">
                    <div className="font-medium text-slate-900">
                      Window {ev.window_index ?? '-'} · {ev.detector} · {ev.category}
                    </div>
                    <div className="text-slate-500 mt-0.5 truncate">Affected: {ev.affected}</div>
                  </div>
                  <SemanticText status={ev.status} />
                </div>
              ))
            )}
          </div>
        </Panel>
      </div>

      {/* H: Recent Fraud Alerts */}
      <Panel>
        <PanelHeader
          title="H. Recent Fraud Alerts"
          subtitle="Highest-risk transactions scored by active model"
          action={
            <Link to="/transactions" className="text-xs text-sky-600 hover:underline font-medium">
              Investigate All
            </Link>
          }
        />
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Transaction ID</th>
                <th className="py-2.5 px-4 font-semibold text-right">Time (s)</th>
                <th className="py-2.5 px-4 font-semibold text-right">Amount</th>
                <th className="py-2.5 px-4 font-semibold text-right">Fraud Probability</th>
                <th className="py-2.5 px-4 font-semibold">Risk Level</th>
                <th className="py-2.5 px-4 font-semibold">Model Version</th>
                <th className="py-2.5 px-4 font-semibold text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {overview.recent_alerts.map((row) => (
                <tr key={row.transaction_id} className="hover:bg-slate-50">
                  <td className="py-2.5 px-4 font-mono text-slate-900">{row.tx_external_id}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{row.time_seconds.toFixed(1)}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{row.amount.toFixed(2)}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                    {row.fraud_probability !== null ? `${(row.fraud_probability * 100).toFixed(2)}%` : 'Pending'}
                  </td>
                  <td className="py-2.5 px-4">
                    <SemanticText status={row.risk_level} />
                  </td>
                  <td className="py-2.5 px-4 font-mono text-slate-600">{row.model_version}</td>
                  <td className="py-2.5 px-4 text-right">
                    <Link
                      to={`/transactions/${row.transaction_id}`}
                      className="text-sky-600 hover:underline font-medium"
                    >
                      Inspect
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
