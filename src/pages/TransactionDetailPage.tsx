import React, { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ArrowLeft, FileDown } from 'lucide-react';
import { api, extractApiError } from '../services/api';
import {
  ActionButton,
  ErrorBanner,
  MetricTile,
  Panel,
  PanelHeader,
  SemanticText,
  SkeletonTable,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function TransactionDetailPage() {
  const { id } = useParams();
  const txId = Number(id);
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const [invStatus, setInvStatus] = useState('Under Investigation');
  const [notes, setNotes] = useState('');
  const [confirmTruth, setConfirmTruth] = useState(false);
  const [saving, setSaving] = useState(false);

  const loadDetail = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getTransactionDetail(txId);
      setData(res.data);
      if (res.data.investigations?.length) {
        setInvStatus(res.data.investigations[0].status);
        setNotes(res.data.investigations[0].notes || '');
      }
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (txId) loadDetail();
  }, [txId]);

  const handleSaveDecision = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    setSuccess(null);
    try {
      await api.updateInvestigation(txId, {
        status: invStatus,
        notes,
        confirm_ground_truth: confirmTruth,
      });
      setSuccess('Investigation record persisted to PostgreSQL.');
      await loadDetail();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setSaving(false);
    }
  };

  const handleExportPdf = async () => {
    try {
      const res = await api.generateReport({ report_type: 'transaction_pdf', transaction_id: txId });
      window.open(api.getReportDownloadUrl(res.data.id), '_blank', 'noopener');
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  if (loading) return <Panel><SkeletonTable rows={8} /></Panel>;
  if (error && !data) return <ErrorBanner message={error} />;
  if (!data) return null;

  const { transaction: tx, prediction: pred, model_version: mv, shap, investigations, related_drift_events } = data;
  const probPct = pred ? pred.fraud_probability * 100 : 0;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between gap-4">
        <Link to="/transactions" className="inline-flex items-center gap-1.5 text-xs font-medium text-sky-600 hover:underline">
          <ArrowLeft className="w-3.5 h-3.5" /> Back to Transaction Analysis
        </Link>
        <ActionButton variant="secondary" size="sm" onClick={handleExportPdf}>
          <FileDown className="w-3.5 h-3.5" /> Export Investigation PDF
        </ActionButton>
      </div>

      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      {/* Summary Tiles */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
        <MetricTile label="Transaction ID" value={tx.tx_external_id} context={`Split: ${tx.split_partition || 'unsplit'}`} />
        <MetricTile label="Amount" value={tx.amount.toFixed(2)} context={`Time: ${tx.time_seconds.toFixed(1)}s`} />
        <MetricTile
          label="Fraud Probability"
          value={pred ? `${probPct.toFixed(2)}%` : 'Untrained'}
          tone={probPct >= 75 ? 'critical' : probPct >= 50 ? 'warn' : 'good'}
          context={pred ? `Threshold: ${(pred.classification_threshold * 100).toFixed(0)}%` : 'Train model first'}
        />
        <MetricTile
          label="Risk Classification"
          value={pred ? pred.risk_level : 'Pending'}
          tone={pred?.risk_level === 'Critical' ? 'critical' : pred?.risk_level === 'High' ? 'warn' : 'neutral'}
          context={mv ? `Model ${mv.version_tag}` : 'No active model'}
        />
        <MetricTile
          label="Inference Latency"
          value={pred ? `${pred.prediction_latency_ms} ms` : '-'}
          context={tx.label_confirmed ? `Actual Class: ${tx.actual_class}` : 'Label unconfirmed'}
        />
      </div>

      {/* Probability Gauge + SHAP Explanation */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Panel>
          <PanelHeader title="Fraud Probability Gauge" subtitle="Score vs binary threshold & risk band" />
          <div className="p-5 space-y-4">
            <div>
              <div className="flex justify-between text-xs font-mono mb-1.5">
                <span>0%</span>
                <span className="font-semibold text-slate-900">{probPct.toFixed(2)}%</span>
                <span>100%</span>
              </div>
              <div className="w-full h-4 bg-slate-100 rounded-full overflow-hidden border border-slate-200">
                <div
                  className={`h-full transition-all ${
                    probPct >= 75 ? 'bg-red-600' : probPct >= 50 ? 'bg-amber-500' : probPct >= 25 ? 'bg-sky-600' : 'bg-emerald-600'
                  }`}
                  style={{ width: `${Math.min(100, Math.max(2, probPct))}%` }}
                />
              </div>
            </div>
            {pred && (
              <div className="text-xs text-slate-600 space-y-1.5 pt-2 border-t border-slate-100">
                <div className="flex justify-between">
                  <span>Predicted Binary Class:</span>
                  <SemanticText status={pred.predicted_class === 1 ? 'Fraudulent' : 'Legitimate'} />
                </div>
                <div className="flex justify-between">
                  <span>Model Version:</span>
                  <span className="font-mono text-slate-900">{mv?.version_tag}</span>
                </div>
                <div className="flex justify-between">
                  <span>Algorithm:</span>
                  <span className="font-mono text-slate-900">{mv?.algorithm}</span>
                </div>
              </div>
            )}
          </div>
        </Panel>

        <Panel className="lg:col-span-2">
          <PanelHeader title="Local SHAP Feature Attributions" subtitle="Real SHAP contribution magnitudes for this transaction" />
          <div className="p-4">
            {!shap ? (
              <div className="py-12 text-center text-xs text-slate-500">
                Train and activate a model to compute real SHAP explanations for this transaction.
              </div>
            ) : (
              <div className="space-y-4">
                <p className="text-xs text-slate-700 bg-slate-50 border border-slate-200 rounded-lg p-3 leading-relaxed">
                  {shap.explanation_summary}
                </p>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={shap.top_contributions} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="feature" width={130} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="shap_value" name="SHAP Contribution">
                        {shap.top_contributions.map((c: any) => (
                          <Cell key={c.feature} fill={c.shap_value >= 0 ? '#DC2626' : '#0284C7'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        </Panel>
      </div>

      {/* Temporal-Contextual Features & Analyst Decision */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel>
          <PanelHeader title="Temporal-Contextual Features" subtitle="Causal historical signals computed prior to this transaction" />
          <div className="p-4 max-h-72 overflow-y-auto">
            {Object.keys(tx.temporal_features || {}).length === 0 ? (
              <div className="text-xs text-slate-500 py-8 text-center">
                No temporal-contextual features generated yet. Run Feature Engineering in Temporal Analytics.
              </div>
            ) : (
              <table className="w-full text-xs font-mono tabular-nums">
                <tbody className="divide-y divide-slate-100">
                  {Object.entries(tx.temporal_features).map(([k, v]) => (
                    <tr key={k}>
                      <td className="py-1.5 text-slate-700">{k}</td>
                      <td className="py-1.5 text-right text-slate-900">{Number(v).toFixed(5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title="Analyst Investigation Decision"
            subtitle="Analyst tags are tracked separately unless ground truth is explicitly confirmed"
          />
          <form onSubmit={handleSaveDecision} className="p-5 space-y-4 text-xs">
            <div>
              <label className="block font-medium text-slate-700 mb-1">Investigation Status</label>
              <select
                value={invStatus}
                onChange={(e) => setInvStatus(e.target.value)}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
              >
                <option value="Under Investigation">Under Investigation</option>
                <option value="Confirmed Fraud">Confirmed Fraud</option>
                <option value="False Positive">False Positive</option>
                <option value="Resolved">Resolved</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-slate-700 mb-1">Investigation Notes</label>
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Document SHAP indicators, temporal anomalies, or verification notes..."
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm"
              />
            </div>
            <label className="flex items-center gap-2 text-slate-700">
              <input
                type="checkbox"
                checked={confirmTruth}
                onChange={(e) => setConfirmTruth(e.target.checked)}
              />
              <span>Explicitly confirm label as verified ground truth for future adaptive updates</span>
            </label>
            <ActionButton type="submit" disabled={saving}>
              {saving ? 'Saving...' : 'Save Investigation Decision'}
            </ActionButton>

            {investigations?.length > 0 && (
              <div className="pt-3 border-t border-slate-100 space-y-1.5">
                <div className="font-semibold text-slate-700">Audit Trail</div>
                {investigations.slice(0, 3).map((inv: any) => (
                  <div key={inv.id} className="text-slate-600">
                    {inv.status} · {inv.analyst_name} · {new Date(inv.updated_at).toLocaleString()}
                  </div>
                ))}
              </div>
            )}
          </form>
        </Panel>
      </div>

      {/* Related Drift Events */}
      {related_drift_events?.length > 0 && (
        <Panel>
          <PanelHeader title="Related Dataset Drift Context" subtitle="Recent drift monitoring events on this dataset" />
          <div className="divide-y divide-slate-100 p-4 text-xs">
            {related_drift_events.map((d: any) => (
              <div key={d.id} className="py-2 flex items-center justify-between gap-4">
                <div>
                  <span className="font-semibold text-slate-900">{d.detector_name}</span>
                  <span className="text-slate-500"> · {d.detection_reason}</span>
                </div>
                <SemanticText status={d.drift_status} />
              </div>
            ))}
          </div>
        </Panel>
      )}
    </div>
  );
}
