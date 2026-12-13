import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, extractApiError } from '../services/api';
import { Dataset, ExperimentComparisonRow } from '../types';
import {
  ActionButton,
  EmptyState,
  ErrorBanner,
  Panel,
  PanelHeader,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function ModelPerformancePage({ datasetId }: { datasetId?: number }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDs, setSelectedDs] = useState<number | undefined>(datasetId);
  const [ablationAlgo, setAblationAlgo] = useState('xgboost');
  const [rows, setRows] = useState<ExperimentComparisonRow[]>([]);
  const [selectedExp, setSelectedExp] = useState<ExperimentComparisonRow | null>(null);
  const [runningSuite, setRunningSuite] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadComparison = async () => {
    try {
      const [dsRes, cmpRes] = await Promise.all([api.listDatasets(), api.compareExperiments()]);
      const list: Dataset[] = dsRes.data || [];
      setDatasets(list);
      if (!selectedDs && list.length > 0) {
        setSelectedDs((list.find((d) => d.is_active) || list[0]).id);
      }
      const cmp: ExperimentComparisonRow[] = cmpRes.data || [];
      setRows(cmp);
      if (cmp.length > 0) setSelectedExp(cmp[cmp.length - 1]);
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  useEffect(() => {
    if (datasetId) setSelectedDs(datasetId);
    loadComparison();
  }, [datasetId]);

  const handleRunAblation = async () => {
    if (!selectedDs) return;
    setRunningSuite(true);
    setError(null);
    setSuccess(null);
    try {
      await api.runAblationSuite(selectedDs, ablationAlgo);
      setSuccess('Completed 5-stage Ablation Study (Experiments A through E) on chronological test split.');
      await loadComparison();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setRunningSuite(false);
    }
  };

  const cm = selectedExp?.confusion_matrix;

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      <Panel>
        <PanelHeader
          title="Experimental Evaluation & Ablation Suite (Experiments A–E)"
          subtitle="Evaluates Original Static, Temporal-Contextual Static, Drift-Monitored, Adaptive Updating, and Complete + SHAP"
          action={
            <div className="flex items-center gap-2">
              <select
                value={ablationAlgo}
                onChange={(e) => setAblationAlgo(e.target.value)}
                className="text-xs px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white"
              >
                <option value="xgboost">XGBoost</option>
                <option value="random_forest">Random Forest</option>
                <option value="logistic_regression">Logistic Regression</option>
              </select>
              <ActionButton size="sm" onClick={handleRunAblation} disabled={runningSuite || !selectedDs}>
                {runningSuite ? 'Running Exp A–E...' : 'Run Ablation Suite (A–E)'}
              </ActionButton>
            </div>
          }
        />

        {rows.length === 0 ? (
          <EmptyState
            title="No Experimental Evaluations Recorded"
            description="Run the 5-stage Ablation Suite above or execute custom experiments in the Experiments module to compare Confusion Matrix, PR/ROC Curves, Latency, and Static vs Adaptive performance."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="py-2.5 px-4 font-semibold">Code</th>
                  <th className="py-2.5 px-4 font-semibold">Experiment</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Precision</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Recall</th>
                  <th className="py-2.5 px-4 font-semibold text-right">F1</th>
                  <th className="py-2.5 px-4 font-semibold text-right">PR-AUC</th>
                  <th className="py-2.5 px-4 font-semibold text-right">ROC-AUC</th>
                  <th className="py-2.5 px-4 font-semibold text-right">MCC</th>
                  <th className="py-2.5 px-4 font-semibold text-right">FPR</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Train (s)</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Latency (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {rows.map((r) => (
                  <tr
                    key={r.id}
                    onClick={() => setSelectedExp(r)}
                    className={`cursor-pointer hover:bg-slate-50 ${selectedExp?.id === r.id ? 'bg-sky-50/70' : ''}`}
                  >
                    <td className="py-2.5 px-4 font-mono font-semibold text-sky-700">{r.code}</td>
                    <td className="py-2.5 px-4 font-medium text-slate-900">{r.name}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.precision.toFixed(4)}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.recall.toFixed(4)}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.f1_score.toFixed(4)}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold">{r.pr_auc.toFixed(4)}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.roc_auc.toFixed(4)}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.mcc.toFixed(4)}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.fpr.toFixed(5)}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.training_time_sec}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.inference_latency_ms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {selectedExp && (
        <>
          {/* PR Curve, ROC Curve, Confusion Matrix */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Panel>
              <PanelHeader title="Precision-Recall Curve" subtitle={selectedExp.name} />
              <div className="p-4 h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={selectedExp.pr_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="recall" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="precision" stroke="#0284C7" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Panel>

            <Panel>
              <PanelHeader title="ROC Curve" subtitle={`ROC-AUC: ${selectedExp.roc_auc.toFixed(4)}`} />
              <div className="p-4 h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={selectedExp.roc_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="tpr" stroke="#16A34A" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Panel>

            <Panel>
              <PanelHeader title="Confusion Matrix" subtitle="Chronological test split counts" />
              <div className="p-5">
                {cm && (
                  <div className="grid grid-cols-2 gap-3 text-center font-mono tabular-nums">
                    <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-4">
                      <div className="text-[11px] text-emerald-700 font-sans">True Negative (TN)</div>
                      <div className="text-xl font-semibold text-emerald-900 mt-1">{cm.tn.toLocaleString()}</div>
                    </div>
                    <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
                      <div className="text-[11px] text-amber-700 font-sans">False Positive (FP)</div>
                      <div className="text-xl font-semibold text-amber-900 mt-1">{cm.fp.toLocaleString()}</div>
                    </div>
                    <div className="bg-red-50 border border-red-200 rounded-lg p-4">
                      <div className="text-[11px] text-red-700 font-sans">False Negative (FN)</div>
                      <div className="text-xl font-semibold text-red-900 mt-1">{cm.fn.toLocaleString()}</div>
                    </div>
                    <div className="bg-sky-50 border border-sky-200 rounded-lg p-4">
                      <div className="text-[11px] text-sky-700 font-sans">True Positive (TP)</div>
                      <div className="text-xl font-semibold text-sky-900 mt-1">{cm.tp.toLocaleString()}</div>
                    </div>
                  </div>
                )}
              </div>
            </Panel>
          </div>

          {/* Static vs Adaptive + Before/After Drift + Latency Comparison */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Panel>
              <PanelHeader title="Experiment Comparison (PR-AUC, F1, MCC)" subtitle="Static vs Temporal-Contextual vs Adaptive" />
              <div className="p-4 h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={rows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="code" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="pr_auc" name="PR-AUC" fill="#0284C7" />
                    <Bar dataKey="f1_score" name="F1-Score" fill="#0891B2" />
                    <Bar dataKey="mcc" name="MCC" fill="#1E293B" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>

            <Panel>
              <PanelHeader title="Before-Drift vs After-Drift Performance" subtitle={selectedExp.name} />
              <div className="p-4 h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={['precision', 'recall', 'f1_score', 'pr_auc'].map((k) => ({
                      metric: k.toUpperCase(),
                      Before: selectedExp.before_drift_metrics?.[k] ?? 0,
                      After: selectedExp.after_drift_metrics?.[k] ?? 0,
                    }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="metric" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="Before" name="Early Window" fill="#64748B" />
                    <Bar dataKey="After" name="Late / Adapted Window" fill="#16A34A" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          </div>
        </>
      )}
    </div>
  );
}
