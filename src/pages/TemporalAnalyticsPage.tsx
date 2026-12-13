import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Download } from 'lucide-react';
import { api, extractApiError } from '../services/api';
import { Dataset } from '../types';
import {
  ActionButton,
  ErrorBanner,
  Panel,
  PanelHeader,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function TemporalAnalyticsPage({ datasetId }: { datasetId?: number }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDs, setSelectedDs] = useState<number | undefined>(datasetId);

  const [scalerType, setScalerType] = useState('robust');
  const [winSizes, setWinSizes] = useState('10,50,200');
  const [timeWins, setTimeWins] = useState('300,3600');
  const [runBenchmark, setRunBenchmark] = useState(true);

  const [prepResult, setPrepResult] = useState<any>(null);
  const [feResult, setFeResult] = useState<any>(null);
  const [imbResult, setImbResult] = useState<any[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  useEffect(() => {
    const init = async () => {
      try {
        const dsRes = await api.listDatasets();
        const list: Dataset[] = dsRes.data || [];
        setDatasets(list);
        const active = list.find((d) => d.id === datasetId) || list.find((d) => d.is_active) || list[0];
        if (active) {
          setSelectedDs(active.id);
          const [pRes, fRes] = await Promise.all([
            api.getPreprocessingStatus(active.id),
            api.getFeatureImportance(active.id),
          ]);
          if (pRes.data.summary && Object.keys(pRes.data.summary).length) setPrepResult(pRes.data);
          if (fRes.data.importance?.length) setFeResult(fRes.data);
        }
      } catch (err) {
        setError(extractApiError(err));
      }
    };
    init();
  }, [datasetId]);

  const handlePreprocess = async () => {
    if (!selectedDs) return;
    setBusy('prep');
    setError(null);
    setSuccess(null);
    try {
      const res = await api.runPreprocessing({
        dataset_id: selectedDs,
        train_ratio: 0.70,
        val_ratio: 0.15,
        test_ratio: 0.15,
        scaler_type: scalerType,
        remove_duplicates: true,
        impute_strategy: 'median',
      });
      setPrepResult(res.data);
      setSuccess('Chronological 70/15/15 preprocessing completed with zero data leakage.');
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(null);
    }
  };

  const handleGenerateFeatures = async () => {
    if (!selectedDs) return;
    setBusy('fe');
    setError(null);
    setSuccess(null);
    try {
      const wArr = winSizes.split(',').map((s) => Number(s.trim())).filter((n) => n > 0);
      const tArr = timeWins.split(',').map((s) => Number(s.trim())).filter((n) => n > 0);
      const res = await api.generateFeatures({
        dataset_id: selectedDs,
        window_sizes: wArr.length ? wArr : [10, 50, 200],
        time_windows_seconds: tArr.length ? tArr : [300, 3600],
        run_comparison_benchmark: runBenchmark,
      });
      setFeResult(res.data);
      setSuccess(`Generated ${res.data.engineered_count} strictly causal temporal-contextual features.`);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(null);
    }
  };

  const handleImbalanceBenchmark = async () => {
    if (!selectedDs) return;
    setBusy('imb');
    setError(null);
    try {
      const res = await api.runImbalanceBenchmark({
        dataset_id: selectedDs,
        algorithm: 'logistic_regression',
        feature_mode: 'temporal_contextual',
      });
      setImbResult(res.data.results || []);
      setSuccess('Completed class imbalance strategy comparison (training-only resampling).');
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(null);
    }
  };

  const beforeAfterData = feResult?.comparison?.before_feature_engineering
    ? ['precision', 'recall', 'f1_score', 'pr_auc', 'mcc'].map((k) => ({
        metric: k.toUpperCase(),
        Before: feResult.comparison.before_feature_engineering[k],
        After: feResult.comparison.after_feature_engineering[k],
      }))
    : [];

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      {/* Preprocessing + Temporal Feature Config */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel>
          <PanelHeader
            title="1. Leakage-Free Chronological Preprocessing"
            subtitle="Sorts strictly by Time, splits 70/15/15, fits scaler on Train only"
            action={
              selectedDs && prepResult?.processed_available && (
                <a
                  href={api.getProcessedDownloadUrl(selectedDs)}
                  className="inline-flex items-center gap-1 text-xs font-medium text-sky-600 hover:underline"
                >
                  <Download className="w-3.5 h-3.5" /> Download Processed CSV
                </a>
              )
            }
          />
          <div className="p-5 space-y-4 text-xs">
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Dataset</label>
                <select
                  value={selectedDs ?? ''}
                  onChange={(e) => setSelectedDs(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>{d.name}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Scaler (Fit on Train)</label>
                <select
                  value={scalerType}
                  onChange={(e) => setScalerType(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
                >
                  <option value="robust">RobustScaler (Outlier Resilient)</option>
                  <option value="standard">StandardScaler</option>
                  <option value="minmax">MinMaxScaler</option>
                </select>
              </div>
            </div>
            <ActionButton onClick={handlePreprocess} disabled={busy !== null || !selectedDs}>
              {busy === 'prep' ? 'Running Preprocessing...' : 'Run Chronological Preprocessing'}
            </ActionButton>

            {prepResult?.summary?.splits && (
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 grid grid-cols-3 gap-2 font-mono tabular-nums">
                {(['train', 'val', 'test'] as const).map((sp) => (
                  <div key={sp}>
                    <div className="font-semibold uppercase text-slate-600">{sp}</div>
                    <div>Rows: {prepResult.summary.splits[sp].rows.toLocaleString()}</div>
                    <div className="text-red-700">Fraud: {prepResult.summary.splits[sp].fraud}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title="2. Causal Temporal-Contextual Feature Engine"
            subtitle="Uses shifted historical rolling windows (.shift(1)) with zero future leakage"
          />
          <div className="p-5 space-y-4 text-xs">
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Rolling Count Windows</label>
                <input
                  type="text"
                  value={winSizes}
                  onChange={(e) => setWinSizes(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Time Windows (seconds)</label>
                <input
                  type="text"
                  value={timeWins}
                  onChange={(e) => setTimeWins(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
            </div>
            <label className="flex items-center gap-2 text-slate-700">
              <input
                type="checkbox"
                checked={runBenchmark}
                onChange={(e) => setRunBenchmark(e.target.checked)}
              />
              <span>Run Before vs After Feature Engineering benchmark (Random Forest)</span>
            </label>
            <ActionButton onClick={handleGenerateFeatures} disabled={busy !== null || !selectedDs}>
              {busy === 'fe' ? 'Engineering Causal Features...' : 'Generate Temporal-Contextual Features'}
            </ActionButton>
          </div>
        </Panel>
      </div>

      {/* Feature Importance + Before/After Comparison */}
      {feResult && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Panel>
            <PanelHeader
              title="Feature Importance Ranking (Train Split)"
              subtitle={`${feResult.engineered_features?.length || 0} temporal-contextual features engineered`}
            />
            <div className="p-4 h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={(feResult.importance || []).slice(0, 12)} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={135} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="importance" name="Importance" fill="#0284C7" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Panel>

          <Panel>
            <PanelHeader
              title="Performance Before vs After Feature Engineering"
              subtitle="Experimental verification of temporal-contextual lift"
            />
            <div className="p-4 h-72">
              {beforeAfterData.length === 0 ? (
                <div className="h-full flex items-center justify-center text-xs text-slate-500">
                  Enable the comparison benchmark checkbox above to compare Before vs After metrics.
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={beforeAfterData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="metric" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Before" name="Original Features" fill="#64748B" />
                    <Bar dataKey="After" name="Temporal-Contextual" fill="#0891B2" />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </Panel>
        </div>
      )}

      {/* Class Imbalance Comparison */}
      <Panel>
        <PanelHeader
          title="3. Class Imbalance Strategy Comparison (Training-Only Resampling)"
          subtitle="Evaluates Original, Class-Weighted, Random Undersampling, SMOTE, and SMOTE-ENN on untouched test data"
          action={
            <ActionButton variant="secondary" size="sm" onClick={handleImbalanceBenchmark} disabled={busy !== null || !selectedDs}>
              {busy === 'imb' ? 'Benchmarking Strategies...' : 'Run Imbalance Benchmark'}
            </ActionButton>
          }
        />
        <div className="p-4">
          {imbResult.length === 0 ? (
            <div className="py-10 text-center text-xs text-slate-500">
              Click "Run Imbalance Benchmark" to empirically compare resampling strategies on Precision, Recall, F1, PR-AUC, MCC, and FPR.
            </div>
          ) : (
            <div className="space-y-4">
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={imbResult.filter((r) => !r.error)}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="strategy" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="precision" name="Precision" fill="#0284C7" />
                    <Bar dataKey="recall" name="Recall" fill="#0891B2" />
                    <Bar dataKey="f1_score" name="F1" fill="#1E293B" />
                    <Bar dataKey="pr_auc" name="PR-AUC" fill="#16A34A" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}
