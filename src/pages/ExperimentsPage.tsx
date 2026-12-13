import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { api, extractApiError } from '../services/api';
import { Dataset } from '../types';
import {
  ActionButton,
  ErrorBanner,
  Panel,
  PanelHeader,
  SemanticText,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function ExperimentsPage({ datasetId }: { datasetId?: number }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDs, setSelectedDs] = useState<number | undefined>(datasetId);
  const [experiments, setExperiments] = useState<any[]>([]);

  const [name, setName] = useState('Custom Fraud Experiment');
  const [code, setCode] = useState('Custom');
  const [algorithm, setAlgorithm] = useState('xgboost');
  const [featureMode, setFeatureMode] = useState('temporal_contextual');
  const [imbalance, setImbalance] = useState('class_weighted');
  const [detector, setDetector] = useState('ADWIN');
  const [adaptation, setAdaptation] = useState('sliding_window');

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      const [dsRes, exRes] = await Promise.all([api.listDatasets(), api.listExperiments(datasetId)]);
      const list: Dataset[] = dsRes.data || [];
      setDatasets(list);
      if (!selectedDs && list.length > 0) {
        setSelectedDs((list.find((d) => d.is_active) || list[0]).id);
      }
      setExperiments(exRes.data || []);
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  useEffect(() => {
    if (datasetId) setSelectedDs(datasetId);
    loadAll();
  }, [datasetId]);

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDs) return;
    setRunning(true);
    setError(null);
    setSuccess(null);
    try {
      await api.runExperiment({
        dataset_id: selectedDs,
        name,
        experiment_code: code,
        algorithm,
        feature_mode: featureMode,
        imbalance_strategy: imbalance,
        drift_detector: detector,
        adaptation_strategy: adaptation,
      });
      setSuccess(`Experiment "${name}" executed and persisted to PostgreSQL.`);
      await loadAll();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setRunning(false);
    }
  };

  const handleExportCsv = async () => {
    try {
      const res = await api.generateReport({ report_type: 'experiment_csv' });
      window.open(api.getReportDownloadUrl(res.data.id), '_blank', 'noopener');
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      <Panel>
        <PanelHeader
          title="Configure & Execute Research Experiment"
          subtitle="Persists configuration, model version, drift sensitivity, and test metrics in PostgreSQL"
        />
        <form onSubmit={handleRun} className="p-5 space-y-4 text-xs">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
              <label className="block font-medium text-slate-700 mb-1">Experiment Name</label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm"
              />
            </div>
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
              <label className="block font-medium text-slate-700 mb-1">Experiment Tag</label>
              <select
                value={code}
                onChange={(e) => setCode(e.target.value)}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
              >
                <option value="Exp-A">Exp-A (Original + Static)</option>
                <option value="Exp-B">Exp-B (Temporal + Static)</option>
                <option value="Exp-C">Exp-C (Temporal + Drift)</option>
                <option value="Exp-D">Exp-D (Temporal + Drift + Adaptive)</option>
                <option value="Exp-E">Exp-E (Complete + SHAP)</option>
                <option value="Custom">Custom</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
            <div>
              <label className="block font-medium text-slate-700 mb-1">Algorithm</label>
              <select value={algorithm} onChange={(e) => setAlgorithm(e.target.value)} className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm">
                <option value="xgboost">XGBoost</option>
                <option value="random_forest">Random Forest</option>
                <option value="logistic_regression">Logistic Regression</option>
                <option value="lightgbm">LightGBM</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-slate-700 mb-1">Features</label>
              <select value={featureMode} onChange={(e) => setFeatureMode(e.target.value)} className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm">
                <option value="temporal_contextual">Temporal-Contextual</option>
                <option value="original">Original PCA Only</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-slate-700 mb-1">Imbalance Strategy</label>
              <select value={imbalance} onChange={(e) => setImbalance(e.target.value)} className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm">
                <option value="class_weighted">Class-Weighted</option>
                <option value="original">Original</option>
                <option value="random_undersampling">Random Undersampling</option>
                <option value="smote">SMOTE</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-slate-700 mb-1">Drift + Adaptation</label>
              <div className="flex gap-1.5">
                <select value={detector} onChange={(e) => setDetector(e.target.value)} className="w-1/2 px-2 py-2 border border-slate-300 rounded-lg bg-white">
                  <option value="ADWIN">ADWIN</option>
                  <option value="DDM">DDM</option>
                  <option value="EDDM">EDDM</option>
                </select>
                <select value={adaptation} onChange={(e) => setAdaptation(e.target.value)} className="w-1/2 px-2 py-2 border border-slate-300 rounded-lg bg-white">
                  <option value="sliding_window">Sliding</option>
                  <option value="periodic_retraining">Periodic</option>
                  <option value="incremental_learning">Incremental</option>
                  <option value="none">Static</option>
                </select>
              </div>
            </div>
          </div>

          <ActionButton type="submit" disabled={running || !selectedDs}>
            {running ? 'Running Experiment Pipeline...' : 'Execute Experiment'}
          </ActionButton>
        </form>
      </Panel>

      {/* Experiment History */}
      <Panel>
        <PanelHeader
          title="Experiment History"
          subtitle="All executed benchmark runs stored in PostgreSQL"
          action={
            <ActionButton variant="secondary" size="sm" onClick={handleExportCsv}>
              <Download className="w-3.5 h-3.5" /> Export CSV
            </ActionButton>
          }
        />
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Code</th>
                <th className="py-2.5 px-4 font-semibold">Name</th>
                <th className="py-2.5 px-4 font-semibold">Model</th>
                <th className="py-2.5 px-4 font-semibold">Features</th>
                <th className="py-2.5 px-4 font-semibold text-right">PR-AUC</th>
                <th className="py-2.5 px-4 font-semibold text-right">F1</th>
                <th className="py-2.5 px-4 font-semibold text-right">MCC</th>
                <th className="py-2.5 px-4 font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {experiments.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-10 text-center text-slate-500">
                    No experiments executed yet.
                  </td>
                </tr>
              ) : (
                experiments.map(({ experiment: e, result: r }) => (
                  <tr key={e.id} className="hover:bg-slate-50">
                    <td className="py-2.5 px-4 font-mono font-semibold text-sky-700">{e.experiment_code}</td>
                    <td className="py-2.5 px-4 font-medium text-slate-900">{e.name}</td>
                    <td className="py-2.5 px-4">{e.algorithm}</td>
                    <td className="py-2.5 px-4">{e.feature_mode}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r ? r.pr_auc.toFixed(4) : '-'}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r ? r.f1_score.toFixed(4) : '-'}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r ? r.mcc.toFixed(4) : '-'}</td>
                    <td className="py-2.5 px-4"><SemanticText status={e.status} /></td>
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
