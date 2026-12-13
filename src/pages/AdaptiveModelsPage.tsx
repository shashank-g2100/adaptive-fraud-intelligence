import React, { useEffect, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import { api, extractApiError } from '../services/api';
import { AdaptationEventItem, Dataset, ModelVersionItem } from '../types';
import {
  ActionButton,
  ErrorBanner,
  MetricTile,
  Panel,
  PanelHeader,
  SemanticText,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function AdaptiveModelsPage({ datasetId }: { datasetId?: number }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDs, setSelectedDs] = useState<number | undefined>(datasetId);
  const [versions, setVersions] = useState<ModelVersionItem[]>([]);
  const [history, setHistory] = useState<AdaptationEventItem[]>([]);

  const [strategy, setStrategy] = useState('sliding_window');
  const [windowRows, setWindowRows] = useState(10000);
  const [minLabels, setMinLabels] = useState(50);
  const [labelsAvailable, setLabelsAvailable] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      const [dsRes, mRes, hRes] = await Promise.all([
        api.listDatasets(),
        api.listModels(),
        api.getAdaptationHistory(),
      ]);
      const list: Dataset[] = dsRes.data || [];
      setDatasets(list);
      if (!selectedDs && list.length > 0) {
        setSelectedDs((list.find((d) => d.is_active) || list[0]).id);
      }
      setVersions(mRes.data || []);
      setHistory(hRes.data || []);
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  useEffect(() => {
    if (datasetId) setSelectedDs(datasetId);
    loadAll();
  }, [datasetId]);

  const activeVersion = versions.find((v) => v.is_active);
  const previousVersion = versions.find((v) => v.id === activeVersion?.parent_version_id);

  const handleTriggerAdaptation = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDs) return;
    setRunning(true);
    setError(null);
    setSuccess(null);
    try {
      const res = await api.triggerAdaptation({
        dataset_id: selectedDs,
        strategy,
        sliding_window_rows: windowRows,
        min_labelled_samples: minLabels,
        labels_available: labelsAvailable,
      });
      const evt = res.data.adaptation_event;
      setSuccess(
        res.data.deployed
          ? `Deployed adapted model ${res.data.new_version_tag} (${evt.acceptance_status}).`
          : `Adaptation evaluated (${evt.acceptance_status}): ${evt.notes}`
      );
      await loadAll();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setRunning(false);
    }
  };

  const handleRollback = async (versionId: number) => {
    setError(null);
    setSuccess(null);
    try {
      const res = await api.rollbackModel({
        target_version_id: versionId,
        reason: 'Analyst rollback from Adaptive Model Management console',
      });
      setSuccess(`Rolled back active classifier to ${res.data.active_version}.`);
      await loadAll();
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricTile label="Current Model Version" value={activeVersion?.version_tag || 'None'} tone="accent" />
        <MetricTile label="Previous Version" value={previousVersion?.version_tag || 'None'} />
        <MetricTile
          label="Active Test PR-AUC"
          value={(activeVersion?.metrics?.pr_auc ?? 0).toFixed(4)}
          tone="good"
        />
        <MetricTile label="Adaptation Events" value={history.length} />
      </div>

      {/* Adaptation Controller */}
      <Panel>
        <PanelHeader
          title="Adaptive Learning & Gated Model Updating"
          subtitle="Evaluates labelled sample sufficiency & validation PR-AUC acceptance criteria before promoting updated models"
        />
        <form onSubmit={handleTriggerAdaptation} className="p-5 space-y-4 text-xs">
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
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
              <label className="block font-medium text-slate-700 mb-1">Adaptation Strategy</label>
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value)}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
              >
                <option value="sliding_window">Sliding-Window Retraining</option>
                <option value="periodic_retraining">Periodic Full-Window Retraining</option>
                <option value="incremental_learning">Incremental Learning (River Online)</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-slate-700 mb-1">Sliding Window Rows</label>
              <input
                type="number"
                min="200"
                max="150000"
                value={windowRows}
                onChange={(e) => setWindowRows(Number(e.target.value))}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
              />
            </div>
            <div>
              <label className="block font-medium text-slate-700 mb-1">Min Labelled Samples</label>
              <input
                type="number"
                min="20"
                max="10000"
                value={minLabels}
                onChange={(e) => setMinLabels(Number(e.target.value))}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
              />
            </div>
          </div>

          <label className="flex items-center gap-2 text-slate-700">
            <input
              type="checkbox"
              checked={labelsAvailable}
              onChange={(e) => setLabelsAvailable(e.target.checked)}
            />
            <span>Confirmed ground-truth labels available (if unchecked, update safely enters pending_labels state)</span>
          </label>

          <ActionButton type="submit" disabled={running || !selectedDs}>
            {running ? 'Evaluating & Adapting Model...' : 'Execute Adaptive Model Update'}
          </ActionButton>
        </form>
      </Panel>

      {/* Adaptive Learning Timeline */}
      <Panel>
        <PanelHeader title="Adaptive Learning Timeline" subtitle="Previous vs updated performance and acceptance decisions" />
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Strategy</th>
                <th className="py-2.5 px-4 font-semibold">Previous Version</th>
                <th className="py-2.5 px-4 font-semibold">Updated Version</th>
                <th className="py-2.5 px-4 font-semibold text-right">Prev PR-AUC</th>
                <th className="py-2.5 px-4 font-semibold text-right">New PR-AUC</th>
                <th className="py-2.5 px-4 font-semibold">Acceptance</th>
                <th className="py-2.5 px-4 font-semibold">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {history.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-slate-500">
                    No adaptation events recorded yet.
                  </td>
                </tr>
              ) : (
                history.map((h) => (
                  <tr key={h.id} className="hover:bg-slate-50">
                    <td className="py-2.5 px-4 font-medium">{h.strategy.replace('_', ' ')}</td>
                    <td className="py-2.5 px-4 font-mono">{h.previous_version_tag || '-'}</td>
                    <td className="py-2.5 px-4 font-mono">{h.new_version_tag || '-'}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                      {h.previous_performance?.pr_auc !== undefined ? Number(h.previous_performance.pr_auc).toFixed(4) : '-'}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                      {h.updated_performance?.pr_auc !== undefined ? Number(h.updated_performance.pr_auc).toFixed(4) : '-'}
                    </td>
                    <td className="py-2.5 px-4"><SemanticText status={h.acceptance_status} /></td>
                    <td className="py-2.5 px-4 text-slate-600 max-w-xs truncate" title={h.notes || ''}>{h.notes || '-'}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Panel>

      {/* Version History with Rollback */}
      <Panel>
        <PanelHeader title="Model Version History & Rollback" subtitle="Restore any previous validated checkpoint" />
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Version Tag</th>
                <th className="py-2.5 px-4 font-semibold">Algorithm</th>
                <th className="py-2.5 px-4 font-semibold">Training Window</th>
                <th className="py-2.5 px-4 font-semibold text-right">PR-AUC</th>
                <th className="py-2.5 px-4 font-semibold">Created</th>
                <th className="py-2.5 px-4 font-semibold text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {versions.map((v) => (
                <tr key={v.id} className="hover:bg-slate-50">
                  <td className="py-2.5 px-4 font-mono font-medium text-slate-900">{v.version_tag}</td>
                  <td className="py-2.5 px-4">{v.algorithm}</td>
                  <td className="py-2.5 px-4 text-slate-600">{v.training_window || 'Initial Train Split'}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{(v.metrics.pr_auc ?? 0).toFixed(4)}</td>
                  <td className="py-2.5 px-4 font-mono text-slate-500">{new Date(v.created_at).toLocaleString()}</td>
                  <td className="py-2.5 px-4 text-right">
                    {v.is_active ? (
                      <SemanticText status="Accepted" />
                    ) : (
                      <button
                        onClick={() => handleRollback(v.id)}
                        className="inline-flex items-center gap-1 text-sky-600 hover:underline font-medium cursor-pointer"
                      >
                        <RotateCcw className="w-3.5 h-3.5" /> Rollback
                      </button>
                    )}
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
