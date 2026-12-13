import React, { useEffect, useState } from 'react';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, extractApiError } from '../services/api';
import { Dataset, DriftEventItem } from '../types';
import {
  ActionButton,
  ErrorBanner,
  MetricTile,
  Panel,
  PanelHeader,
  SemanticText,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function DriftMonitoringPage({ datasetId }: { datasetId?: number }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDs, setSelectedDs] = useState<number | undefined>(datasetId);
  const [detector, setDetector] = useState('ADWIN');
  const [windowSize, setWindowSize] = useState(500);
  const [labelsAvailable, setLabelsAvailable] = useState(true);
  const [simulateDrift, setSimulateDrift] = useState(false);

  const [statusInfo, setStatusInfo] = useState<any>(null);
  const [events, setEvents] = useState<DriftEventItem[]>([]);
  const [timeline, setTimeline] = useState<any[]>([]);
  const [selectedEvent, setSelectedEvent] = useState<DriftEventItem | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadState = async (dsId = selectedDs) => {
    try {
      const [dsRes, stRes, evRes] = await Promise.all([
        api.listDatasets(),
        api.getDriftStatus(dsId),
        api.listDriftEvents(dsId),
      ]);
      const list: Dataset[] = dsRes.data || [];
      setDatasets(list);
      if (!dsId && list.length > 0) {
        const active = list.find((d) => d.is_active) || list[0];
        setSelectedDs(active.id);
      }
      setStatusInfo(stRes.data);
      setEvents(evRes.data || []);
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  useEffect(() => {
    setSelectedDs(datasetId);
    loadState(datasetId);
  }, [datasetId]);

  const handleRunMonitor = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDs) return;
    setRunning(true);
    setError(null);
    setSuccess(null);
    try {
      const res = await api.startDriftMonitoring({
        dataset_id: selectedDs,
        detector_name: detector,
        window_size: windowSize,
        labels_available: labelsAvailable,
        simulate_concept_drift: simulateDrift,
      });
      setTimeline(res.data.timeline || []);
      setSuccess(
        `Drift analysis (${detector}) completed across ${res.data.total_windows} windows. Status: ${res.data.overall_status} (${res.data.events_detected} events).`
      );
      await loadState(selectedDs);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      {/* Status KPIs */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricTile
          label="Current Drift Status"
          value={statusInfo?.current_status || 'Stable'}
          tone={
            statusInfo?.current_status === 'Drift Detected'
              ? 'critical'
              : statusInfo?.current_status === 'Warning'
              ? 'warn'
              : 'good'
          }
        />
        <MetricTile label="Active Drift Detector" value={statusInfo?.detector_name || detector} context="River streaming engine" />
        <MetricTile label="Confirmed Concept Drift Events" value={statusInfo?.concept_drift_count ?? 0} tone="critical" />
        <MetricTile label="Data Drift / PSI Warnings" value={statusInfo?.data_drift_count ?? 0} tone="warn" />
      </div>

      {/* Drift Monitor Config */}
      <Panel>
        <PanelHeader
          title="Streaming Concept Drift & Distribution Monitor"
          subtitle="Separates unsupervised Data Drift (KS/PSI) from supervised Concept Drift (ADWIN/DDM/EDDM updated only when labels arrive)"
        />
        <form onSubmit={handleRunMonitor} className="p-5 space-y-4 text-xs">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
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
              <label className="block font-medium text-slate-700 mb-1">River Drift Algorithm</label>
              <select
                value={detector}
                onChange={(e) => setDetector(e.target.value)}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
              >
                <option value="ADWIN">ADWIN (Adaptive Windowing)</option>
                <option value="DDM">DDM (Drift Detection Method)</option>
                <option value="EDDM">EDDM (Early Drift Detection Method)</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-slate-700 mb-1">Evaluation Window Size</label>
              <input
                type="number"
                min="50"
                max="10000"
                value={windowSize}
                onChange={(e) => setWindowSize(Number(e.target.value))}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
              />
            </div>
          </div>

          <div className="flex flex-wrap gap-6 text-slate-700">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={labelsAvailable}
                onChange={(e) => setLabelsAvailable(e.target.checked)}
              />
              <span>Ground-truth labels available (enables supervised error-rate drift detection)</span>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={simulateDrift}
                onChange={(e) => setSimulateDrift(e.target.checked)}
              />
              <span>Run controlled synthetic drift stress test (explicitly labeled as simulated)</span>
            </label>
          </div>

          <ActionButton type="submit" disabled={running || !selectedDs}>
            {running ? 'Evaluating Chronological Stream...' : 'Run Concept Drift Analysis'}
          </ActionButton>
        </form>
      </Panel>

      {/* Window Timeline Chart */}
      {timeline.length > 0 && (
        <Panel>
          <PanelHeader title="Drift & Performance Across Chronological Windows" subtitle="PSI Amount shift vs PR-AUC & Recall trajectory" />
          <div className="p-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={timeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="window_index" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="pr_auc" name="Window PR-AUC" stroke="#16A34A" strokeWidth={2} />
                <Line type="monotone" dataKey="recall" name="Window Recall" stroke="#0284C7" strokeWidth={2} />
                <Line type="monotone" dataKey="psi_amount" name="PSI (Amount Drift)" stroke="#D97706" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      )}

      {/* Drift Events History + Manual Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Panel className="lg:col-span-2">
          <PanelHeader title="Recorded Drift Events" subtitle="Click any event to inspect before/after metrics" />
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="py-2.5 px-4 font-semibold">Detector</th>
                  <th className="py-2.5 px-4 font-semibold">Category</th>
                  <th className="py-2.5 px-4 font-semibold">Affected</th>
                  <th className="py-2.5 px-4 font-semibold">Status</th>
                  <th className="py-2.5 px-4 font-semibold">Detected At</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {events.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="py-10 text-center text-slate-500">
                      No drift events recorded yet.
                    </td>
                  </tr>
                ) : (
                  events.map((ev) => (
                    <tr
                      key={ev.id}
                      onClick={() => setSelectedEvent(ev)}
                      className={`cursor-pointer hover:bg-slate-50 ${selectedEvent?.id === ev.id ? 'bg-sky-50/60' : ''}`}
                    >
                      <td className="py-2.5 px-4 font-mono font-medium">{ev.detector_name}</td>
                      <td className="py-2.5 px-4">{ev.drift_category.replace('_', ' ')}</td>
                      <td className="py-2.5 px-4 font-mono">{ev.affected_metric_or_feature}</td>
                      <td className="py-2.5 px-4"><SemanticText status={ev.drift_status} /></td>
                      <td className="py-2.5 px-4 font-mono text-slate-500">{new Date(ev.detected_at).toLocaleString()}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel>
          <PanelHeader title="Drift Event Inspector" subtitle="Manual inspection & adaptation eligibility" />
          <div className="p-4 text-xs space-y-3">
            {!selectedEvent ? (
              <div className="py-10 text-center text-slate-500">Select a drift event row to inspect details.</div>
            ) : (
              <>
                <div className="font-semibold text-slate-900">{selectedEvent.detector_name} · Window {selectedEvent.window_index ?? '-'}</div>
                <p className="text-slate-600 leading-relaxed">{selectedEvent.detection_reason}</p>
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 space-y-1 font-mono">
                  <div>Labels Available: {String(selectedEvent.labels_available)}</div>
                  <div>Requires Adaptation: {String(selectedEvent.requires_adaptation)}</div>
                  {selectedEvent.metric_before?.pr_auc !== undefined && (
                    <div>Before PR-AUC: {Number(selectedEvent.metric_before.pr_auc).toFixed(4)}</div>
                  )}
                  {selectedEvent.metric_after?.pr_auc !== undefined && (
                    <div>After PR-AUC: {Number(selectedEvent.metric_after.pr_auc).toFixed(4)}</div>
                  )}
                </div>
              </>
            )}
          </div>
        </Panel>
      </div>
    </div>
  );
}
