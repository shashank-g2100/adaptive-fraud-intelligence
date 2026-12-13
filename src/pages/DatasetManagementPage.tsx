import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Check, Download, Trash2, Upload } from 'lucide-react';
import { api, extractApiError, isBackendConfigured } from '../services/api';
import { Dataset } from '../types';
import {
  ActionButton,
  EmptyState,
  ErrorBanner,
  MetricTile,
  Panel,
  PanelHeader,
  SemanticText,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function DatasetManagementPage({ onActiveDatasetChanged }: { onActiveDatasetChanged?: () => void }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selected, setSelected] = useState<Dataset | null>(null);
  const [preview, setPreview] = useState<{ columns: string[]; rows: any[] } | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [datasetName, setDatasetName] = useState('');
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadDatasets = async () => {
    setError(null);
    try {
      const res = await api.listDatasets();
      const list: Dataset[] = res.data || [];
      setDatasets(list);
      const active = list.find((d) => d.is_active) || list[0] || null;
      setSelected(active);
      if (active) {
        const pv = await api.previewDataset(active.id, 15);
        setPreview(pv.data);
      } else {
        setPreview(null);
      }
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  useEffect(() => {
    loadDatasets();
  }, []);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError(null);
    setSuccess(null);
    try {
      const fd = new FormData();
      fd.append('file', file);
      if (datasetName.trim()) fd.append('name', datasetName.trim());
      fd.append('activate', 'true');
      const res = await api.uploadDataset(fd);
      setSuccess(`Dataset "${res.data.name}" validated and uploaded (${res.data.row_count.toLocaleString()} rows).`);
      setFile(null);
      setDatasetName('');
      await loadDatasets();
      onActiveDatasetChanged?.();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setUploading(false);
    }
  };

  const handleSelectDataset = async (ds: Dataset) => {
    setSelected(ds);
    try {
      const pv = await api.previewDataset(ds.id, 15);
      setPreview(pv.data);
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  const handleActivate = async (id: number) => {
    try {
      await api.activateDataset(id);
      setSuccess('Active experiment dataset updated.');
      await loadDatasets();
      onActiveDatasetChanged?.();
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  const handleDelete = async (id: number) => {
    try {
      await api.deleteDataset(id);
      setSuccess('Dataset deleted.');
      await loadDatasets();
      onActiveDatasetChanged?.();
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  const stats = selected?.statistics;

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      {/* Upload + Template */}
      <Panel>
        <PanelHeader
          title="Upload Credit Card Transaction Dataset (CSV)"
          subtitle="Supports the European Credit Card Fraud Detection schema (Time, V1–V28, Amount, Class) and optional customer_id"
          action={
            isBackendConfigured() ? (
              <a
                href={api.getTemplateDownloadUrl()}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-sky-600 hover:underline"
              >
                <Download className="w-3.5 h-3.5" />
                Download Sample CSV Template
              </a>
            ) : (
              <span className="text-xs text-slate-400">Configure backend URL in Settings to download template</span>
            )
          }
        />
        <form onSubmit={handleUpload} className="p-5 grid grid-cols-1 md:grid-cols-4 gap-4 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1.5">Dataset Label</label>
            <input
              type="text"
              placeholder="e.g. European Credit Card 2013"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-sky-500"
            />
          </div>
          <div className="md:col-span-2">
            <label className="block text-xs font-medium text-slate-700 mb-1.5">CSV File</label>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="w-full text-sm text-slate-600 file:mr-3 file:py-2 file:px-3 file:rounded-lg file:border-0 file:text-xs file:font-medium file:bg-slate-100 file:text-slate-700 hover:file:bg-slate-200"
            />
          </div>
          <div>
            <ActionButton type="submit" disabled={!file || uploading} className="w-full">
              <Upload className="w-4 h-4" />
              {uploading ? 'Validating & Uploading...' : 'Upload & Validate'}
            </ActionButton>
          </div>
        </form>
      </Panel>

      {/* Saved Datasets List */}
      <Panel>
        <PanelHeader title="Registered Datasets" subtitle="Select a dataset to inspect statistics or activate for experiments" />
        {datasets.length === 0 ? (
          <EmptyState
            title="No Datasets Uploaded"
            description="Upload creditcard.csv (284,807 rows) or download and upload the sample template above to inspect class distribution, missing values, duplicates, and feature correlations."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="py-2.5 px-4 font-semibold">Name</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Rows</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Fraud Cases</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Fraud %</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Missing</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Duplicates</th>
                  <th className="py-2.5 px-4 font-semibold">Status</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {datasets.map((ds) => (
                  <tr
                    key={ds.id}
                    onClick={() => handleSelectDataset(ds)}
                    className={`cursor-pointer hover:bg-slate-50 ${selected?.id === ds.id ? 'bg-sky-50/60' : ''}`}
                  >
                    <td className="py-2.5 px-4 font-medium text-slate-900">
                      {ds.name} <span className="text-slate-400 font-normal">· {ds.filename}</span>
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{ds.row_count.toLocaleString()}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-red-700">{ds.fraud_count.toLocaleString()}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{ds.fraud_percentage.toFixed(4)}%</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{ds.missing_values_count}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{ds.duplicate_rows_count}</td>
                    <td className="py-2.5 px-4">
                      <SemanticText status={ds.is_active ? 'Completed' : ds.preprocessing_status} />
                    </td>
                    <td className="py-2.5 px-4 text-right space-x-2" onClick={(e) => e.stopPropagation()}>
                      {!ds.is_active && (
                        <button
                          onClick={() => handleActivate(ds.id)}
                          className="inline-flex items-center gap-1 text-sky-600 hover:underline font-medium cursor-pointer"
                        >
                          <Check className="w-3.5 h-3.5" /> Activate
                        </button>
                      )}
                      <button
                        onClick={() => handleDelete(ds.id)}
                        className="inline-flex items-center gap-1 text-red-600 hover:underline font-medium cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" /> Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* Selected Dataset Analytics */}
      {selected && stats && (
        <>
          <div className="bg-slate-900 text-slate-200 rounded-xl px-4 py-3 text-xs">
            <span className="font-semibold text-cyan-300">Dataset Identity Notice: </span>
            {stats.identity_notice}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            <MetricTile label="Total Records" value={stats.row_count.toLocaleString()} />
            <MetricTile label="Legitimate (0)" value={stats.legit_count.toLocaleString()} tone="good" />
            <MetricTile label="Fraud (1)" value={stats.fraud_count.toLocaleString()} tone="critical" />
            <MetricTile label="Imbalance Ratio" value={`${stats.imbalance_ratio}:1`} tone="warn" />
            <MetricTile label="Mean Amount" value={stats.amount_stats.mean.toFixed(2)} />
            <MetricTile label="Duration (Hours)" value={stats.time_stats.duration_hours.toFixed(1)} />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Panel>
              <PanelHeader title="Transaction Amount Distribution" subtitle={`IQR Outliers: ${stats.amount_stats.iqr_outlier_count.toLocaleString()}`} />
              <div className="p-4 h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stats.amount_histogram}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="bin_label" tick={{ fontSize: 10 }} angle={-20} textAnchor="end" height={45} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#0284C7" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>

            <Panel>
              <PanelHeader title="Top Feature Correlations with Fraud Class" subtitle="Absolute Pearson correlation on raw features" />
              <div className="p-4 h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stats.top_class_correlations} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis type="number" domain={[-1, 1]} tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={65} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="correlation" fill="#0891B2" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          </div>

          {preview && (
            <Panel>
              <PanelHeader title="Dataset Record Preview" subtitle={`First ${preview.rows.length} raw records`} />
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      {preview.columns.slice(0, 12).map((c) => (
                        <th key={c} className="py-2 px-3 font-semibold">{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {preview.rows.map((r, i) => (
                      <tr key={i} className="hover:bg-slate-50">
                        {preview.columns.slice(0, 12).map((c) => (
                          <td key={c} className="py-2 px-3">{Number(r[c]).toFixed(c === 'Class' ? 0 : 3)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}
        </>
      )}
    </div>
  );
}
