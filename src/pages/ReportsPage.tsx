import React, { useEffect, useState } from 'react';
import { Download, FileText } from 'lucide-react';
import { api, extractApiError } from '../services/api';
import { ReportItem } from '../types';
import {
  ActionButton,
  ErrorBanner,
  Panel,
  PanelHeader,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function ReportsPage() {
  const [reports, setReports] = useState<ReportItem[]>([]);
  const [title, setTitle] = useState('M.Tech Research Evaluation Report — Adaptive Fraud Intelligence');
  const [reportType, setReportType] = useState('research_pdf');
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadReports = async () => {
    try {
      const res = await api.listReports();
      setReports(res.data || []);
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  useEffect(() => {
    loadReports();
  }, []);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    setGenerating(true);
    setError(null);
    setSuccess(null);
    try {
      await api.generateReport({ report_type: reportType, title });
      setSuccess('Research report generated from actual database records and experimental metrics.');
      await loadReports();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      <Panel>
        <PanelHeader
          title="Generate Downloadable Research Reports (PDF & CSV)"
          subtitle="PDF reports include dataset statistics, preprocessing, temporal features, drift & adaptation, confusion matrix, and SHAP results"
        />
        <form onSubmit={handleGenerate} className="p-5 grid grid-cols-1 md:grid-cols-4 gap-4 items-end text-xs">
          <div className="md:col-span-2">
            <label className="block font-medium text-slate-700 mb-1">Report Title</label>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1">Format</label>
            <select
              value={reportType}
              onChange={(e) => setReportType(e.target.value)}
              className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
            >
              <option value="research_pdf">Comprehensive Research PDF</option>
              <option value="experiment_csv">Experiments Benchmark CSV</option>
            </select>
          </div>
          <div>
            <ActionButton type="submit" disabled={generating} className="w-full">
              <FileText className="w-4 h-4" />
              {generating ? 'Generating...' : 'Generate Report'}
            </ActionButton>
          </div>
        </form>
      </Panel>

      <Panel>
        <PanelHeader title="Generated Reports Archive" subtitle="Download generated PDF and CSV artifacts" />
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Title</th>
                <th className="py-2.5 px-4 font-semibold">Type</th>
                <th className="py-2.5 px-4 font-semibold">Generated At</th>
                <th className="py-2.5 px-4 font-semibold text-right">Download</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {reports.length === 0 ? (
                <tr>
                  <td colSpan={4} className="py-10 text-center text-slate-500">
                    No reports generated yet.
                  </td>
                </tr>
              ) : (
                reports.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50">
                    <td className="py-2.5 px-4 font-medium text-slate-900">{r.title}</td>
                    <td className="py-2.5 px-4 font-mono">{r.report_type}</td>
                    <td className="py-2.5 px-4 font-mono text-slate-500">{new Date(r.created_at).toLocaleString()}</td>
                    <td className="py-2.5 px-4 text-right">
                      <a
                        href={api.getReportDownloadUrl(r.id)}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-sky-600 hover:underline font-medium"
                      >
                        <Download className="w-3.5 h-3.5" /> Download
                      </a>
                    </td>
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
