import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Search } from 'lucide-react';
import { api, extractApiError } from '../services/api';
import { ModelVersionItem, TransactionRow } from '../types';
import {
  ActionButton,
  EmptyState,
  ErrorBanner,
  Panel,
  PanelHeader,
  SemanticText,
  SkeletonTable,
} from '../components/ui/Primitives';

export default function TransactionAnalysisPage({
  datasetId,
  timeRange,
}: {
  datasetId?: number;
  timeRange: { start?: number; end?: number };
}) {
  const [rows, setRows] = useState<TransactionRow[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [models, setModels] = useState<ModelVersionItem[]>([]);
  const [search, setSearch] = useState('');
  const [predFilter, setPredFilter] = useState<string>('');
  const [riskFilter, setRiskFilter] = useState<string>('');
  const [minAmount, setMinAmount] = useState<string>('');
  const [maxAmount, setMaxAmount] = useState<string>('');
  const [modelVersionId, setModelVersionId] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async (targetPage = page) => {
    setLoading(true);
    setError(null);
    try {
      const [txRes, mRes] = await Promise.all([
        api.listTransactions({
          dataset_id: datasetId,
          predicted_class: predFilter === '' ? undefined : Number(predFilter),
          risk_level: riskFilter || undefined,
          min_amount: minAmount ? Number(minAmount) : undefined,
          max_amount: maxAmount ? Number(maxAmount) : undefined,
          time_start: timeRange.start,
          time_end: timeRange.end,
          model_version_id: modelVersionId ? Number(modelVersionId) : undefined,
          search: search.trim() || undefined,
          page: targetPage,
          page_size: 25,
        }),
        api.listModels(),
      ]);
      setRows(txRes.data.items || []);
      setTotal(txRes.data.total || 0);
      setModels(mRes.data || []);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(1);
    setPage(1);
  }, [datasetId, predFilter, riskFilter, modelVersionId, timeRange.start, timeRange.end]);

  const applySearch = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    load(1);
  };

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}

      <Panel>
        <PanelHeader
          title="Transaction Investigation Filters"
          subtitle="Filter by predicted class, risk level, amount range, time range, or model version"
        />
        <form onSubmit={applySearch} className="p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3 items-end text-xs">
          <div>
            <label className="block font-medium text-slate-600 mb-1">Transaction ID</label>
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
              <input
                type="text"
                placeholder="TX-..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                className="w-full pl-8 pr-2.5 py-2 border border-slate-300 rounded-lg"
              />
            </div>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Classification</label>
            <select
              value={predFilter}
              onChange={(e) => setPredFilter(e.target.value)}
              className="w-full px-2.5 py-2 border border-slate-300 rounded-lg bg-white"
            >
              <option value="">All Transactions</option>
              <option value="1">Fraudulent (1)</option>
              <option value="0">Legitimate (0)</option>
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Risk Level</label>
            <select
              value={riskFilter}
              onChange={(e) => setRiskFilter(e.target.value)}
              className="w-full px-2.5 py-2 border border-slate-300 rounded-lg bg-white"
            >
              <option value="">All Levels</option>
              <option value="Critical">Critical Risk</option>
              <option value="High">High Risk</option>
              <option value="Medium">Medium Risk</option>
              <option value="Low">Low Risk</option>
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Amount Range</label>
            <div className="flex items-center gap-1.5">
              <input
                type="number"
                placeholder="Min"
                value={minAmount}
                onChange={(e) => setMinAmount(e.target.value)}
                className="w-1/2 px-2 py-2 border border-slate-300 rounded-lg font-mono"
              />
              <input
                type="number"
                placeholder="Max"
                value={maxAmount}
                onChange={(e) => setMaxAmount(e.target.value)}
                className="w-1/2 px-2 py-2 border border-slate-300 rounded-lg font-mono"
              />
            </div>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Model Version</label>
            <select
              value={modelVersionId}
              onChange={(e) => setModelVersionId(e.target.value)}
              className="w-full px-2.5 py-2 border border-slate-300 rounded-lg bg-white"
            >
              <option value="">Active Model</option>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.version_tag}
                </option>
              ))}
            </select>
          </div>

          <div>
            <ActionButton type="submit" size="sm" className="w-full h-[34px]">
              Apply Filters
            </ActionButton>
          </div>
        </form>
      </Panel>

      <Panel>
        <PanelHeader
          title="Transaction Ledger"
          subtitle={`${total.toLocaleString()} indexed transactions matching filters`}
        />
        {loading ? (
          <SkeletonTable rows={8} />
        ) : rows.length === 0 ? (
          <EmptyState
            title="No Matching Transactions"
            description="Upload a dataset in Dataset Management or adjust your search and risk filters."
          />
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <th className="py-2.5 px-4 font-semibold">Transaction ID</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Time (s)</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Amount</th>
                    <th className="py-2.5 px-4 font-semibold">Actual Label</th>
                    <th className="py-2.5 px-4 font-semibold">Predicted</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Fraud Prob</th>
                    <th className="py-2.5 px-4 font-semibold">Risk Level</th>
                    <th className="py-2.5 px-4 font-semibold">Model Version</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Latency</th>
                    <th className="py-2.5 px-4 font-semibold">Investigation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {rows.map((r) => (
                    <tr key={r.id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-4 font-mono">
                        <Link to={`/transactions/${r.id}`} className="text-sky-600 hover:underline font-medium">
                          {r.tx_external_id}
                        </Link>
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.time_seconds.toFixed(1)}</td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums">{r.amount.toFixed(2)}</td>
                      <td className="py-2.5 px-4">
                        {r.actual_class === null ? (
                          <span className="text-slate-400">Unavailable</span>
                        ) : (
                          <SemanticText status={r.actual_class === 1 ? 'Fraudulent' : 'Legitimate'} />
                        )}
                      </td>
                      <td className="py-2.5 px-4">
                        {r.predicted_class === null ? (
                          <span className="text-slate-400">Pending</span>
                        ) : (
                          <SemanticText status={r.predicted_class === 1 ? 'Fraudulent' : 'Legitimate'} />
                        )}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                        {r.fraud_probability !== null ? `${(r.fraud_probability * 100).toFixed(2)}%` : '-'}
                      </td>
                      <td className="py-2.5 px-4">
                        {r.risk_level ? <SemanticText status={r.risk_level} /> : <span className="text-slate-400">-</span>}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-slate-600">{r.model_version || '-'}</td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                        {r.prediction_latency_ms !== null ? `${r.prediction_latency_ms} ms` : '-'}
                      </td>
                      <td className="py-2.5 px-4">
                        <SemanticText status={r.investigation_status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="px-4 py-3 border-t border-slate-200 flex items-center justify-between text-xs text-slate-600">
              <span>
                Page {page} of {Math.max(1, Math.ceil(total / 25))}
              </span>
              <div className="flex items-center gap-2">
                <ActionButton
                  variant="secondary"
                  size="sm"
                  disabled={page <= 1}
                  onClick={() => {
                    const p = page - 1;
                    setPage(p);
                    load(p);
                  }}
                >
                  Previous
                </ActionButton>
                <ActionButton
                  variant="secondary"
                  size="sm"
                  disabled={page * 25 >= total}
                  onClick={() => {
                    const p = page + 1;
                    setPage(p);
                    load(p);
                  }}
                >
                  Next
                </ActionButton>
              </div>
            </div>
          </>
        )}
      </Panel>
    </div>
  );
}
