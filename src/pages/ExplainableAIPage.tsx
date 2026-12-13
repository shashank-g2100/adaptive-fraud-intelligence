import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { api, extractApiError } from '../services/api';
import { TransactionRow } from '../types';
import {
  ActionButton,
  ErrorBanner,
  Panel,
  PanelHeader,
  SkeletonTable,
} from '../components/ui/Primitives';

export default function ExplainableAIPage({ datasetId }: { datasetId?: number }) {
  const [globalShap, setGlobalShap] = useState<any>(null);
  const [transactions, setTransactions] = useState<TransactionRow[]>([]);
  const [selectedTxId, setSelectedTxId] = useState<number | undefined>();
  const [localShap, setLocalShap] = useState<any>(null);
  const [loadingGlobal, setLoadingGlobal] = useState(true);
  const [loadingLocal, setLoadingLocal] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      setLoadingGlobal(true);
      setError(null);
      try {
        const [gRes, tRes] = await Promise.all([
          api.getGlobalShap({ dataset_id: datasetId }),
          api.listTransactions({ dataset_id: datasetId, page: 1, page_size: 40 }),
        ]);
        setGlobalShap(gRes.data);
        const txs: TransactionRow[] = tRes.data.items || [];
        setTransactions(txs);
        if (txs.length > 0) {
          const preferred = txs.find((t) => t.predicted_class === 1 || t.actual_class === 1) || txs[0];
          setSelectedTxId(preferred.id);
        }
      } catch (err) {
        setError(extractApiError(err));
      } finally {
        setLoadingGlobal(false);
      }
    };
    load();
  }, [datasetId]);

  const computeLocal = async (txId = selectedTxId) => {
    if (!txId) return;
    setLoadingLocal(true);
    setError(null);
    try {
      const res = await api.explainTransactionShap({ transaction_id: txId });
      setLocalShap(res.data);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoadingLocal(false);
    }
  };

  useEffect(() => {
    if (selectedTxId && globalShap?.available) {
      computeLocal(selectedTxId);
    }
  }, [selectedTxId, globalShap?.available]);

  const beeswarmNumeric = (globalShap?.beeswarm_points || []).map((pt: any) => {
    const idx = (globalShap?.global_importance || []).findIndex((g: any) => g.feature === pt.feature);
    return { ...pt, feature_rank: idx >= 0 ? 10 - idx : 0 };
  });

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}

      <div className="bg-slate-900 text-slate-200 rounded-xl px-4 py-3 text-xs">
        <span className="font-semibold text-cyan-300">Explainability Method Note: </span>
        SHAP values quantify additive mathematical feature contributions toward the active classifier's fraud score. They aid analyst triage and do not constitute standalone proof of fraud.
      </div>

      {/* Global SHAP */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel>
          <PanelHeader
            title="Global SHAP Feature Importance"
            subtitle={globalShap?.available ? `${globalShap.explainer_type} · Model ${globalShap.model_version}` : 'Requires active model'}
          />
          <div className="p-4 h-80">
            {loadingGlobal ? (
              <SkeletonTable rows={6} />
            ) : !globalShap?.available ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                {globalShap?.message || 'Train and activate a model in Fraud Detection first.'}
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={globalShap.global_importance.slice(0, 12)} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={130} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#0284C7" />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title="SHAP Summary Distribution (Beeswarm Sample)"
            subtitle="Direction & magnitude across top features (Red = higher feature value)"
          />
          <div className="p-4 h-80">
            {loadingGlobal ? (
              <SkeletonTable rows={6} />
            ) : !globalShap?.available ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                Train an active model to inspect SHAP beeswarm distributions.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis type="number" dataKey="shap_value" name="SHAP Value" tick={{ fontSize: 11 }} />
                  <YAxis type="number" dataKey="feature_rank" name="Feature Rank" tick={{ fontSize: 11 }} />
                  <ZAxis range={[25, 25]} />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                  <Scatter data={beeswarmNumeric} name="SHAP Samples">
                    {beeswarmNumeric.map((entry: any, idx: number) => (
                      <Cell key={idx} fill={entry.normalized_value > 0.6 ? '#DC2626' : '#0284C7'} fillOpacity={0.75} />
                    ))}
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
            )}
          </div>
        </Panel>
      </div>

      {/* Local Transaction Explainability */}
      <Panel>
        <PanelHeader
          title="Local Transaction SHAP Waterfall & Force Attribution"
          subtitle="Select a transaction to compute real per-instance SHAP attributions"
          action={
            <div className="flex items-center gap-2">
              <select
                value={selectedTxId ?? ''}
                onChange={(e) => setSelectedTxId(Number(e.target.value))}
                className="text-xs px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white"
              >
                {transactions.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.tx_external_id} (Amt: {t.amount.toFixed(2)})
                  </option>
                ))}
              </select>
              <ActionButton size="sm" onClick={() => computeLocal(selectedTxId)} disabled={loadingLocal || !selectedTxId}>
                {loadingLocal ? 'Computing SHAP...' : 'Explain Transaction'}
              </ActionButton>
            </div>
          }
        />
        <div className="p-5">
          {!localShap ? (
            <div className="py-10 text-center text-xs text-slate-500">
              Select a transaction and click Explain Transaction to generate SHAP attributions.
            </div>
          ) : (
            <div className="space-y-5">
              <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 text-xs space-y-1.5">
                <div className="font-semibold text-slate-900">
                  {localShap.tx_external_id} · Fraud Probability: {(localShap.fraud_probability * 100).toFixed(2)}% · Base Value: {localShap.base_value}
                </div>
                <p className="text-slate-700 leading-relaxed">{localShap.explanation_summary}</p>
              </div>

              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={localShap.top_contributions} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={140} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Bar dataKey="shap_value" name="SHAP Impact">
                      {localShap.top_contributions.map((c: any) => (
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
  );
}
