import React, { useEffect, useState } from 'react';
import { api, extractApiError } from '../services/api';
import { Dataset, ModelVersionItem } from '../types';
import {
  ActionButton,
  ErrorBanner,
  MetricTile,
  Panel,
  PanelHeader,
  SemanticText,
  SuccessBanner,
} from '../components/ui/Primitives';

export default function FraudDetectionPage({ datasetId }: { datasetId?: number }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | undefined>(datasetId);
  const [models, setModels] = useState<ModelVersionItem[]>([]);

  const [algorithm, setAlgorithm] = useState('xgboost');
  const [featureMode, setFeatureMode] = useState('temporal_contextual');
  const [imbalanceStrategy, setImbalanceStrategy] = useState('class_weighted');
  const [threshold, setThreshold] = useState(0.5);
  const [nEstimators, setNEstimators] = useState(150);
  const [maxDepth, setMaxDepth] = useState(5);

  const [training, setTraining] = useState(false);
  const [trainResult, setTrainResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  // Single transaction live predictor
  const [txTime, setTxTime] = useState(43200);
  const [txAmount, setTxAmount] = useState(245.5);
  const [v4, setV4] = useState(2.1);
  const [v11, setV11] = useState(1.8);
  const [v14, setV14] = useState(-3.2);
  const [v17, setV17] = useState(-2.4);
  const [predOutput, setPredOutput] = useState<any>(null);

  const loadAll = async () => {
    try {
      const [dsRes, mRes] = await Promise.all([api.listDatasets(), api.listModels()]);
      const dsList: Dataset[] = dsRes.data || [];
      setDatasets(dsList);
      if (!selectedDatasetId && dsList.length > 0) {
        const active = dsList.find((d) => d.is_active) || dsList[0];
        setSelectedDatasetId(active.id);
      }
      setModels(mRes.data || []);
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  useEffect(() => {
    if (datasetId) setSelectedDatasetId(datasetId);
    loadAll();
  }, [datasetId]);

  const handleTrain = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDatasetId) {
      setError('Select or upload an active dataset first.');
      return;
    }
    setTraining(true);
    setError(null);
    setSuccess(null);
    try {
      const res = await api.trainModel({
        dataset_id: selectedDatasetId,
        model_name: `${algorithm.replace('_', ' ').toUpperCase()} Fraud Classifier`,
        algorithm,
        feature_mode: featureMode,
        imbalance_strategy: imbalanceStrategy,
        hyperparameters:
          algorithm === 'logistic_regression'
            ? { C: 1.0, max_iter: 1000 }
            : { n_estimators: nEstimators, max_depth: maxDepth },
        classification_threshold: threshold,
        activate: true,
      });
      setTrainResult(res.data);
      setSuccess(`Trained and activated ${res.data.version_tag} in ${res.data.training_time_sec}s.`);
      await loadAll();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setTraining(false);
    }
  };

  const handleActivate = async (id: number) => {
    try {
      await api.activateModel(id);
      setSuccess('Activated model version.');
      await loadAll();
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const res = await api.predictTransaction({
        time_seconds: txTime,
        amount: txAmount,
        features: { V4: v4, V11: v11, V14: v14, V17: v17 },
      });
      setPredOutput(res.data);
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}
      {success && <SuccessBanner message={success} />}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Training Workbench */}
        <Panel>
          <PanelHeader
            title="Train & Validate Fraud Detection Model"
            subtitle="Fits strictly on chronological 70% training split and evaluates on 15% val / 15% test"
          />
          <form onSubmit={handleTrain} className="p-5 space-y-4 text-xs">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Dataset</label>
                <select
                  value={selectedDatasetId ?? ''}
                  onChange={(e) => setSelectedDatasetId(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>{d.name}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Algorithm</label>
                <select
                  value={algorithm}
                  onChange={(e) => setAlgorithm(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
                >
                  <option value="logistic_regression">Logistic Regression (Baseline)</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="xgboost">XGBoost</option>
                  <option value="lightgbm">LightGBM</option>
                  <option value="isolation_forest">Isolation Forest (Anomaly)</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Feature Space</label>
                <select
                  value={featureMode}
                  onChange={(e) => setFeatureMode(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
                >
                  <option value="temporal_contextual">Temporal-Contextual + PCA</option>
                  <option value="original">Original Features Only (Time, Amount, V1–V28)</option>
                </select>
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Class Imbalance Strategy</label>
                <select
                  value={imbalanceStrategy}
                  onChange={(e) => setImbalanceStrategy(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-sm"
                >
                  <option value="class_weighted">Class-Weighted Learning</option>
                  <option value="original">Original Imbalanced</option>
                  <option value="random_undersampling">Random Undersampling (Train Only)</option>
                  <option value="smote">SMOTE (Train Only)</option>
                  <option value="smote_enn">SMOTE-ENN (Train Only)</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Threshold</label>
                <input
                  type="number"
                  step="0.05"
                  min="0.05"
                  max="0.95"
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Estimators</label>
                <input
                  type="number"
                  min="20"
                  max="500"
                  value={nEstimators}
                  onChange={(e) => setNEstimators(Number(e.target.value))}
                  disabled={algorithm === 'logistic_regression'}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono disabled:bg-slate-100"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Max Depth</label>
                <input
                  type="number"
                  min="2"
                  max="20"
                  value={maxDepth}
                  onChange={(e) => setMaxDepth(Number(e.target.value))}
                  disabled={algorithm === 'logistic_regression'}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono disabled:bg-slate-100"
                />
              </div>
            </div>

            <ActionButton type="submit" disabled={training || !selectedDatasetId}>
              {training ? 'Training Classifier on Python Backend...' : 'Train & Activate Model'}
            </ActionButton>
          </form>
        </Panel>

        {/* Live Single-Transaction Scoring */}
        <Panel>
          <PanelHeader
            title="Real-Time Transaction Fraud Scoring"
            subtitle="Distinguishes predicted fraud probability from binary classification threshold"
          />
          <form onSubmit={handlePredict} className="p-5 space-y-4 text-xs">
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Time (seconds)</label>
                <input
                  type="number"
                  value={txTime}
                  onChange={(e) => setTxTime(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Amount</label>
                <input
                  type="number"
                  step="0.01"
                  value={txAmount}
                  onChange={(e) => setTxAmount(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">V4</label>
                <input
                  type="number"
                  step="0.1"
                  value={v4}
                  onChange={(e) => setV4(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">V11</label>
                <input
                  type="number"
                  step="0.1"
                  value={v11}
                  onChange={(e) => setV11(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">V14</label>
                <input
                  type="number"
                  step="0.1"
                  value={v14}
                  onChange={(e) => setV14(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">V17</label>
                <input
                  type="number"
                  step="0.1"
                  value={v17}
                  onChange={(e) => setV17(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg font-mono"
                />
              </div>
            </div>

            <ActionButton type="submit" variant="secondary">
              Score Transaction
            </ActionButton>

            {predOutput && (
              <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div>
                  <div className="text-slate-500">Fraud Probability</div>
                  <div className="text-base font-mono font-semibold text-slate-900">
                    {(predOutput.fraud_probability * 100).toFixed(2)}%
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Predicted Class</div>
                  <SemanticText status={predOutput.predicted_class === 1 ? 'Fraudulent' : 'Legitimate'} />
                </div>
                <div>
                  <div className="text-slate-500">Risk Tier</div>
                  <SemanticText status={predOutput.risk_level} />
                </div>
                <div>
                  <div className="text-slate-500">Latency</div>
                  <div className="font-mono font-semibold text-slate-900">{predOutput.prediction_latency_ms} ms</div>
                </div>
              </div>
            )}
          </form>
        </Panel>
      </div>

      {/* Latest Training Metrics */}
      {trainResult && (
        <div className="grid grid-cols-2 md:grid-cols-6 gap-4">
          <MetricTile label="Test PR-AUC" value={trainResult.test_metrics.pr_auc.toFixed(4)} tone="good" />
          <MetricTile label="Test Precision" value={trainResult.test_metrics.precision.toFixed(4)} tone="accent" />
          <MetricTile label="Test Recall" value={trainResult.test_metrics.recall.toFixed(4)} tone="accent" />
          <MetricTile label="Test F1-Score" value={trainResult.test_metrics.f1_score.toFixed(4)} />
          <MetricTile label="Test FPR" value={trainResult.test_metrics.fpr.toFixed(5)} tone="warn" />
          <MetricTile label="Training Time" value={`${trainResult.training_time_sec}s`} context={`${trainResult.avg_inference_latency_ms} ms/tx`} />
        </div>
      )}

      {/* Saved Models Registry */}
      <Panel>
        <PanelHeader title="Trained Model Registry" subtitle="Persisted Joblib models and chronological test metrics" />
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Version</th>
                <th className="py-2.5 px-4 font-semibold">Algorithm</th>
                <th className="py-2.5 px-4 font-semibold">Features</th>
                <th className="py-2.5 px-4 font-semibold">Imbalance</th>
                <th className="py-2.5 px-4 font-semibold text-right">Precision</th>
                <th className="py-2.5 px-4 font-semibold text-right">Recall</th>
                <th className="py-2.5 px-4 font-semibold text-right">PR-AUC</th>
                <th className="py-2.5 px-4 font-semibold text-right">FPR</th>
                <th className="py-2.5 px-4 font-semibold text-right">Latency</th>
                <th className="py-2.5 px-4 font-semibold text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.map((m) => (
                <tr key={m.id} className="hover:bg-slate-50">
                  <td className="py-2.5 px-4 font-mono font-medium text-slate-900">{m.version_tag}</td>
                  <td className="py-2.5 px-4">{m.algorithm}</td>
                  <td className="py-2.5 px-4">{m.feature_mode}</td>
                  <td className="py-2.5 px-4">{m.imbalance_strategy}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{(m.metrics.precision ?? 0).toFixed(4)}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{(m.metrics.recall ?? 0).toFixed(4)}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{(m.metrics.pr_auc ?? 0).toFixed(4)}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{(m.metrics.fpr ?? 0).toFixed(5)}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{m.avg_inference_latency_ms} ms</td>
                  <td className="py-2.5 px-4 text-right">
                    {m.is_active ? (
                      <SemanticText status="Accepted" />
                    ) : (
                      <button onClick={() => handleActivate(m.id)} className="text-sky-600 hover:underline font-medium cursor-pointer">
                        Activate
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
