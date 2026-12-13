import React, { useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import AppLayout from './layouts/AppLayout';
import DashboardPage from './pages/DashboardPage';
import TransactionAnalysisPage from './pages/TransactionAnalysisPage';
import TransactionDetailPage from './pages/TransactionDetailPage';
import FraudDetectionPage from './pages/FraudDetectionPage';
import TemporalAnalyticsPage from './pages/TemporalAnalyticsPage';
import DriftMonitoringPage from './pages/DriftMonitoringPage';
import AdaptiveModelsPage from './pages/AdaptiveModelsPage';
import ExplainableAIPage from './pages/ExplainableAIPage';
import ModelPerformancePage from './pages/ModelPerformancePage';
import DatasetManagementPage from './pages/DatasetManagementPage';
import ExperimentsPage from './pages/ExperimentsPage';
import ReportsPage from './pages/ReportsPage';
import SettingsPage from './pages/SettingsPage';

export default function App() {
  const [activeDatasetId, setActiveDatasetId] = useState<number | undefined>(undefined);
  const [timeRange, setTimeRange] = useState<{ start?: number; end?: number }>({});
  const [refreshTick, setRefreshTick] = useState(0);

  return (
    <BrowserRouter>
      <AppLayout
        activeDatasetId={activeDatasetId}
        onDatasetChange={setActiveDatasetId}
        timeRange={timeRange}
        onTimeRangeChange={setTimeRange}
      >
        <Routes>
          <Route
            path="/"
            element={<DashboardPage key={refreshTick} datasetId={activeDatasetId} timeRange={timeRange} />}
          />
          <Route
            path="/transactions"
            element={<TransactionAnalysisPage datasetId={activeDatasetId} timeRange={timeRange} />}
          />
          <Route path="/transactions/:id" element={<TransactionDetailPage />} />
          <Route path="/fraud-detection" element={<FraudDetectionPage datasetId={activeDatasetId} />} />
          <Route path="/temporal-analytics" element={<TemporalAnalyticsPage datasetId={activeDatasetId} />} />
          <Route path="/drift-monitoring" element={<DriftMonitoringPage datasetId={activeDatasetId} />} />
          <Route path="/adaptive-models" element={<AdaptiveModelsPage datasetId={activeDatasetId} />} />
          <Route path="/explainability" element={<ExplainableAIPage datasetId={activeDatasetId} />} />
          <Route path="/model-performance" element={<ModelPerformancePage datasetId={activeDatasetId} />} />
          <Route
            path="/datasets"
            element={<DatasetManagementPage onActiveDatasetChanged={() => setRefreshTick((t) => t + 1)} />}
          />
          <Route path="/experiments" element={<ExperimentsPage datasetId={activeDatasetId} />} />
          <Route path="/reports" element={<ReportsPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppLayout>
    </BrowserRouter>
  );
}
