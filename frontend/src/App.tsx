
import { useEffect, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import Layout from "./components/Layout";
import Home from "./pages/Home";
import Dashboard from "./pages/Dashboard";
import Telemetry, { type DetectionReport } from "./pages/Telemetry";
import Anomalies from "./pages/Anomalies";
import EventHistory from "./pages/EventHistory";
import DataExplorer from "./pages/DataExplorer";

import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL;

export interface SavedReportMetadata {
  id: number;
  channel: string;
  status: string;
  created_at: string;
  total_points: number;
  detected_points: number;
  event_count: number;
  threshold: number;
  percentile: number;
}

interface SavedReportList {
  total: number;
  reports: SavedReportMetadata[];
}

interface SavedReportResponse {
  id: number;
  report: DetectionReport;
}

function App() {
  const [report, setReport] = useState<DetectionReport | null>(null);
  const [savedReports, setSavedReports] = useState<SavedReportMetadata[]>([]);
  const [selectedReportId, setSelectedReportId] = useState<number | null>(null);
  const [isLoadingReport, setIsLoadingReport] = useState(false);
  const [archiveError, setArchiveError] = useState("");

  // Restore the saved reports and the latest report when the app opens.
  useEffect(() => {
    let cancelled = false;

    async function loadLatestReport() {
      try {
        const listResponse = await fetch(`${API_BASE}/reports`);

        if (!listResponse.ok) {
          throw new Error("Unable to retrieve saved reports.");
        }

        const listData: SavedReportList = await listResponse.json();

        if (cancelled) return;

        setSavedReports(listData.reports);

        if (listData.reports.length === 0) {
          setReport(null);
          setSelectedReportId(null);
          return;
        }

        const latestReportId = listData.reports[0].id;

        const detailResponse = await fetch(
          `${API_BASE}/reports/${latestReportId}`
        );

        if (!detailResponse.ok) {
          throw new Error("Unable to retrieve the latest report.");
        }

        const savedData: SavedReportResponse =
          await detailResponse.json();

        if (!cancelled) {
          setReport(savedData.report);
          setSelectedReportId(savedData.id);
        }
      } catch (error) {
        console.error("Failed to restore saved reports:", error);
      }
    }

    loadLatestReport();

    return () => {
      cancelled = true;
    };
  }, []);

  // Load a selected historical report from the backend.
  async function handleSelectReport(reportId: number) {
    setIsLoadingReport(true);
    setArchiveError("");

    try {
      const response = await fetch(`${API_BASE}/reports/${reportId}`);

      if (!response.ok) {
        throw new Error(`Unable to load report #${reportId}.`);
      }

      const data: SavedReportResponse = await response.json();

      setReport(data.report);
      setSelectedReportId(data.id);
    } catch (error) {
      console.error("Failed to load selected report:", error);
      setArchiveError(
        error instanceof Error ? error.message : "Unable to load this report."
      );
    } finally {
      setIsLoadingReport(false);
    }
  }

  // Update the archive after a new telemetry analysis is completed.
  async function handleNewReport(newReport: DetectionReport) {
    setReport(newReport);
    setArchiveError("");

    try {
      const response = await fetch(`${API_BASE}/reports`);

      if (!response.ok) {
        throw new Error("Unable to refresh the report archive.");
      }

      const data: SavedReportList = await response.json();

      setSavedReports(data.reports);

      if (data.reports.length > 0) {
        setSelectedReportId(data.reports[0].id);
      }
    } catch (error) {
      console.error("Failed to refresh report archive:", error);
    }
  }

  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<Home />} />

          <Route
            path="/dashboard"
            element={<Dashboard report={report} />}
          />

          <Route
            path="/telemetry"
            element={
              <Telemetry
                report={report}
                onReport={handleNewReport}
              />
            }
          />

          <Route
            path="/anomalies"
            element={<Anomalies report={report} />}
          />

          <Route
            path="/events"
            element={
              <EventHistory
                report={report}
                savedReports={savedReports}
                selectedReportId={selectedReportId}
                onSelectReport={handleSelectReport}
                isLoadingReport={isLoadingReport}
                archiveError={archiveError}
              />
            }
          />

          <Route
            path="/data-explorer"
            element={<DataExplorer />}
          />

          <Route
            path="*"
            element={
              <div className="panel empty-state">
                <h2>404 — Page not found</h2>
                <p>The requested mission page doesn't exist.</p>
              </div>
            }
          />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
