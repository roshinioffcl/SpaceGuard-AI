
import { useState, type FormEvent } from "react";

import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API_BASE = import.meta.env.VITE_API_BASE_URL;

export interface DetectionReport {
  channel: string;
  status: string;

  summary: {
    total_points: number;
    detected_points: number;
    event_count: number;
    threshold: number;
    percentile: number;
  };

  events: {
    start: number;
    end: number;
    duration: number;
    anomaly_points: number;
    mean_score?: number | null;
    max_score?: number | null;
    dominant_feature?: number | null;
    dominant_signal?: string | null;
    mean_contributing_features?: number | null;
    max_contributing_features?: number | null;
  }[];

  chart_data?: {
    sample_indices: number[];
    telemetry: number[][];
    anomaly_scores: (number | null)[];
    anomaly_flags: boolean[];
    feature_count: number;
  };

  created_at: string;
}

interface TelemetryProps {
  onReport: (report: DetectionReport) => void;
  report: DetectionReport | null;
}

export default function Telemetry({ onReport, report }: TelemetryProps) {
  const [channel, setChannel] = useState("P-1");
  const [trainFile, setTrainFile] = useState<File | null>(null);
  const [testFile, setTestFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [selectedFeature, setSelectedFeature] = useState(0);

  async function handleDetection(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");

    if (!trainFile || !testFile) {
      setError("Please select both training and test .npy files.");
      return;
    }

    if (!trainFile.name.endsWith(".npy") || !testFile.name.endsWith(".npy")) {
      setError("Only .npy files are supported.");
      return;
    }

    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("train_file", trainFile);
      formData.append("test_file", testFile);

      const response = await fetch(
        `${API_BASE}/detect?channel=${encodeURIComponent(channel)}`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Detection request failed.");
      }

      onReport(data);
      setSelectedFeature(0);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to the SpaceGuard API."
      );
    } finally {
      setLoading(false);
    }
  }

  const chartData = report?.chart_data;

  const telemetryChartData = chartData
    ? chartData.sample_indices.map((sampleIndex, index) => {
        const value = chartData.telemetry[index]?.[selectedFeature];

        return {
          sample: sampleIndex,
          telemetry: value,
          anomaly: chartData.anomaly_flags[index] ? value : null,
        };
      })
    : [];

  const scoreChartData = chartData
    ? chartData.sample_indices.map((sampleIndex, index) => ({
        sample: sampleIndex,
        score: chartData.anomaly_scores[index],
      }))
    : [];

  return (
    <div className="telemetry-page">
      <div className="page-heading">
        <div>
          <span className="section-kicker">WORKSPACE / TELEMETRY</span>
          <h1>Telemetry Analysis</h1>
          <p>Upload spacecraft data and run the anomaly detection pipeline.</p>
        </div>
        <span className="page-status">
          <span className="status-dot" /> READY
        </span>
      </div>

      <section className="upload-intro">
        <div>
          <span className="section-kicker">MISSION INPUT</span>
          <h2>Give your telemetry a closer look.</h2>
          <p>
            Select the matching training and test arrays for a NASA SMAP
            or MSL channel. SpaceGuard will analyse the test telemetry
            and group detected anomalies into events.
          </p>
        </div>
        <div className="upload-symbol">⌁</div>
      </section>

      <form className="panel upload-panel" onSubmit={handleDetection}>
        <div className="panel-heading">
          <div>
            <span className="section-kicker">DATA CONFIGURATION</span>
            <h2>Upload telemetry files</h2>
          </div>
          <span className="panel-icon">⇧</span>
        </div>

        <label className="field-label" htmlFor="channel">
          SPACECRAFT CHANNEL
        </label>

        <input
          id="channel"
          className="text-input"
          value={channel}
          onChange={(event) => setChannel(event.target.value)}
          placeholder="Example: P-1"
          required
        />

        <div className="file-grid">
          <label className="file-drop" htmlFor="train-file">
            <span className="file-icon">↑</span>
            <strong>Training data</strong>
            <span>Select your training .npy file</span>
            <span className="file-name">
              {trainFile ? trainFile.name : "No file selected"}
            </span>

            <input
              id="train-file"
              type="file"
              accept=".npy"
              onChange={(event) =>
                setTrainFile(event.target.files?.[0] ?? null)
              }
            />
          </label>

          <label className="file-drop" htmlFor="test-file">
            <span className="file-icon">↑</span>
            <strong>Test data</strong>
            <span>Select your test .npy file</span>
            <span className="file-name">
              {testFile ? testFile.name : "No file selected"}
            </span>

            <input
              id="test-file"
              type="file"
              accept=".npy"
              onChange={(event) =>
                setTestFile(event.target.files?.[0] ?? null)
              }
            />
          </label>
        </div>

        {error && <div className="error-message">{error}</div>}

        <button
          className="primary-button submit-button"
          type="submit"
          disabled={loading}
        >
          {loading ? "Analysing telemetry..." : "Run Anomaly Detection"}
          <span>↗</span>
        </button>

        <p className="form-note">
          Both files must belong to the same channel and have compatible
          feature dimensions.
        </p>
      </form>

      {report && (
        <>
          <section className="panel latest-result">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">LATEST RESULT</span>
                <h2>Analysis completed</h2>
              </div>
              <span className="result-indicator">● {report.status}</span>
            </div>

            <div className="stats-grid result-stats">
              <article className="stat-card">
                <span className="stat-label">CHANNEL</span>
                <strong>{report.channel}</strong>
              </article>

              <article className="stat-card">
                <span className="stat-label">POINTS ANALYSED</span>
                <strong>{report.summary.total_points.toLocaleString()}</strong>
              </article>

              <article className="stat-card">
                <span className="stat-label">ANOMALY POINTS</span>
                <strong>{report.summary.detected_points.toLocaleString()}</strong>
              </article>

              <article className="stat-card">
                <span className="stat-label">DETECTED EVENTS</span>
                <strong>{report.summary.event_count}</strong>
              </article>
            </div>

            <p className="form-note">
              Detection flags identify unusual patterns for further
              investigation. They do not by themselves confirm spacecraft faults.
            </p>
          </section>

          {chartData ? (
            <section className="telemetry-charts">
              <div className="panel chart-panel">
                <div className="panel-heading chart-heading">
                  <div>
                    <span className="section-kicker">SIGNAL VISUALIZATION</span>
                    <h2>Telemetry signal</h2>
                    <p>
                      Actual spacecraft measurements with detected anomaly
                      points highlighted.
                    </p>
                  </div>

                  <label className="feature-selector">
                    <span>FEATURE</span>
                    <select
                      value={selectedFeature}
                      onChange={(event) =>
                        setSelectedFeature(Number(event.target.value))
                      }
                    >
                      {Array.from(
                        { length: chartData.feature_count },
                        (_, index) => (
                          <option key={index} value={index}>
                            Feature {index}
                          </option>
                        )
                      )}
                    </select>
                  </label>
                </div>

                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={telemetryChartData}
                      margin={{ top: 12, right: 20, left: 4, bottom: 8 }}
                    >
                      <CartesianGrid
                        stroke="#34413f"
                        strokeDasharray="3 3"
                      />

                      <XAxis
                        dataKey="sample"
                        stroke="#929F9A"
                        tick={{ fill: "#929F9A", fontSize: 11 }}
                        tickLine={false}
                        axisLine={false}
                        minTickGap={45}
                      />

                      <YAxis
                        stroke="#929F9A"
                        tick={{ fill: "#929F9A", fontSize: 11 }}
                        tickLine={false}
                        axisLine={false}
                        width={65}
                      />

                      <Tooltip
                        contentStyle={{
                          background: "#1C2526",
                          border: "1px solid #34413f",
                          borderRadius: "8px",
                          color: "#E3E9E5",
                        }}
                        labelFormatter={(value) => `Sample ${value}`}
                      />

                      <Line
                        type="monotone"
                        dataKey="telemetry"
                        name={`Feature ${selectedFeature}`}
                        stroke="#789D91"
                        strokeWidth={1.6}
                        dot={false}
                        connectNulls={false}
                        isAnimationActive={false}
                      />

                      <Line
                        type="monotone"
                        dataKey="anomaly"
                        name="Detected anomaly"
                        stroke="#F07878"
                        strokeWidth={0}
                        dot={{ r: 2.8, fill: "#F07878", strokeWidth: 0 }}
                        activeDot={{ r: 5 }}
                        connectNulls={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                <div className="chart-legend">
                  <span><i className="legend-normal" /> Telemetry</span>
                  <span><i className="legend-anomaly" /> Detected anomaly</span>
                </div>
              </div>

              <div className="panel chart-panel">
                <div className="panel-heading">
                  <div>
                    <span className="section-kicker">DETECTION OUTPUT</span>
                    <h2>Anomaly score timeline</h2>
                    <p>
                      Higher scores indicate stronger statistical deviations.
                    </p>
                  </div>
                </div>

                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={scoreChartData}
                      margin={{ top: 12, right: 20, left: 4, bottom: 8 }}
                    >
                      <CartesianGrid
                        stroke="#34413f"
                        strokeDasharray="3 3"
                      />

                      <XAxis
                        dataKey="sample"
                        stroke="#929F9A"
                        tick={{ fill: "#929F9A", fontSize: 11 }}
                        tickLine={false}
                        axisLine={false}
                        minTickGap={45}
                      />

                      <YAxis
                        stroke="#929F9A"
                        tick={{ fill: "#929F9A", fontSize: 11 }}
                        tickLine={false}
                        axisLine={false}
                        width={65}
                      />

                      <Tooltip
                        contentStyle={{
                          background: "#1C2526",
                          border: "1px solid #34413f",
                          borderRadius: "8px",
                          color: "#E3E9E5",
                        }}
                        labelFormatter={(value) => `Sample ${value}`}
                      />

                      <ReferenceLine
                        y={report.summary.threshold}
                        stroke="#F0B86E"
                        strokeDasharray="6 4"
                        label={{
                          value: "Alert threshold",
                          fill: "#F0B86E",
                          fontSize: 11,
                          position: "insideTopRight",
                        }}
                      />

                      <Line
                        type="monotone"
                        dataKey="score"
                        name="Anomaly score"
                        stroke="#91A9E8"
                        strokeWidth={1.7}
                        dot={false}
                        connectNulls={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                <div className="chart-legend">
                  <span><i className="legend-score" /> Anomaly score</span>
                  <span><i className="legend-threshold" /> Alert threshold</span>
                </div>
              </div>

              <p className="form-note">
                Charts use a compact sample of the test telemetry. The summary
                and event counts above are calculated from the complete test
                dataset.
              </p>
            </section>
          ) : (
            <section className="panel">
              <p className="form-note">
                This report does not contain chart data. Run detection again
                using the updated backend to generate visualizations.
              </p>
            </section>
          )}
        </>
      )}
    </div>
  );
}
