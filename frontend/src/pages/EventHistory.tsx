import { useMemo, useState } from "react";
import type { DetectionReport } from "./Telemetry";
import type { SavedReportMetadata } from "../App";

interface EventHistoryProps {
  report: DetectionReport | null;
  savedReports: SavedReportMetadata[];
  selectedReportId: number | null;
  onSelectReport: (reportId: number) => void;
  isLoadingReport: boolean;
  archiveError: string;
}

type ScoreFilter = "all" | "high" | "moderate" | "lower";
type SortOrder = "newest" | "oldest" | "highest" | "longest";

export default function EventHistory({
  report,
  savedReports,
  selectedReportId,
  onSelectReport,
  isLoadingReport,
  archiveError,
}: EventHistoryProps) {
  const [search, setSearch] = useState("");
  const [sortOrder, setSortOrder] = useState<SortOrder>("newest");
  const [scoreFilter, setScoreFilter] = useState<ScoreFilter>("all");

  const events = report?.events ?? [];
  const threshold = report?.summary.threshold ?? 0;

  const getScoreLevel = (score?: number | null) => {
    if (score == null || threshold <= 0) return "unknown";
    if (score >= threshold * 1.5) return "high";
    if (score >= threshold * 1.2) return "moderate";
    return "lower";
  };

  const filteredEvents = useMemo(() => {
    return events
      .map((event, index) => ({
        ...event,
        eventNumber: index + 1,
      }))
      .filter((event) => {
        const eventId = `EVT-${String(event.eventNumber).padStart(3, "0")}`;

        const searchableText = [
          eventId,
          String(event.start),
          String(event.end),
          String(event.dominant_feature ?? ""),
          event.dominant_signal ?? "",
        ]
          .join(" ")
          .toLowerCase();

        const matchesSearch = searchableText.includes(search.toLowerCase());
        const level = getScoreLevel(event.max_score);

        const matchesScore =
          scoreFilter === "all" || level === scoreFilter;

        return matchesSearch && matchesScore;
      })
      .sort((a, b) => {
        switch (sortOrder) {
          case "oldest":
            return a.start - b.start;
          case "highest":
            return (b.max_score ?? -Infinity) -
              (a.max_score ?? -Infinity);
          case "longest":
            return b.duration - a.duration;
          case "newest":
          default:
            return b.start - a.start;
        }
      });
  }, [events, search, scoreFilter, sortOrder, threshold]);

  const averageDuration =
    events.length > 0
      ? (
          events.reduce((total, event) => total + event.duration, 0) /
          events.length
        ).toFixed(1)
      : "0";

  const longestEvent = events.reduce<(typeof events)[number] | null>(
    (longest, event) =>
      !longest || event.duration > longest.duration ? event : longest,
    null
  );

  const highScoringEvents = events.filter(
    (event) => getScoreLevel(event.max_score) === "high"
  ).length;

  const formatScore = (score?: number | null) =>
    score != null ? score.toFixed(3) : "—";

  const formatDate = (date: string) => {
    const parsedDate = new Date(date);

    return Number.isNaN(parsedDate.getTime())
      ? date
      : parsedDate.toLocaleString();
  };
  const downloadFile = (
    filename: string,
    content: string,
    mimeType: string
  ) => {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");
    link.href = url;
    link.download = filename;

    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
  };

  const exportJson = () => {
    if (!report) return;

    const exportData = {
      report_id: selectedReportId,
      exported_at: new Date().toISOString(),
      report,
    };

    downloadFile(
      `spaceguard-report-${selectedReportId ?? "unknown"}.json`,
      JSON.stringify(exportData, null, 2),
      "application/json"
    );
  };

  const exportEventsCsv = () => {
    if (!report) return;

    const headers = [
      "report_id",
      "channel",
      "event_id",
      "start",
      "end",
      "duration",
      "anomaly_points",
      "mean_score",
      "max_score",
      "dominant_feature",
      "dominant_signal",
      "mean_contributing_features",
      "max_contributing_features",
    ];

    const escapeCsv = (value: string | number | null | undefined) =>
      `"${String(value ?? "").replace(/"/g, '""')}"`;

    const rows = report.events.map((event, index) => [
      selectedReportId ?? "",
      report.channel,
      `EVT-${String(index + 1).padStart(3, "0")}`,
      event.start,
      event.end,
      event.duration,
      event.anomaly_points,
      event.mean_score,
      event.max_score,
      event.dominant_feature,
      event.dominant_signal,
      event.mean_contributing_features,
      event.max_contributing_features,
    ]);

    const csv = [
      headers.map(escapeCsv).join(","),
      ...rows.map((row) => row.map(escapeCsv).join(",")),
    ].join("\r\n");

    downloadFile(
      `spaceguard-events-${selectedReportId ?? "unknown"}.csv`,
      `\uFEFF${csv}`,
      "text/csv;charset=utf-8"
    );
  };
  return (
    <div className="events-page">
      <div className="page-heading">
        <div>
          <span className="section-kicker">WORKSPACE / EVENT HISTORY</span>
          <h1>Event History</h1>
          <p>Browse saved analysis runs and review their detected events.</p>
        </div>

        <span className="page-status">
          <span className="status-dot" />
          REPORT ARCHIVE
        </span>
      </div>

      {/* Saved analysis archive */}
      <section className="panel event-history-panel">
        <div className="panel-heading">
          <div>
            <span className="section-kicker">PERSISTENT STORAGE</span>
            <h2>Analysis archive</h2>
            <p>
              {savedReports.length} saved analysis
              {savedReports.length === 1 ? "" : "es"} available
            </p>
          </div>
          <span className="panel-icon">▤</span>
        </div>

        {savedReports.length > 0 ? (
          <>
            <div className="event-controls">
              <select
                className="text-input"
                value={selectedReportId ?? ""}
                onChange={(event) => {
                  const reportId = Number(event.target.value);

                  if (reportId) {
                    onSelectReport(reportId);
                  }
                }}
                aria-label="Select a saved analysis report"
                disabled={isLoadingReport}
              >
                {savedReports.map((savedReport) => (
                  <option
                    key={savedReport.id}
                    value={savedReport.id}
                  >
                    {`Report #${savedReport.id} · ${savedReport.channel} · ${savedReport.event_count} events`}
                  </option>
                ))}
              </select>

              {isLoadingReport && (
                <span className="anomaly-results-count">
                  Loading selected report...
                </span>
              )}
            </div>

            {archiveError && (
              <p className="dashboard-disclaimer">
                {archiveError}
              </p>
            )}

            <div className="table-container">
              <table>
                <thead>
                  <tr>
                    <th>REPORT ID</th>
                    <th>CHANNEL</th>
                    <th>DATE</th>
                    <th>STATUS</th>
                    <th>TELEMETRY POINTS</th>
                    <th>ANOMALY POINTS</th>
                    <th>EVENTS</th>
                  </tr>
                </thead>

                <tbody>
                  {savedReports.map((savedReport) => (
                    <tr
                      key={savedReport.id}
                      style={{
                        background:
                          selectedReportId === savedReport.id
                            ? "rgba(120, 157, 145, 0.10)"
                            : undefined,
                      }}
                    >
                      <td>
                        <strong>#{savedReport.id}</strong>
                        {selectedReportId === savedReport.id && (
                          <span className="event-id"> SELECTED</span>
                        )}
                      </td>
                      <td>{savedReport.channel}</td>
                      <td>{formatDate(savedReport.created_at)}</td>
                      <td>{savedReport.status}</td>
                      <td>{savedReport.total_points.toLocaleString()}</td>
                      <td>{savedReport.detected_points.toLocaleString()}</td>
                      <td>{savedReport.event_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="empty-state">
            No saved analysis reports yet. Upload telemetry to create your
            first report.
          </div>
        )}
      </section>

      {report ? (
        <>
          {/* Event statistics */}
          <section className="stats-grid">
            <article className="stat-card">
              <span className="stat-label">AVAILABLE EVENTS</span>
              <strong>{events.length}</strong>
            </article>

            <article className="stat-card">
              <span className="stat-label">CURRENT CHANNEL</span>
              <strong>{report.channel}</strong>
            </article>

            <article className="stat-card">
              <span className="stat-label">HIGH-SCORING EVENTS</span>
              <strong>{highScoringEvents}</strong>
            </article>

            <article className="stat-card">
              <span className="stat-label">AVERAGE DURATION</span>
              <strong>{averageDuration}</strong>
            </article>
          </section>

          {/* Longest event */}
          {longestEvent && (
            <section className="panel longest-event-panel">
              <div className="panel-heading">
                <div>
                  <span className="section-kicker">EVENT OVERVIEW</span>
                  <h2>Longest detected event</h2>
                </div>
                <span className="panel-icon">◷</span>
              </div>

              <div className="longest-event-details">
                <div>
                  <span className="report-detail-label">START INDEX</span>
                  <strong>{longestEvent.start.toLocaleString()}</strong>
                </div>

                <div>
                  <span className="report-detail-label">END INDEX</span>
                  <strong>{longestEvent.end.toLocaleString()}</strong>
                </div>

                <div>
                  <span className="report-detail-label">DURATION</span>
                  <strong>{longestEvent.duration} samples</strong>
                </div>

                <div>
                  <span className="report-detail-label">MAXIMUM SCORE</span>
                  <strong>{formatScore(longestEvent.max_score)}</strong>
                </div>
              </div>
            </section>
          )}

          {/* Event records */}
          <section className="panel event-history-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">EVENT DATABASE VIEW</span>
                <h2>Detection records</h2>
                <p>
                  Events from selected report
                  {selectedReportId != null ? ` #${selectedReportId}` : ""}.
                </p>
              </div>

              <div
                style={{
                  display: "flex",
                  gap: "0.6rem",
                  flexWrap: "wrap",
                  justifyContent: "flex-end",
                }}
              >
                <button
                  className="primary-button"
                  type="button"
                  onClick={exportJson}
                  disabled={!report || isLoadingReport}
                >
                  Export JSON
                </button>

                <button
                  className="primary-button"
                  type="button"
                  onClick={exportEventsCsv}
                  disabled={!report || isLoadingReport}
                >
                  Export CSV
                </button>
              </div>
            </div>

            <div className="event-controls event-history-controls">
              <input
                className="text-input"
                type="search"
                placeholder="Search ID, index, feature or signal..."
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                aria-label="Search event history"
              />

              <select
                className="text-input sort-select"
                value={sortOrder}
                onChange={(event) =>
                  setSortOrder(event.target.value as SortOrder)
                }
                aria-label="Sort events"
              >
                <option value="newest">Latest first</option>
                <option value="oldest">Earliest first</option>
                <option value="highest">Highest score</option>
                <option value="longest">Longest duration</option>
              </select>

              <select
                className="text-input sort-select"
                value={scoreFilter}
                onChange={(event) =>
                  setScoreFilter(event.target.value as ScoreFilter)
                }
                aria-label="Filter by score"
              >
                <option value="all">All score levels</option>
                <option value="high">High scoring</option>
                <option value="moderate">Moderate scoring</option>
                <option value="lower">Lower scoring</option>
              </select>
            </div>

            <div className="anomaly-results-count">
              Showing {filteredEvents.length} of {events.length} events
            </div>

            {filteredEvents.length > 0 ? (
              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      <th>EVENT ID</th>
                      <th>SCORE LEVEL</th>
                      <th>START INDEX</th>
                      <th>END INDEX</th>
                      <th>DURATION</th>
                      <th>ANOMALY POINTS</th>
                      <th>DOMINANT SIGNAL</th>
                      <th>MAX SCORE</th>
                    </tr>
                  </thead>

                  <tbody>
                    {filteredEvents.map((event) => {
                      const level = getScoreLevel(event.max_score);

                      return (
                        <tr
                          key={`${event.start}-${event.end}-${event.eventNumber}`}
                        >
                          <td>
                            <span className="event-id">
                              EVT-
                              {String(event.eventNumber).padStart(3, "0")}
                            </span>
                          </td>

                          <td>
                            <span className={`score-badge score-${level}`}>
                              {level === "unknown" ? "Unavailable" : level}
                            </span>
                          </td>

                          <td>{event.start.toLocaleString()}</td>
                          <td>{event.end.toLocaleString()}</td>
                          <td>{event.duration}</td>
                          <td>{event.anomaly_points}</td>

                          <td>
                            {event.dominant_signal ??
                              (event.dominant_feature != null
                                ? `Feature ${event.dominant_feature}`
                                : "—")}
                          </td>

                          <td>{formatScore(event.max_score)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty-state">
                No events match your search or selected filter.
              </div>
            )}
          </section>
        </>
      ) : (
        <section className="panel empty-state">
          <span>◷</span>
          <h2>No event records yet</h2>
          <p>Run a telemetry analysis to generate event records.</p>
        </section>
      )}

      <p className="dashboard-disclaimer">
        Reports are stored in the local SQLite database and can be reopened
        from the archive. Score levels are relative to each report's detection
        threshold and do not represent spacecraft fault severity.
      </p>
    </div>
  );
}