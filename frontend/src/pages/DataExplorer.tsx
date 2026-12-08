
import { Link } from "react-router-dom";

const datasets = [
  {
    name: "SMAP",
    fullName: "Soil Moisture Active Passive",
    channels: 54,
    description:
      "Telemetry from NASA's Earth-observing spacecraft mission. Its instruments monitor Earth's soil moisture and related environmental conditions.",
    tag: "EARTH OBSERVATION",
    icon: "◉",
  },
  {
    name: "MSL",
    fullName: "Mars Science Laboratory",
    channels: 27,
    description:
      "Telemetry from the Curiosity rover mission. Its engineering measurements help monitor spacecraft and rover subsystem behaviour.",
    tag: "PLANETARY EXPLORATION",
    icon: "◎",
  },
];

const dataStages = [
  {
    number: "01",
    title: "Training sequences",
    description:
      "Historical telemetry sequences used to understand channel behaviour and calibrate the statistical detector.",
    file: "train/",
  },
  {
    number: "02",
    title: "Test sequences",
    description:
      "Separate telemetry sequences passed through the detection pipeline to identify unusual patterns.",
    file: "test/",
  },
  {
    number: "03",
    title: "Anomaly annotations",
    description:
      "A label file containing spacecraft, channel, anomaly interval and class information for evaluation.",
    file: "labeled_anomalies.csv",
  },
];

const featureTypes = [
  {
    title: "Multivariate measurements",
    description:
      "A channel can contain several telemetry features recorded together at each time step.",
    icon: "▦",
  },
  {
    title: "Time-series sequences",
    description:
      "Measurements are ordered over time. Their sequence and neighbouring behaviour matter.",
    icon: "⌁",
  },
  {
    title: "Channel-specific dimensions",
    description:
      "Different channels can have different feature counts. A channel must be processed using its matching training and test data.",
    icon: "◈",
  },
];

export default function DataExplorer() {
  return (
    <div className="data-explorer-page">
      <div className="page-heading">
        <div>
          <span className="section-kicker">WORKSPACE / DATA EXPLORER</span>
          <h1>Dataset Explorer</h1>
          <p>
            Explore the NASA spacecraft telemetry behind SpaceGuard AI.
          </p>
        </div>
        <span className="page-status">
          <span className="status-dot" />
          NASA DATA
        </span>
      </div>

      {/* Dataset introduction */}
      <section className="data-hero">
        <span className="section-kicker">THE DATA SOURCE</span>
        <h2>
          Two missions.
          <br />
          <span>One anomaly intelligence platform.</span>
        </h2>
        <p>
          SpaceGuard uses the NASA SMAP and MSL spacecraft telemetry
          anomaly-detection dataset to investigate unusual patterns in
          multivariate time-series data.
        </p>

        <div className="data-hero-tags">
          <span>NASA telemetry</span>
          <span>Time-series data</span>
          <span>Unsupervised detection signals</span>
        </div>
      </section>

      {/* Dataset overview */}
      <section className="stats-grid">
        <article className="stat-card">
          <span className="stat-label">UNIQUE CHANNELS</span>
          <strong>81</strong>
          <span className="stat-note">Across both missions</span>
        </article>

        <article className="stat-card">
          <span className="stat-label">SMAP CHANNELS</span>
          <strong>54</strong>
          <span className="stat-note">Earth observation</span>
        </article>

        <article className="stat-card">
          <span className="stat-label">MSL CHANNELS</span>
          <strong>27</strong>
          <span className="stat-note">Mars exploration</span>
        </article>
      </section>

      {/* Mission comparison */}
      <section className="data-section">
        <div className="section-head">
          <span className="section-kicker">SPACECRAFT MISSIONS</span>
          <h2>Two different environments</h2>
          <p>
            Both missions provide telemetry, but they represent different
            spacecraft and operating environments.
          </p>
        </div>

        <div className="dataset-grid">
          {datasets.map((dataset) => (
            <article className="panel dataset-card" key={dataset.name}>
              <div className="dataset-topline">
                <span className="section-kicker">{dataset.tag}</span>
                <span className="dataset-mark">{dataset.icon}</span>
              </div>

              <h2>{dataset.name}</h2>
              <h3>{dataset.fullName}</h3>
              <p>{dataset.description}</p>

              <div className="dataset-channel-count">
                <strong>{dataset.channels}</strong>
                <span>unique channels in this project archive</span>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Data structure */}
      <section className="panel data-structure-panel">
        <div className="section-head">
          <span className="section-kicker">DATASET STRUCTURE</span>
          <h2>What's inside the dataset?</h2>
          <p>
            Each channel has corresponding telemetry sequences and
            annotation information.
          </p>
        </div>

        <div className="data-folder">
          <span className="folder-icon">▣</span>
          <div>
            <strong>data/</strong>
            <span>Project dataset directory</span>
          </div>
        </div>

        <div className="data-tree">
          {dataStages.map((stage) => (
            <article className="data-stage" key={stage.number}>
              <span className="info-number">{stage.number}</span>
              <div>
                <h3>{stage.title}</h3>
                <code>{stage.file}</code>
                <p>{stage.description}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Telemetry concepts */}
      <section className="data-section">
        <div className="section-head">
          <span className="section-kicker">TELEMETRY FORMAT</span>
          <h2>Understanding the measurements</h2>
          <p>
            The dataset is not just a collection of numbers. Each channel
            represents measurements arranged over time.
          </p>
        </div>

        <div className="feature-grid">
          {featureTypes.map((feature) => (
            <article className="feature-card" key={feature.title}>
              <span className="panel-icon">{feature.icon}</span>
              <h3>{feature.title}</h3>
              <p>{feature.description}</p>
            </article>
          ))}
        </div>

        <div className="telemetry-example panel">
          <span className="section-kicker">CONCEPTUAL EXAMPLE</span>
          <h3>How a telemetry channel is represented</h3>

          <div className="telemetry-example-flow">
            <div className="telemetry-example-box">
              <strong>Time step 1</strong>
              <code>[0.12, 0.45, 0.08]</code>
            </div>
            <span className="flow-arrow">→</span>
            <div className="telemetry-example-box">
              <strong>Time step 2</strong>
              <code>[0.14, 0.42, 0.09]</code>
            </div>
            <span className="flow-arrow">→</span>
            <div className="telemetry-example-box">
              <strong>Time step 3</strong>
              <code>[0.91, 0.87, 0.72]</code>
            </div>
          </div>

          <p>
            Each row represents one time step, and each number represents a
            feature. These are illustrative values, not measurements copied
            from NASA telemetry.
          </p>
        </div>
      </section>

      {/* P-1 case study */}
      <section className="panel p1-case-study">
        <div className="panel-heading">
          <div>
            <span className="section-kicker">PROJECT CASE STUDY</span>
            <h2>SMAP · P-1 channel</h2>
            <p>
              A real channel used during SpaceGuard's dataset exploration
              and anomaly-detection development.
            </p>
          </div>
          <span className="panel-icon">◈</span>
        </div>

        <div className="p1-metrics">
          <div>
            <span>SPACECRAFT</span>
            <strong>SMAP</strong>
          </div>
          <div>
            <span>FEATURES</span>
            <strong>25</strong>
          </div>
          <div>
            <span>TRAINING POINTS</span>
            <strong>2,872</strong>
          </div>
          <div>
            <span>TEST POINTS</span>
            <strong>8,505</strong>
          </div>
          <div>
            <span>ANNOTATED INTERVALS</span>
            <strong>3</strong>
          </div>
        </div>

        <div className="p1-explanation">
          <h3>What did we learn from P-1?</h3>
          <p>
            P-1 contains 25 telemetry features. Its training sequence has
            2,872 time steps, while its test sequence has 8,505 time steps.
            The annotation file identifies three anomaly intervals for
            evaluation.
          </p>
          <p>
            This channel also demonstrates why feature-level inspection
            matters: different features can behave differently during an
            unusual interval.
          </p>
        </div>

        <Link to="/telemetry" className="primary-button">
          Analyse P-1 telemetry ↗
        </Link>
      </section>

      {/* Processing pipeline */}
      <section className="panel data-info">
        <span className="section-kicker">FROM DATA TO DETECTION</span>
        <h2>How SpaceGuard processes telemetry</h2>

        <div className="info-row">
          <div className="info-number">01</div>
          <div>
            <h3>Load channel data</h3>
            <p>
              The matching training and test arrays are loaded for the
              selected spacecraft channel.
            </p>
          </div>
        </div>

        <div className="info-row">
          <div className="info-number">02</div>
          <div>
            <h3>Analyse statistical signals</h3>
            <p>
              The detector compares local telemetry behaviour using
              statistical signals such as changes in mean and standard
              deviation.
            </p>
          </div>
        </div>

        <div className="info-row">
          <div className="info-number">03</div>
          <div>
            <h3>Calculate anomaly scores</h3>
            <p>
              Feature-level signals are calibrated and combined into an
              anomaly score for each evaluated time step.
            </p>
          </div>
        </div>

        <div className="info-row">
          <div className="info-number">04</div>
          <div>
            <h3>Group and investigate events</h3>
            <p>
              Consecutive flagged points are grouped into events and
              presented with their time ranges and contributing features.
            </p>
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="data-cta">
        <div>
          <span className="section-kicker">READY TO INVESTIGATE?</span>
          <h2>Put your telemetry to the test.</h2>
        </div>
        <Link to="/telemetry" className="primary-button">
          Start Analysis ↗
        </Link>
      </section>

      <p className="dashboard-disclaimer">
        Dataset overview reflects the 81 unique channels in this project
        archive. Feature dimensions vary by channel. The P-1 values above
        describe the actual channel explored during this project.
      </p>
    </div>
  );
}
