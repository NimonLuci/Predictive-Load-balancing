import React, { useState, useEffect, useRef } from 'react';
import { 
  Send, 
  RotateCcw, 
  Cpu, 
  Network, 
  Sliders, 
  Code2, 
  Copy, 
  Check, 
  Download, 
  Server, 
  Layers, 
  Activity, 
  CheckCircle2, 
  AlertTriangle,
  ArrowRight,
  Database,
  Radio,
  Eye,
  Mic,
  FileText,
  LineChart,
  LogOut,
  ShieldCheck,
  User
} from 'lucide-react';
import TopologyVisualizer from './TopologyVisualizer';
import './App.css';

const DEFAULT_PROMPTS = [
  {
    id: "mqtt",
    title: "MQTT Ingestion",
    category: "IoT & Streaming",
    icon: Radio,
    prompt: "Collect MQTT telemetry at around 5000 messages/sec with 10 KB payloads. Use as few Pis as practical. Traffic is bursty."
  },
  {
    id: "database",
    title: "Transactional DB",
    category: "Storage & Database",
    icon: Database,
    prompt: "Serve a small transactional database at roughly 180 requests each second, with about 40 KB moving per operation and 2 MB of working memory."
  },
  {
    id: "vision",
    title: "Vision Classifier",
    category: "Computer Vision",
    icon: Eye,
    prompt: "Run a compact image classifier on 60 pictures a second, around 150 KB per image, with 3 MB of memory per inference."
  },
  {
    id: "speech",
    title: "Speech Synthesis",
    category: "Audio & Speech",
    icon: Mic,
    prompt: "Generate natural spoken audio from incoming text for 80 requests per second, with 120 KB text payloads and 5 MB working memory per request."
  },
  {
    id: "forecasting",
    title: "Time-Series Analytics",
    category: "Forecasting",
    icon: LineChart,
    prompt: "For a small personal workload, forecast the next day's water consumption from the past 30 days of hourly readings."
  },
  {
    id: "ocr",
    title: "Receipt OCR Endpoint",
    category: "Document AI",
    icon: FileText,
    prompt: "Run a tiny OCR endpoint for occasional photographed receipts, around 8 pages a second, with 120 KB images."
  }
];

export default function App({ user, onLogout, onOpenAdmin, onSessionExpired } = {}) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [loadingPhase, setLoadingPhase] = useState(1);
  const [serverOnline, setServerOnline] = useState(true);
  const [copiedId, setCopiedId] = useState(null);
  const [expandedNodes, setExpandedNodes] = useState({});

  const chatBottomRef = useRef(null);
  const inputRef = useRef(null);

  // Health check on mount
  useEffect(() => {
    fetch('/api/health')
      .then(res => res.json())
      .then(data => setServerOnline(data.status === 'healthy'))
      .catch(() => setServerOnline(false));
  }, []);

  // Auto-scroll on new message or loading change
  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  // Loading stepper simulation during API call
  useEffect(() => {
    let timer;
    if (isLoading) {
      setLoadingPhase(1);
      timer = setTimeout(() => {
        setLoadingPhase(2);
        timer = setTimeout(() => {
          setLoadingPhase(3);
        }, 350);
      }, 350);
    }
    return () => clearTimeout(timer);
  }, [isLoading]);

  const handleSubmit = async (textToSend) => {
    const promptText = (textToSend || input).trim();
    if (!promptText || isLoading) return;

    setInput('');
    const userMsg = {
      id: Date.now(),
      role: 'user',
      text: promptText,
      time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };

    setMessages(prev => [...prev, userMsg]);
    setIsLoading(true);

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: promptText })
      });

      // Session ended (logged out elsewhere, suspended, or expired) -> back to login
      if (response.status === 401 && onSessionExpired) {
        onSessionExpired();
        return;
      }

      const data = await response.json();

      if (!data.success) {
        throw new Error(data.error || 'Server returned an error');
      }

      const botMsg = {
        id: Date.now() + 1,
        role: 'bot',
        infeasible: data.infeasible ? data : null,
        data: data,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      };

      setMessages(prev => [...prev, botMsg]);
    } catch (err) {
      const errorMsg = {
        id: Date.now() + 1,
        role: 'bot',
        error: err.message || 'Failed to connect to the Predibal backend pipeline.',
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      };
      setMessages(prev => [...prev, errorMsg]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleCopyCode = (code, id) => {
    navigator.clipboard.writeText(code);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const handleDownloadCode = (code, task, alg) => {
    const blob = new Blob([code], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `router_${task || 'lb'}_${alg || 'gen'}.py`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const toggleNodeList = (msgId) => {
    setExpandedNodes(prev => ({ ...prev, [msgId]: !prev[msgId] }));
  };

  const isChatMode = messages.length > 0;

  return (
    <div className="app-container">
      {/* Top Header */}
      <header className="app-header">
        <div className="header-brand" onClick={() => setMessages([])}>
          <div className="brand-icon">
            <Server size={20} color="#fff" />
          </div>
          <div style={{ display: 'flex', alignItems: 'center' }}>
            <span className="brand-title">Predibal AI</span>
            <span className="brand-badge">Pipeline v2.48</span>
          </div>
        </div>

        <div className="header-actions">
          <div className={`status-pill ${serverOnline ? '' : 'offline'}`}>
            <span className={`pulse-dot ${serverOnline ? '' : 'offline'}`} />
            <span>{serverOnline ? 'Backend Online' : 'Backend Offline'}</span>
          </div>
          {isChatMode && (
            <button className="new-chat-btn" onClick={() => setMessages([])}>
              <RotateCcw size={14} />
              <span>New Task</span>
            </button>
          )}
          {onOpenAdmin && (
            <button className="new-chat-btn admin-link-btn" onClick={onOpenAdmin}>
              <ShieldCheck size={14} />
              <span>Admin Panel</span>
            </button>
          )}
          {user && (
            <div className="user-chip" title={`Signed in as ${user.username}`}>
              <User size={14} />
              <span>{user.username}</span>
            </div>
          )}
          {onLogout && (
            <button className="new-chat-btn" onClick={onLogout} title="Log out">
              <LogOut size={14} />
              <span>Log out</span>
            </button>
          )}
        </div>
      </header>

      {/* Main Content Area */}
      {!isChatMode ? (
        /* HERO LANDING VIEW (Centered) */
        <div className="hero-view">
          <div className="hero-pill">
            <Cpu size={14} />
            <span>Autonomous Raspberry Pi Cluster & Load Balancing Agent</span>
          </div>

          <h1 className="hero-title">
            Describe Any Workload.<br />
            <span className="gradient-text">Get Sized, Topologized & Routed.</span>
          </h1>

          <p className="hero-subtitle">
            Enter your task in plain English. The agent recognizes your workload, sizes real Raspberry Pi hardware, simulates optimal network interconnection topologies, and synthesizes deployable load-balancing router code.
          </p>

          {/* Centered Search Bar */}
          <div className="hero-search-wrapper">
            <form 
              className="search-box" 
              onSubmit={(e) => { e.preventDefault(); handleSubmit(); }}
            >
              <input
                ref={inputRef}
                type="text"
                className="search-input"
                placeholder="e.g. 'Collect MQTT telemetry at 5000 msg/s with bursty traffic'..."
                value={input}
                onChange={(e) => setInput(e.target.value)}
                autoFocus
              />
              <button 
                type="submit" 
                className="send-button"
                disabled={!input.trim() || isLoading}
                title="Run Pipeline (Enter)"
              >
                <Send size={18} />
              </button>
            </form>
          </div>

          {/* Quick Start Prompt Chips */}
          <div className="prompt-chips-section">
            <div className="chips-title">Or choose a benchmark workload template</div>
            <div className="prompt-chips-grid">
              {DEFAULT_PROMPTS.map((item) => {
                const IconComponent = item.icon;
                return (
                  <div 
                    key={item.id} 
                    className="prompt-chip"
                    onClick={() => handleSubmit(item.prompt)}
                  >
                    <div className="chip-header">
                      <span className="chip-category">{item.category}</span>
                      <IconComponent size={14} color="#38bdf8" />
                    </div>
                    <div className="chip-title">{item.title}</div>
                    <div className="chip-prompt">{item.prompt}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      ) : (
        /* CHAT VIEW (Messages Stream) */
        <div className="chat-view">
          <div className="chat-messages">
            {messages.map((msg) => {
              if (msg.role === 'user') {
                return (
                  <div key={msg.id} className="message-row user">
                    <div className="user-bubble">
                      <div className="user-text">{msg.text}</div>
                      <div className="user-time">{msg.time}</div>
                    </div>
                    <div className="avatar user-avatar">
                      <Send size={16} />
                    </div>
                  </div>
                );
              }

              // Bot Error State
              if (msg.error) {
                return (
                  <div key={msg.id} className="message-row bot">
                    <div className="avatar bot-avatar">
                      <AlertTriangle size={18} />
                    </div>
                    <div className="bot-bubble" style={{ borderColor: 'rgba(239, 68, 68, 0.4)' }}>
                      <div style={{ color: '#f87171', fontWeight: 600, display: 'flex', alignItems: 'center', gap: 8 }}>
                        <AlertTriangle size={18} />
                        <span>Execution Error</span>
                      </div>
                      <p style={{ color: '#cbd5e1', fontSize: '0.9rem' }}>{msg.error}</p>
                    </div>
                  </div>
                );
              }

              if (msg.infeasible) {
                const m1 = msg.infeasible.model1 || {};
                const wl = m1.predicted_workload || {};
                const cl = m1.predicted_cluster || {};
                return (
                  <div key={msg.id} className="message-row bot">
                    <div className="avatar bot-avatar">
                      <AlertTriangle size={18} />
                    </div>
                    <div className="bot-bubble" style={{ borderColor: 'rgba(245, 158, 11, 0.45)' }}>
                      <div style={{ color: '#fbbf24', fontWeight: 600, display: 'flex', alignItems: 'center', gap: 8 }}>
                        <AlertTriangle size={18} />
                        <span>No feasible topology for this workload</span>
                      </div>
                      <p style={{ color: '#cbd5e1', fontSize: '0.9rem' }}>
                        Model 1 planned {cl.n} nodes (status: {cl.planning_status}) for task "{wl.task}" at {wl.request_rate_rps} req/s,
                        but the network cannot carry the traffic on any topology ({msg.infeasible.reason}).
                        Reduce the request rate or payload size, or relax the latency target.
                      </p>
                    </div>
                  </div>
                );
              }

              // Bot Successful Pipeline Output
              const { model1, topology, model2, durations } = msg.data;
              const workload = model1?.predicted_workload || {};
              const cluster = model1?.predicted_cluster || {};
              const checks = model1?.resource_checks || {};
              const nodes = cluster?.nodes || [];
              const isFeasible = cluster?.planning_status === 'feasible';
              const topName = topology?.selected_topology || 'none';
              const topMetrics = topology?.candidate_results?.find(c => c.topology === topName) || {};

              return (
                <div key={msg.id} className="message-row bot">
                  <div className="avatar bot-avatar">
                    <Cpu size={18} />
                  </div>

                  <div className="bot-bubble">
                    {/* Header Bar */}
                    <div className="bot-msg-header">
                      <div className="bot-tagline">
                        <CheckCircle2 size={18} color="#10b981" />
                        <span>Autonomous Pipeline Execution Complete</span>
                      </div>
                      <div className="header-badges">
                        <span className="time-badge">
                          Total: {durations?.total_ms ?? '0'} ms
                        </span>
                        <span className="time-badge" style={{ color: '#a5b4fc', borderColor: 'rgba(99, 102, 241, 0.3)' }}>
                          M1: {durations?.model1_ms}ms &bull; Topo: {durations?.topology_ms}ms &bull; M2: {durations?.model2_ms}ms
                        </span>
                      </div>
                    </div>

                    {/* STAGE 1: Workload Recognition & Pi Fleet Planning */}
                    <div className="stage-card">
                      <div className="stage-header">
                        <div className="stage-title-wrap">
                          <span className="stage-number">1</span>
                          <span className="stage-title">Model 1: Workload Recognition & Cluster Sizing</span>
                        </div>
                        <span style={{ 
                          fontSize: '0.74rem', 
                          padding: '3px 10px', 
                          borderRadius: '6px', 
                          background: 'rgba(56, 189, 248, 0.15)', 
                          color: '#38bdf8', 
                          fontFamily: 'monospace', 
                          fontWeight: 700 
                        }}>
                          TASK: {workload.task?.toUpperCase()}
                        </span>
                      </div>

                      <div className="metrics-row">
                        <div className="metric-box">
                          <div className="metric-label">Target Arrival Rate</div>
                          <div className="metric-value">{workload.request_rate_rps} <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>req/s</span></div>
                          <div className="metric-sub">{workload.is_bursty ? `Bursty (x${workload.burst_factor})` : 'Poisson / Steady'}</div>
                        </div>

                        <div className="metric-box">
                          <div className="metric-label">Payload Size</div>
                          <div className="metric-value">{workload.payload_kb} <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>KB</span></div>
                          <div className="metric-sub">Per request unit</div>
                        </div>

                        <div className="metric-box">
                          <div className="metric-label">Cluster Fleet Size</div>
                          <div className="metric-value" style={{ color: '#38bdf8' }}>{cluster.n} <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>Node{cluster.n > 1 ? 's' : ''}</span></div>
                          <div className="metric-sub">{cluster.deployment_mode === 'single_pi' ? 'Single Pi Node' : 'Distributed Cluster'}</div>
                        </div>

                        <div className="metric-box">
                          <div className="metric-label">Active Hardware</div>
                          <div className="metric-value" style={{ fontSize: '0.9rem' }}>{nodes[0]?.model || 'Raspberry Pi'}</div>
                          <div className="metric-sub">{nodes[0]?.cpu_cores} Cores &bull; {nodes[0]?.ram_gb}GB RAM</div>
                        </div>
                      </div>

                      {/* Feasibility Status */}
                      <div className={`feasibility-banner ${isFeasible ? '' : 'overloaded'}`}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          {isFeasible ? <CheckCircle2 size={16} color="#34d399" /> : <AlertTriangle size={16} color="#f87171" />}
                          <span>
                            Physical Feasibility: {isFeasible ? 'All hardware constraints satisfied' : 'Cluster capacity overloaded at max nodes'}
                          </span>
                        </div>
                        <span className={`feasibility-pill ${isFeasible ? '' : 'overloaded'}`}>
                          {cluster.planning_status?.toUpperCase()}
                        </span>
                      </div>

                      {(() => {
                        const prov = workload.input_provenance || {};
                        const assumed = Object.entries(prov).filter(([, v]) => v === 'default').map(([k]) => k.replace(/_/g, ' '));
                        const lowConf = workload.task_confidence?.low_confidence;
                        if (!assumed.length && !lowConf) return null;
                        return (
                          <div className="feasibility-banner overloaded" style={{ marginTop: 8 }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                              <AlertTriangle size={16} color="#fbbf24" />
                              <span>
                                {assumed.length > 0 && <>Assumed defaults (not in your prompt): {assumed.join(', ')}. </>}
                                {lowConf && <>Task type "{workload.task}" is low-confidence (runner-up: {workload.task_confidence.runner_up}).</>}
                              </span>
                            </div>
                          </div>
                        );
                      })()}

                      {/* Expandable Node Table */}
                      <div style={{ marginTop: 10 }}>
                        <button 
                          className="code-btn" 
                          onClick={() => toggleNodeList(msg.id)}
                          style={{ fontSize: '0.74rem' }}
                        >
                          <Layers size={13} />
                          <span>{expandedNodes[msg.id] ? 'Hide Fleet Node Breakdown' : `View All ${nodes.length} Assigned Nodes`}</span>
                        </button>

                        {expandedNodes[msg.id] && (
                          <div style={{ 
                            marginTop: 10, 
                            background: 'rgba(7, 10, 19, 0.8)', 
                            borderRadius: 8, 
                            padding: 10, 
                            overflowX: 'auto',
                            border: '1px solid rgba(255, 255, 255, 0.05)'
                          }}>
                            <table style={{ width: '100%', fontSize: '0.75rem', fontFamily: 'monospace', textAlign: 'left', borderCollapse: 'collapse' }}>
                              <thead>
                                <tr style={{ color: '#94a3b8', borderBottom: '1px solid rgba(255,255,255,0.1)' }}>
                                  <th style={{ padding: '6px 8px' }}>Node</th>
                                  <th style={{ padding: '6px 8px' }}>Model</th>
                                  <th style={{ padding: '6px 8px' }}>CPU</th>
                                  <th style={{ padding: '6px 8px' }}>RAM</th>
                                  <th style={{ padding: '6px 8px' }}>Network</th>
                                  <th style={{ padding: '6px 8px' }}>μ Service Rate</th>
                                </tr>
                              </thead>
                              <tbody>
                                {nodes.map((n, i) => (
                                  <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)', color: '#f1f5f9' }}>
                                    <td style={{ padding: '6px 8px', color: '#38bdf8' }}>{n.node_id}</td>
                                    <td style={{ padding: '6px 8px' }}>{n.model}</td>
                                    <td style={{ padding: '6px 8px' }}>{n.cpu_cores}x {n.cpu_ghz} GHz</td>
                                    <td style={{ padding: '6px 8px' }}>{n.ram_gb} GB</td>
                                    <td style={{ padding: '6px 8px' }}>{n.network_mbps} Mbps</td>
                                    <td style={{ padding: '6px 8px', color: '#34d399' }}>{n.effective_capacity?.toFixed(1) || n.mu}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* STAGE 2: Network Topology Selector & Simulator */}
                    <div className="stage-card">
                      <div className="stage-header">
                        <div className="stage-title-wrap">
                          <span className="stage-number">2</span>
                          <span className="stage-title">Topology Predictor: Network Interconnect Simulator</span>
                        </div>
                        <span style={{ 
                          fontSize: '0.75rem', 
                          padding: '3px 10px', 
                          borderRadius: '6px', 
                          background: 'linear-gradient(90deg, rgba(6, 182, 212, 0.2), rgba(99, 102, 241, 0.2))', 
                          color: '#38bdf8', 
                          border: '1px solid rgba(56, 189, 248, 0.3)',
                          fontWeight: 700 
                        }}>
                          WINNER: {topName.toUpperCase().replace(/_/g, ' ')}
                        </span>
                      </div>

                      <div className="topology-body">
                        {/* Interactive SVG Diagram */}
                        <TopologyVisualizer
                          topology={topName}
                          nodes={nodes}
                          n={cluster.n}
                          graph={topology?.topology_graph}
                        />

                        {/* Topology Metrics */}
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                          <div className="metrics-row" style={{ margin: 0 }}>
                            <div className="metric-box">
                              <div className="metric-label">Mean Path Latency</div>
                              <div className="metric-value">
                                {topMetrics.mean_path_latency_ms ? `${topMetrics.mean_path_latency_ms.toFixed(3)} ms` : 'N/A'}
                              </div>
                            </div>
                            <div className="metric-box">
                              <div className="metric-label">P95 Path Latency</div>
                              <div className="metric-value">
                                {topMetrics.p95_path_latency_ms ? `${topMetrics.p95_path_latency_ms.toFixed(3)} ms` : 'N/A'}
                              </div>
                            </div>
                          </div>

                          <div className="metrics-row" style={{ margin: 0 }}>
                            <div className="metric-box">
                              <div className="metric-label">Load Imbalance</div>
                              <div className="metric-value">
                                {topMetrics.resource_load_imbalance ? topMetrics.resource_load_imbalance.toFixed(4) : '0.000'}
                              </div>
                            </div>
                            <div className="metric-box">
                              <div className="metric-label">Link Overload</div>
                              <div className="metric-value" style={{ color: (topMetrics.overload_fraction || 0) === 0 ? '#34d399' : '#f87171' }}>
                                {topMetrics.overload_fraction !== undefined ? `${(topMetrics.overload_fraction * 100).toFixed(1)}%` : '0%'}
                              </div>
                            </div>
                          </div>

                          {/* Candidate Evaluation Summary */}
                          {topology.candidate_results?.length > 1 && (
                            <div style={{ 
                              background: 'rgba(15, 23, 42, 0.6)', 
                              border: '1px solid rgba(255, 255, 255, 0.05)', 
                              borderRadius: 8, 
                              padding: '8px 12px',
                              fontSize: '0.74rem'
                            }}>
                              <span style={{ color: '#94a3b8' }}>Evaluated Topologies: </span>
                              {topology.candidate_results.map((c, i) => {
                                // topology_cost is null when the candidate was infeasible
                                // (backend sanitizes float('inf') → null before serialization)
                                const isInfeasible = c.feasible === false || c.topology_cost === null;
                                const costLabel = isInfeasible
                                  ? 'Infeasible'
                                  : typeof c.topology_cost === 'number'
                                    ? c.topology_cost.toFixed(3)
                                    : '—';
                                return (
                                  <span
                                    key={i}
                                    style={{
                                      marginRight: 8,
                                      color: c.topology === topName
                                        ? '#38bdf8'
                                        : isInfeasible
                                          ? '#ef4444'
                                          : '#64748b',
                                      fontWeight: c.topology === topName ? '700' : '400'
                                    }}
                                  >
                                    {c.topology} ({costLabel})
                                  </span>
                                );
                              })}
                            </div>
                          )}

                        </div>
                      </div>
                    </div>

                    {/* STAGE 3: Model 2 Load Balancing Optimization */}
                    <div className="stage-card">
                      <div className="stage-header">
                        <div className="stage-title-wrap">
                          <span className="stage-number">3</span>
                          <span className="stage-title">Model 2: Topology-Aware Load Balancer Recommender</span>
                        </div>
                        <span style={{ 
                          fontSize: '0.74rem', 
                          padding: '3px 10px', 
                          borderRadius: '6px', 
                          background: 'rgba(16, 185, 129, 0.15)', 
                          color: '#34d399', 
                          border: '1px solid rgba(16, 185, 129, 0.3)',
                          fontWeight: 700 
                        }}>
                          OPTIMAL ALGORITHM: {model2?.algorithm?.toUpperCase() || 'N/A'}
                        </span>
                      </div>

                      {/* Algorithm Hero Banner */}
                      <div className="algorithm-hero">
                        <div>
                          <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', color: '#a5b4fc', letterSpacing: '0.05em' }}>Recommended Policy</div>
                          <div className="alg-name">
                            {model2?.algorithm === 'rr' && 'Round Robin Router'}
                            {model2?.algorithm === 'lc' && 'Least Connections (JSQ)'}
                            {model2?.algorithm === 'threshold' && 'Adaptive Threshold Router'}
                            {model2?.algorithm === 'ql' && 'Tabular TD Q-Learning Router'}
                            {model2?.algorithm === 'ga' && 'Genetic Algorithm Weight Router'}
                            {model2?.algorithm === 'dqn' && 'Deep Q-Network (Neural MLP) Router'}
                          </div>
                        </div>
                        <div style={{ textAlign: 'right' }}>
                          <div style={{ fontSize: '0.72rem', color: '#94a3b8' }}>Predicted Objective Cost</div>
                          <div style={{ fontSize: '1.25rem', fontWeight: 800, color: '#38bdf8', fontFamily: 'monospace' }}>
                            {model2?.predicted_cost ? model2.predicted_cost.toFixed(4) : 'Optimal'}
                          </div>
                        </div>
                      </div>

                      {/* Tuned Hyperparameters */}
                      {model2?.parameters && Object.keys(model2.parameters).length > 0 && (
                        <div>
                          <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#94a3b8', marginBottom: 6, fontWeight: 600 }}>
                            Tuned Hyperparameters (Cost Surface Argmin):
                          </div>
                          <div className="alg-params-grid">
                            {Object.entries(model2.parameters).map(([k, v]) => (
                              <div key={k} className="param-chip">
                                <span className="param-key">{k}: </span>
                                <span>{typeof v === 'number' ? Number(v.toFixed(4)) : v}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Architecture Explanation */}
                      {model2?.description && (
                        <div className="arch-desc-box">
                          {model2.description}
                        </div>
                      )}

                      {/* STAGE 4: Synthesized Deployable Router Code */}
                      {model2?.code && (
                        <div className="code-container">
                          <div className="code-header">
                            <div className="code-filename">
                              <Code2 size={14} color="#38bdf8" />
                              <span>router_{workload.task || 'lb'}_{model2.algorithm}.py</span>
                              <span style={{ color: '#64748b' }}>&bull; Standalone Python Router Class</span>
                            </div>
                            <div className="code-actions">
                              <button 
                                className="code-btn"
                                onClick={() => handleCopyCode(model2.code, msg.id)}
                              >
                                {copiedId === msg.id ? (
                                  <>
                                    <Check size={13} color="#34d399" />
                                    <span style={{ color: '#34d399' }}>Copied!</span>
                                  </>
                                ) : (
                                  <>
                                    <Copy size={13} />
                                    <span>Copy Code</span>
                                  </>
                                )}
                              </button>
                              <button 
                                className="code-btn"
                                onClick={() => handleDownloadCode(model2.code, workload.task, model2.algorithm)}
                              >
                                <Download size={13} />
                                <span>Download .py</span>
                              </button>
                            </div>
                          </div>
                          <pre className="code-pre">
                            <code>{model2.code}</code>
                          </pre>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}

            {/* LIVE LOADING PIPELINE STEPPER */}
            {isLoading && (
              <div className="message-row bot">
                <div className="avatar bot-avatar">
                  <div className="spinner" />
                </div>
                <div className="bot-bubble loading-card">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 4 }}>
                    <div className="spinner" />
                    <span style={{ fontSize: '0.94rem', fontWeight: 600, color: '#f1f5f9' }}>
                      Executing Autonomous 3-Stage Pipeline...
                    </span>
                  </div>

                  <div className={`loading-step ${loadingPhase >= 1 ? 'active' : ''}`}>
                    <Cpu size={16} />
                    <span>Stage 1: Workload semantic extraction & hardware resource sizing...</span>
                  </div>

                  <div className={`loading-step ${loadingPhase >= 2 ? 'active' : ''}`}>
                    <Network size={16} />
                    <span>Stage 2: Discrete network simulation & topology selection...</span>
                  </div>

                  <div className={`loading-step ${loadingPhase >= 3 ? 'active' : ''}`}>
                    <Sliders size={16} />
                    <span>Stage 3: Load balancer stability classification & code synthesis...</span>
                  </div>
                </div>
              </div>
            )}

            <div ref={chatBottomRef} />
          </div>

          {/* STICKY BOTTOM INPUT (Chat Mode) */}
          <div className="sticky-bottom-bar">
            <div className="sticky-search-wrapper">
              <form 
                className="search-box" 
                onSubmit={(e) => { e.preventDefault(); handleSubmit(); }}
              >
                <input
                  type="text"
                  className="search-input"
                  placeholder="Enter a new workload task (e.g. 'Classify audio clips at 220 clips/s')..."
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  disabled={isLoading}
                  autoFocus
                />
                <button 
                  type="submit" 
                  className="send-button"
                  disabled={!input.trim() || isLoading}
                >
                  <Send size={18} />
                </button>
              </form>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
