import React, { useMemo, useState } from 'react';

/**
 * Renders the network graph the backend actually selected for this cluster.
 * Node positions are laid out here (circular layout), but the EDGES are the
 * real ones returned by TopologyPredictor.predict() in `topology_graph`
 * (ring / star / bus / mesh / hybrid all come out of the same renderer,
 * since the graph shape already encodes which topology it is).
 */
export default function TopologyVisualizer({ topology, nodes = [], n = 0, graph }) {
  const [hovered, setHovered] = useState(null);

  const nodeIds = graph?.nodes?.length ? graph.nodes : (nodes.length ? nodes.map((nd, i) => nd.node_id || `pi${i + 1}`) : Array.from({ length: n || 1 }, (_, i) => `pi${i + 1}`));
  const edges = graph?.edges || [];
  const count = nodeIds.length || 1;

  const size = 280;
  const cx = size / 2;
  const cy = size / 2;
  const radius = count <= 2 ? 50 : Math.min(105, 42 + count * 7);

  const positions = useMemo(() => {
    const map = {};
    nodeIds.forEach((id, i) => {
      // Single node: dead center. Two nodes: side by side (point-to-point).
      if (count === 1) {
        map[id] = { x: cx, y: cy };
        return;
      }
      if (count === 2) {
        map[id] = { x: i === 0 ? cx - 60 : cx + 60, y: cy };
        return;
      }
      const angle = (2 * Math.PI * i) / count - Math.PI / 2;
      map[id] = {
        x: cx + radius * Math.cos(angle),
        y: cy + radius * Math.sin(angle)
      };
    });
    return map;
  }, [nodeIds.join(','), count, radius]);

  // Figure out which node (if any) looks like a star/hybrid hub: the one
  // with the most edges. Purely cosmetic (bigger circle), doesn't affect layout.
  const degree = useMemo(() => {
    const d = {};
    nodeIds.forEach(id => { d[id] = 0; });
    edges.forEach(([a, b]) => {
      if (d[a] !== undefined) d[a] += 1;
      if (d[b] !== undefined) d[b] += 1;
    });
    return d;
  }, [nodeIds.join(','), edges.length]);

  const maxDegree = Math.max(1, ...Object.values(degree));
  const nodeByIdInfo = useMemo(() => {
    const m = {};
    nodes.forEach((nd, i) => { m[nd.node_id || `pi${i + 1}`] = nd; });
    return m;
  }, [nodes]);

  const topoLabel = (topology || 'none').toUpperCase().replace(/_/g, ' ');

  return (
    <div className="topo-viz-wrap">
      <svg
        viewBox={`0 0 ${size} ${size}`}
        width="100%"
        height={size}
        style={{ maxWidth: size, display: 'block', margin: '0 auto' }}
      >
        <defs>
          <radialGradient id="nodeGradHub" cx="35%" cy="35%" r="70%">
            <stop offset="0%" stopColor="#7dd3fc" />
            <stop offset="100%" stopColor="#0ea5e9" />
          </radialGradient>
          <radialGradient id="nodeGradLeaf" cx="35%" cy="35%" r="70%">
            <stop offset="0%" stopColor="#a5b4fc" />
            <stop offset="100%" stopColor="#6366f1" />
          </radialGradient>
        </defs>

        {/* Edges */}
        {edges.map(([a, b], i) => {
          const pa = positions[a];
          const pb = positions[b];
          if (!pa || !pb) return null;
          const isHighlighted = hovered && (hovered === a || hovered === b);
          return (
            <line
              key={i}
              x1={pa.x}
              y1={pa.y}
              x2={pb.x}
              y2={pb.y}
              stroke={isHighlighted ? '#38bdf8' : 'rgba(148, 163, 184, 0.35)'}
              strokeWidth={isHighlighted ? 2 : 1.25}
            />
          );
        })}

        {/* Nodes */}
        {nodeIds.map((id) => {
          const p = positions[id];
          if (!p) return null;
          const isHub = degree[id] === maxDegree && maxDegree > 1 && count > 2;
          const r = isHub ? 16 : 11;
          const info = nodeByIdInfo[id];
          return (
            <g
              key={id}
              onMouseEnter={() => setHovered(id)}
              onMouseLeave={() => setHovered(null)}
              style={{ cursor: 'pointer' }}
            >
              <circle
                cx={p.x}
                cy={p.y}
                r={r}
                fill={isHub ? 'url(#nodeGradHub)' : 'url(#nodeGradLeaf)'}
                stroke={hovered === id ? '#f1f5f9' : 'rgba(15, 23, 42, 0.6)'}
                strokeWidth={hovered === id ? 2 : 1}
              />
              <text
                x={p.x}
                y={p.y + r + 12}
                textAnchor="middle"
                fontSize="9"
                fontFamily="monospace"
                fill="#94a3b8"
              >
                {id}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="topo-viz-caption">
        <span className="topo-viz-badge">{topoLabel}</span>
        <span style={{ color: '#64748b' }}>
          {count} node{count !== 1 ? 's' : ''} &bull; {edges.length} link{edges.length !== 1 ? 's' : ''}
        </span>
        {hovered && nodeByIdInfo[hovered] && (
          <span style={{ color: '#38bdf8', fontFamily: 'monospace' }}>
            {hovered}: {nodeByIdInfo[hovered].model || '—'}
          </span>
        )}
      </div>
    </div>
  );
}
