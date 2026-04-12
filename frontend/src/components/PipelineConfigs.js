import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  CubeIcon,
  CpuChipIcon,
  ArrowsRightLeftIcon,
  AdjustmentsHorizontalIcon,
  SparklesIcon,
} from '@heroicons/react/24/outline';
import { getPipelineConfigs } from '../services/api';

// ── Static fallback shown while API loads or if backend is offline ─────────────
const DEFAULT_CONFIGS = [
  {
    name: 'pipeline_a_baseline',
    description: 'Baseline: dense cosine retrieval, fixed chunking (control)',
    chunk_size: 512,
    chunk_overlap: 50,
    embedding_model: 'nomic-embed-text',
    reranking_enabled: false,
    top_k: 5,
    retrieval_strategy: 'dense',
  },
  {
    name: 'pipeline_b_hybrid',
    description: 'Hybrid: BM25 + dense fusion via Reciprocal Rank Fusion',
    chunk_size: 512,
    chunk_overlap: 50,
    embedding_model: 'nomic-embed-text',
    reranking_enabled: false,
    top_k: 5,
    retrieval_strategy: 'hybrid',
  },
  {
    name: 'pipeline_c_hyde',
    description: 'HyDE: hypothetical-document query expansion + dense retrieval',
    chunk_size: 512,
    chunk_overlap: 50,
    embedding_model: 'nomic-embed-text',
    reranking_enabled: false,
    top_k: 5,
    retrieval_strategy: 'hyde',
  },
  {
    name: 'pipeline_d_multiquery',
    description: 'Multi-query: N query variants + hybrid search + FlashRank reranking',
    chunk_size: 512,
    chunk_overlap: 50,
    embedding_model: 'nomic-embed-text',
    reranking_enabled: true,
    top_k: 5,
    retrieval_strategy: 'multiquery',
  },
];

// ── Per-pipeline visual config ─────────────────────────────────────────────────
const PIPELINE_META = {
  pipeline_a_baseline: {
    label: 'A — Baseline',
    badge: 'Control',
    bg: 'bg-blue-50',
    border: 'border-blue-200',
    accent: 'text-blue-600',
    badgeBg: 'bg-blue-100 text-blue-700',
    Icon: CubeIcon,
    tag: 'Dense',
  },
  pipeline_b_hybrid: {
    label: 'B — Hybrid',
    badge: 'Best Practice',
    bg: 'bg-violet-50',
    border: 'border-violet-200',
    accent: 'text-violet-600',
    badgeBg: 'bg-violet-100 text-violet-700',
    Icon: ArrowsRightLeftIcon,
    tag: 'BM25 + Dense',
  },
  pipeline_c_hyde: {
    label: 'C — HyDE',
    badge: '2023+ Technique',
    bg: 'bg-amber-50',
    border: 'border-amber-200',
    accent: 'text-amber-600',
    badgeBg: 'bg-amber-100 text-amber-700',
    Icon: SparklesIcon,
    tag: 'Query Expansion',
  },
  pipeline_d_multiquery: {
    label: 'D — Multi-query',
    badge: 'Highest Recall',
    bg: 'bg-emerald-50',
    border: 'border-emerald-200',
    accent: 'text-emerald-600',
    badgeBg: 'bg-emerald-100 text-emerald-700',
    Icon: CpuChipIcon,
    tag: 'Multi-query + Rerank',
  },
};

const fallback = (name) =>
  PIPELINE_META[name] || {
    label: name,
    badge: '',
    bg: 'bg-gray-50',
    border: 'border-gray-200',
    accent: 'text-gray-600',
    badgeBg: 'bg-gray-100 text-gray-700',
    Icon: CubeIcon,
    tag: '',
  };

// ── Component ──────────────────────────────────────────────────────────────────
const PipelineConfigs = () => {
  const [configs, setConfigs] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getPipelineConfigs()
      .then((data) => setConfigs(data.pipelines || DEFAULT_CONFIGS))
      .catch(() => setConfigs(DEFAULT_CONFIGS))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {[1, 2, 3, 4].map((i) => (
          <div
            key={i}
            className="bg-white rounded-2xl p-5 border border-gray-100 shadow-sm animate-pulse"
          >
            <div className="h-10 w-10 bg-gray-200 rounded-xl mb-4" />
            <div className="h-5 bg-gray-200 rounded w-24 mb-2" />
            <div className="h-4 bg-gray-200 rounded w-full mb-4" />
            <div className="space-y-2">
              {[1, 2, 3, 4].map((j) => (
                <div key={j} className="h-4 bg-gray-100 rounded" />
              ))}
            </div>
          </div>
        ))}
      </div>
    );
  }

  return (
    <div>
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="text-center mb-8"
      >
        <h2 className="text-2xl font-bold text-gray-900 mb-2">
          4 Modern RAG Strategies
        </h2>
        <p className="text-gray-500 max-w-xl mx-auto">
          Each pipeline uses a fundamentally different retrieval technique —
          from a dense baseline to HyDE query expansion and multi-query fusion.
        </p>
      </motion.div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {configs.map((config, index) => {
          const meta = fallback(config.name);
          const { Icon } = meta;

          return (
            <motion.div
              key={config.name}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.1 + index * 0.1 }}
              className={`rounded-2xl p-5 border ${meta.bg} ${meta.border} shadow-sm hover:shadow-md hover:-translate-y-0.5 transition-all`}
            >
              {/* Icon + badge */}
              <div className="flex items-start justify-between mb-4">
                <div className={`w-10 h-10 rounded-xl bg-white/70 flex items-center justify-center shadow-sm`}>
                  <Icon className={`w-5 h-5 ${meta.accent}`} />
                </div>
                {meta.badge && (
                  <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${meta.badgeBg}`}>
                    {meta.badge}
                  </span>
                )}
              </div>

              <h3 className="text-base font-semibold text-gray-900 mb-1">
                {meta.label}
              </h3>
              <p className="text-xs text-gray-500 mb-4 leading-relaxed">
                {config.description}
              </p>

              {/* Stats */}
              <div className="space-y-2 text-xs">
                <Row
                  label="Retrieval"
                  value={
                    <span className={`font-semibold ${meta.accent}`}>
                      {meta.tag || config.retrieval_strategy || 'dense'}
                    </span>
                  }
                />
                <Row label="Chunk size" value={`${config.chunk_size} chars`} />
                <Row label="Top-K" value={config.top_k} />
                <Row
                  label="Reranking"
                  value={
                    <span
                      className={
                        config.reranking_enabled
                          ? 'text-emerald-600 font-medium'
                          : 'text-gray-400'
                      }
                    >
                      {config.reranking_enabled ? 'FlashRank' : 'Off'}
                    </span>
                  }
                />
              </div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
};

const Row = ({ label, value }) => (
  <div className="flex items-center justify-between">
    <span className="text-gray-400">{label}</span>
    <span className="text-gray-700">{value}</span>
  </div>
);

export default PipelineConfigs;
