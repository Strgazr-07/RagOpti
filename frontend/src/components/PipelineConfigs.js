import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  CubeIcon,
  CpuChipIcon,
  ArrowsRightLeftIcon,
  AdjustmentsHorizontalIcon
} from '@heroicons/react/24/outline';
import { getPipelineConfigs } from '../services/api';

const PipelineConfigs = () => {
  const [configs, setConfigs] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchConfigs = async () => {
      try {
        const data = await getPipelineConfigs();
        setConfigs(data.pipelines || []);
      } catch (error) {
        // Use default configs if API not available
        setConfigs([
          {
            name: 'pipeline_a_small_chunks',
            description: 'Small chunks (256), OpenAI small embeddings, no reranking',
            chunk_size: 256,
            chunk_overlap: 25,
            embedding_model: 'text-embedding-3-small',
            reranking_enabled: false,
            top_k: 5
          },
          {
            name: 'pipeline_b_large_chunks',
            description: 'Large chunks (1024), OpenAI small embeddings, no reranking',
            chunk_size: 1024,
            chunk_overlap: 100,
            embedding_model: 'text-embedding-3-small',
            reranking_enabled: false,
            top_k: 3
          },
          {
            name: 'pipeline_c_reranking',
            description: 'Medium chunks (512), OpenAI large embeddings, with reranking',
            chunk_size: 512,
            chunk_overlap: 50,
            embedding_model: 'text-embedding-3-large',
            reranking_enabled: true,
            top_k: 5
          },
          {
            name: 'pipeline_d_hybrid',
            description: 'Medium chunks (512), Cohere embeddings, with reranking',
            chunk_size: 512,
            chunk_overlap: 100,
            embedding_model: 'cohere-embed-v3',
            reranking_enabled: true,
            top_k: 4
          }
        ]);
      } finally {
        setLoading(false);
      }
    };

    fetchConfigs();
  }, []);

  const pipelineColors = {
    'pipeline_a_small_chunks': { bg: 'bg-blue-100', text: 'text-blue-600' },
    'pipeline_b_large_chunks': { bg: 'bg-red-100', text: 'text-red-600' },
    'pipeline_c_reranking': { bg: 'bg-yellow-100', text: 'text-yellow-600' },
    'pipeline_d_hybrid': { bg: 'bg-green-100', text: 'text-green-600' },
  };

  const pipelineLabels = {
    'pipeline_a_small_chunks': 'Pipeline A',
    'pipeline_b_large_chunks': 'Pipeline B',
    'pipeline_c_reranking': 'Pipeline C',
    'pipeline_d_hybrid': 'Pipeline D',
  };

  if (loading) {
    return (
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="bg-white rounded-2xl p-5 border border-gray-100 shadow-sm animate-pulse">
            <div className="h-10 w-10 bg-gray-200 rounded-xl mb-4" />
            <div className="h-5 bg-gray-200 rounded w-24 mb-2" />
            <div className="h-4 bg-gray-200 rounded w-full mb-4" />
            <div className="space-y-2">
              <div className="h-4 bg-gray-100 rounded" />
              <div className="h-4 bg-gray-100 rounded" />
              <div className="h-4 bg-gray-100 rounded" />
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
        <h2 className="text-2xl font-bold text-gray-900 mb-2">4 RAG Strategies</h2>
        <p className="text-gray-500">
          Each pipeline uses a different configuration
        </p>
      </motion.div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {configs.map((config, index) => {
          const colors = pipelineColors[config.name] || pipelineColors['pipeline_a_small_chunks'];
          const label = pipelineLabels[config.name] || config.name;

          return (
            <motion.div
              key={config.name}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.1 + index * 0.1 }}
              className="bg-white rounded-2xl p-5 border border-gray-100 shadow-sm hover:shadow-md hover:-translate-y-0.5 transition-all"
            >
              <div className={`w-10 h-10 rounded-xl ${colors.bg} flex items-center justify-center mb-4`}>
                <CubeIcon className={`w-5 h-5 ${colors.text}`} />
              </div>

              <h3 className={`text-lg font-semibold text-gray-900 mb-1`}>{label}</h3>
              <p className="text-sm text-gray-500 mb-4">{config.description}</p>

              <div className="space-y-2.5 text-sm">
                <div className="flex items-center justify-between">
                  <span className="text-gray-500 flex items-center gap-1.5">
                    <AdjustmentsHorizontalIcon className="w-4 h-4" />
                    <span>Chunk</span>
                  </span>
                  <span className="text-gray-700 font-medium">{config.chunk_size}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-gray-500 flex items-center gap-1.5">
                    <CpuChipIcon className="w-4 h-4" />
                    <span>Embedding</span>
                  </span>
                  <span className="text-gray-700 font-medium text-xs">{config.embedding_model.split('-').slice(-2).join('-')}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-gray-500 flex items-center gap-1.5">
                    <ArrowsRightLeftIcon className="w-4 h-4" />
                    <span>Reranking</span>
                  </span>
                  <span className={`font-medium ${config.reranking_enabled ? 'text-green-600' : 'text-gray-400'}`}>
                    {config.reranking_enabled ? 'Yes' : 'No'}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-gray-500">Top-K</span>
                  <span className="text-gray-700 font-medium">{config.top_k}</span>
                </div>
              </div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
};

export default PipelineConfigs;
