import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Cell
} from 'recharts';
import {
  TrophyIcon,
  SparklesIcon,
  ClockIcon,
  CurrencyDollarIcon,
  ArrowRightIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  CheckCircleIcon,
  StarIcon,
  QuestionMarkCircleIcon,
  BeakerIcon,
  HandThumbUpIcon,
} from '@heroicons/react/24/outline';
import HelpTooltip from './HelpTooltip';
import CustomPipelineBuilder from './CustomPipelineBuilder';
import { recordPreference } from '../services/api';

const PIPELINE_COLORS = {
  // v2 names
  'pipeline_a_baseline':   '#3b82f6',
  'pipeline_b_hybrid':     '#8b5cf6',
  'pipeline_c_hyde':       '#f59e0b',
  'pipeline_d_multiquery': '#10b981',
  // legacy
  'pipeline_a_balanced': '#3b82f6',
  'pipeline_b_large_context': '#8b5cf6',
  'pipeline_c_reranking': '#f59e0b',
  'pipeline_d_hybrid': '#10b981',
  'pipeline_a_small_chunks': '#3b82f6',
  'pipeline_b_large_chunks': '#8b5cf6',
  'pipeline_a': '#3b82f6',
  'pipeline_b': '#8b5cf6',
  'pipeline_c': '#f59e0b',
  'pipeline_d': '#10b981',
};

const PIPELINE_LABELS = {
  // v2 names
  'pipeline_a_baseline':   'A — Baseline',
  'pipeline_b_hybrid':     'B — Hybrid',
  'pipeline_c_hyde':       'C — HyDE',
  'pipeline_d_multiquery': 'D — Multi-query',
  // legacy
  'pipeline_a_balanced': 'Pipeline A',
  'pipeline_b_large_context': 'Pipeline B',
  'pipeline_c_reranking': 'Pipeline C',
  'pipeline_d_hybrid': 'Pipeline D',
  'pipeline_a_small_chunks': 'Pipeline A',
  'pipeline_b_large_chunks': 'Pipeline B',
  'pipeline_a': 'Pipeline A',
  'pipeline_b': 'Pipeline B',
  'pipeline_c': 'Pipeline C',
  'pipeline_d': 'Pipeline D',
};

const PIPELINE_DESCRIPTIONS = {
  // v2 names
  'pipeline_a_baseline':   'Dense Retrieval',
  'pipeline_b_hybrid':     'BM25 + Dense Fusion',
  'pipeline_c_hyde':       'HyDE Query Expansion',
  'pipeline_d_multiquery': 'Multi-query + Reranking',
  // legacy
  'pipeline_a_balanced': 'Balanced Chunks',
  'pipeline_b_large_context': 'Large Context',
  'pipeline_c_reranking': 'With Reranking',
  'pipeline_d_hybrid': 'Hybrid Approach',
  'pipeline_a_small_chunks': 'Small Chunks',
  'pipeline_b_large_chunks': 'Large Chunks',
  'pipeline_a': 'Balanced Chunks',
  'pipeline_b': 'Large Context',
  'pipeline_c': 'With Reranking',
  'pipeline_d': 'Hybrid Approach',
};

// Helper function to get pipeline info with fallbacks
const getPipelineColor = (name) => PIPELINE_COLORS[name] || '#6b7280';
const getPipelineLabel = (name) => PIPELINE_LABELS[name] || name?.replace(/_/g, ' ').replace(/pipeline/i, 'Pipeline') || 'Unknown';
const getPipelineDescription = (name) => PIPELINE_DESCRIPTIONS[name] || '';

const ResultsDashboard = ({ results, onNewQuery, sessionId }) => {
  const [expandedPipeline, setExpandedPipeline] = useState(null);
  const [selectedQueryIndex, setSelectedQueryIndex] = useState(0);
  const [showCustomBuilder, setShowCustomBuilder] = useState(false);
  const [preferredPipeline, setPreferredPipeline] = useState(null);
  const [preferenceMessage, setPreferenceMessage] = useState(null);
  
  // Early return if no results
  if (!results) {
    return (
      <div className="max-w-6xl mx-auto text-center py-12">
        <p className="text-gray-500">No results to display</p>
      </div>
    );
  }
  
  // Check if this is a batch result or single query result
  const isBatchResult = results?.query_results && Array.isArray(results.query_results);
  
  // Get the current query result based on selection
  const currentQueryResult = isBatchResult 
    ? (results.query_results[selectedQueryIndex] || results.query_results[0])
    : results;
  
  const queryList = isBatchResult 
    ? (results.query_results || []).map(qr => qr?.query || '')
    : [results?.query || ''];

  // Get the current results array - ensure it's always an array
  const currentResults = Array.isArray(currentQueryResult?.results) ? currentQueryResult.results : [];
  const currentRecommendation = currentQueryResult?.recommendation;
  
  // Filter out any null/undefined or error results
  const validResults = currentResults.filter(r => r && r.pipeline_name && r.scores);
  
  // For batch results, use the best_pipeline from aggregated data
  const bestOverall = isBatchResult 
    ? results.best_pipeline 
    : currentRecommendation?.best_overall;
  
  const bestPipelineResult = isBatchResult && results.best_pipeline
    ? validResults.find(r => r.pipeline_name === results.best_pipeline.name)
    : validResults.find(r => r.pipeline_name === bestOverall?.pipeline);

  // Prepare chart data - use aggregated averages for batch, or current results for single.
  // The v2 backend sends plain score keys (relevance, overall, …) NOT avg_relevance / overall_score.
  const chartResults = isBatchResult && results.pipeline_averages
    ? Object.entries(results.pipeline_averages).map(([name, scores]) => ({
        pipeline_name: name,
        scores: {
          relevance:    Number(scores?.relevance    ?? scores?.avg_relevance    ?? 0),
          coherence:    Number(scores?.coherence    ?? scores?.avg_coherence    ?? 0),
          accuracy:     Number(scores?.accuracy     ?? scores?.avg_accuracy     ?? 0),
          completeness: Number(scores?.completeness ?? scores?.avg_completeness ?? 0),
          overall:      Number(scores?.overall      ?? scores?.overall_score    ?? 0),
        },
        latency_ms: Number(scores?.avg_latency_ms ?? 0),
      }))
    : validResults;

  // If no valid results, show error message
  if (validResults.length === 0 && (!isBatchResult || !results.pipeline_averages)) {
    return (
      <div className="max-w-6xl mx-auto text-center py-12">
        <div className="bg-red-50 border border-red-200 rounded-lg p-6">
          <p className="text-red-600 font-medium">All pipelines failed to process the query.</p>
          <p className="text-gray-500 mt-2">Please check the backend logs for errors.</p>
          <button
            onClick={onNewQuery}
            className="mt-4 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700"
          >
            Try Again
          </button>
        </div>
      </div>
    );
  }

  // ---------- Chart data (all values MUST be JS numbers, never strings) ----------

  // Helper: safely convert a score to a 0-100 number
  const pct = (v) => Math.round(Number(v || 0) * 100);

  // Radar: one entry per metric, each entry has { metric, pipeline_a_baseline: 72, … }
  const RADAR_METRICS = ['accuracy', 'relevance', 'completeness', 'coherence', 'groundedness', 'faithfulness'];
  const radarData = RADAR_METRICS
    .filter(m => chartResults.some(r => r.scores?.[m] !== undefined))   // only include metrics present in data
    .map(metric => {
      const entry = { metric: metric.charAt(0).toUpperCase() + metric.slice(1) };
      chartResults.forEach(r => {
        entry[r.pipeline_name] = pct(r.scores?.[metric]);
      });
      return entry;
    });

  // Bar: one entry per pipeline, sorted best → worst
  const barData = chartResults
    .filter(r => r?.scores)
    .map(r => ({
      name: getPipelineLabel(r.pipeline_name),
      score: pct(r.scores?.overall),
      pipelineName: r.pipeline_name,
    }))
    .sort((a, b) => b.score - a.score);

  // Debug (remove after verifying charts work)
  console.log('[Charts] radarData', radarData, 'barData', barData);

  const sortedResults = [...(currentResults || [])]
    .filter(r => r && r.scores)
    .sort((a, b) => (b.scores?.overall || 0) - (a.scores?.overall || 0));

  const toggleExpand = (pipelineName) => {
    setExpandedPipeline(expandedPipeline === pipelineName ? null : pipelineName);
  };

  // Handle "I prefer this" button click
  const handlePreferPipeline = async (pipelineName) => {
    if (!sessionId) return;
    
    const query = currentQueryResult?.query || results?.query || '';
    try {
      await recordPreference(sessionId, query, pipelineName);
      setPreferredPipeline(pipelineName);
      setPreferenceMessage(`Recorded preference for ${getPipelineLabel(pipelineName)}`);
      setTimeout(() => setPreferenceMessage(null), 3000);
    } catch (err) {
      console.error('Failed to record preference:', err);
    }
  };

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="text-center"
      >
        <h1 className="text-3xl font-bold text-gray-900 mb-2">Results</h1>
        {isBatchResult ? (
          <p className="text-gray-500">
            Analyzed <span className="text-gray-700 font-medium">{results.total_queries} queries</span> across all pipelines
          </p>
        ) : (
          <p className="text-gray-500">
            Query: <span className="text-gray-700 font-medium">"{currentQueryResult?.query || results.query}"</span>
          </p>
        )}
      </motion.div>

      {/* Query Selector for Batch Results */}
      {isBatchResult && queryList.length > 1 && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.05 }}
          className="bg-white rounded-2xl p-4 shadow-sm border border-gray-100"
        >
          <div className="flex items-center gap-3 mb-3">
            <span className="text-sm font-medium text-gray-700">View results for query:</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {queryList.map((query, index) => (
              <button
                key={index}
                onClick={() => setSelectedQueryIndex(index)}
                className={`px-4 py-2 rounded-full text-sm font-medium transition-all ${
                  selectedQueryIndex === index
                    ? 'bg-blue-500 text-white'
                    : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
                }`}
              >
                Q{index + 1}: {query.length > 30 ? query.substring(0, 30) + '...' : query}
              </button>
            ))}
          </div>
        </motion.div>
      )}

      {/* Aggregated Best Pipeline Card for Batch Results */}
      {isBatchResult && results.best_pipeline && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="bg-gradient-to-r from-purple-500 to-indigo-600 rounded-2xl p-6 shadow-lg text-white"
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <div className="w-14 h-14 rounded-xl bg-white/20 backdrop-blur flex items-center justify-center">
                <TrophyIcon className="w-8 h-8 text-white" />
              </div>
              <div>
                <p className="text-sm font-medium text-white/80">OVERALL BEST PIPELINE</p>
                <h2 className="text-2xl font-bold">
                  {getPipelineLabel(results.best_pipeline.name)}
                </h2>
                <p className="text-sm text-white/70">{getPipelineDescription(results.best_pipeline.name)}</p>
              </div>
            </div>
            <div className="text-right">
              <div className="text-4xl font-bold">
                {((results.best_pipeline.scores?.overall ?? 0) * 100).toFixed(0)}%
              </div>
              <p className="text-sm text-white/80">Average Score</p>
            </div>
          </div>
          <div className="mt-4 pt-4 border-t border-white/20 grid grid-cols-2 md:grid-cols-4 gap-4">
            <div>
              <p className="text-xs text-white/60">Avg Relevance</p>
              <p className="text-lg font-semibold">{((results.best_pipeline.scores?.relevance ?? 0) * 100).toFixed(0)}%</p>
            </div>
            <div>
              <p className="text-xs text-white/60">Avg Coherence</p>
              <p className="text-lg font-semibold">{((results.best_pipeline.scores?.coherence ?? 0) * 100).toFixed(0)}%</p>
            </div>
            <div>
              <p className="text-xs text-white/60">Avg Accuracy</p>
              <p className="text-lg font-semibold">{((results.best_pipeline.scores?.accuracy ?? 0) * 100).toFixed(0)}%</p>
            </div>
            <div>
              <p className="text-xs text-white/60">Avg Latency</p>
              <p className="text-lg font-semibold">{(results.best_pipeline.scores?.avg_latency_ms ?? 0).toFixed(0)}ms</p>
            </div>
          </div>
        </motion.div>
      )}

      {/* Best Answer Card - Hero Section */}
      {bestPipelineResult && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="bg-white rounded-2xl shadow-sm border border-gray-100 overflow-hidden"
        >
          {/* Winner Badge Header */}
          <div className="bg-gradient-to-r from-green-500 to-emerald-600 px-6 py-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-white/20 backdrop-blur flex items-center justify-center">
                  <TrophyIcon className="w-5 h-5 text-white" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-semibold text-white/90">{isBatchResult ? 'BEST FOR SELECTED QUERY' : 'BEST RESULT'}</span>
                    <StarIcon className="w-4 h-4 text-yellow-300 fill-yellow-300" />
                  </div>
                  <p className="text-white font-semibold">
                    {PIPELINE_LABELS[bestPipelineResult.pipeline_name]} • {PIPELINE_DESCRIPTIONS[bestPipelineResult.pipeline_name]}
                  </p>
                </div>
              </div>
              <div className="text-right">
                <div className="text-3xl font-bold text-white">
                  {isBatchResult && results.best_pipeline?.scores?.overall_score
                    ? (results.best_pipeline.scores.overall_score * 100).toFixed(0)
                    : bestOverall?.score 
                      ? (bestOverall.score * 100).toFixed(0) 
                      : bestPipelineResult?.scores?.overall 
                        ? (bestPipelineResult.scores.overall * 100).toFixed(0)
                        : 'N/A'}%
                </div>
                <p className="text-sm text-white/80">Overall Score</p>
              </div>
            </div>
          </div>

          {/* Answer Content */}
          <div className="p-6">
            <div className="flex items-start gap-3 mb-4">
              <div className="w-8 h-8 rounded-lg bg-green-100 flex items-center justify-center flex-shrink-0 mt-1">
                <CheckCircleIcon className="w-4 h-4 text-green-600" />
              </div>
              <div>
                <h3 className="font-semibold text-gray-900 mb-1">Answer</h3>
                <p className="text-gray-600 leading-relaxed whitespace-pre-wrap">
                  {bestPipelineResult.response}
                </p>
              </div>
            </div>

            {/* Metrics Row */}
            <div className="flex items-center gap-6 pt-4 border-t border-gray-100 text-sm text-gray-500">
              <div className="flex items-center gap-1.5">
                <ClockIcon className="w-4 h-4" />
                <span>{bestPipelineResult.latency_ms.toFixed(0)}ms</span>
              </div>
              <div className="flex items-center gap-1.5">
                <SparklesIcon className="w-4 h-4" />
                <span>{bestPipelineResult.token_count || 'N/A'} tokens</span>
              </div>
              <div className="flex items-center gap-1.5">
                <CurrencyDollarIcon className="w-4 h-4" />
                <span>${bestPipelineResult.cost_estimate?.toFixed(4) || '0.00'}</span>
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {/* Charts Section */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Radar Chart */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="bg-white rounded-2xl p-6 shadow-sm border border-gray-100"
        >
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-semibold text-gray-900">Quality Comparison</h3>
            <HelpTooltip 
              title="Quality Metrics"
              content="This radar chart shows how each pipeline performs across different quality dimensions: accuracy, relevance, coherence, completeness, and groundedness."
              position="left"
            />
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid stroke="#e5e7eb" />
                <PolarAngleAxis dataKey="metric" tick={{ fill: '#6b7280', fontSize: 12 }} />
                <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: '#9ca3af', fontSize: 10 }} />
                {(chartResults || []).map((result) => (
                  <Radar
                    key={result.pipeline_name}
                    name={getPipelineLabel(result.pipeline_name)}
                    dataKey={result.pipeline_name}
                    stroke={getPipelineColor(result.pipeline_name)}
                    fill={getPipelineColor(result.pipeline_name)}
                    fillOpacity={0.15}
                    strokeWidth={2}
                  />
                ))}
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#fff',
                    border: '1px solid #e5e7eb',
                    borderRadius: '12px',
                    boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)',
                  }}
                  formatter={(value) => [`${value}%`, '']}
                />
              </RadarChart>
            </ResponsiveContainer>
          </div>
          {/* Legend */}
          <div className="flex flex-wrap justify-center gap-4 mt-4">
            {(validResults || []).map((result) => (
              <div key={result.pipeline_name} className="flex items-center gap-2">
                <div 
                  className="w-3 h-3 rounded-full" 
                  style={{ backgroundColor: getPipelineColor(result.pipeline_name) }}
                />
                <span className="text-sm text-gray-600">{getPipelineLabel(result.pipeline_name)}</span>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Bar Chart */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="bg-white rounded-2xl p-6 shadow-sm border border-gray-100"
        >
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-semibold text-gray-900">Overall Ranking</h3>
            <HelpTooltip 
              title="Overall Score"
              content="The overall score combines all quality metrics into a single number. Higher is better. The winning pipeline has the highest overall score."
              position="left"
            />
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} layout="vertical" margin={{ left: 10, right: 20, top: 4, bottom: 4 }}>
                <XAxis type="number" domain={[0, 100]} tick={{ fill: '#6b7280', fontSize: 12 }} />
                <YAxis dataKey="name" type="category" tick={{ fill: '#374151', fontSize: 12, fontWeight: 500 }} width={120} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#fff',
                    border: '1px solid #e5e7eb',
                    borderRadius: '12px',
                    boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)',
                  }}
                  formatter={(value) => [`${value}%`, 'Score']}
                />
                <Bar dataKey="score" radius={[0, 6, 6, 0]} fill="#3b82f6" minPointSize={5}>
                  {barData.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={getPipelineColor(entry.pipelineName)}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </motion.div>
      </div>

      {/* Detailed Results Section */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.4 }}
      >
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-gray-900">All Pipeline Results</h3>
          <HelpTooltip 
            title="Pipeline Details"
            content="Click on any pipeline to see its full response and configuration details. Each pipeline uses different settings for chunking, embeddings, and retrieval."
            position="left"
          />
        </div>
        <div className="space-y-3">
          {sortedResults.map((result, index) => (
            <motion.div
              key={result.pipeline_name}
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.1 * index }}
              className="bg-white rounded-xl border border-gray-100 shadow-sm hover:shadow-md transition-shadow overflow-hidden"
            >
              <div
                className="flex items-center justify-between p-4 cursor-pointer"
                onClick={() => toggleExpand(result.pipeline_name)}
              >
                <div className="flex items-center gap-4">
                  <div className="flex items-center gap-3">
                    <span className="text-xl font-bold text-gray-300">#{index + 1}</span>
                    {index === 0 && (
                      <TrophyIcon className="w-5 h-5 text-yellow-500" />
                    )}
                  </div>
                  <div className="flex items-center gap-3">
                    <div
                      className="w-3 h-3 rounded-full"
                      style={{ backgroundColor: getPipelineColor(result.pipeline_name) }}
                    />
                    <div>
                      <h4 className="font-semibold text-gray-900">
                        {getPipelineLabel(result.pipeline_name)}
                      </h4>
                      <p className="text-sm text-gray-500">
                        {getPipelineDescription(result.pipeline_name)}
                      </p>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-6">
                  <div className="hidden sm:flex items-center gap-4 text-sm text-gray-500">
                    <div className="flex items-center gap-1">
                      <SparklesIcon className="w-4 h-4" />
                      <span className="font-semibold text-gray-900">{(result.scores.overall * 100).toFixed(1)}%</span>
                    </div>
                    <div className="flex items-center gap-1">
                      <ClockIcon className="w-4 h-4" />
                      <span>{result.latency_ms.toFixed(0)}ms</span>
                    </div>
                  </div>
                  {expandedPipeline === result.pipeline_name ? (
                    <ChevronUpIcon className="w-5 h-5 text-gray-400" />
                  ) : (
                    <ChevronDownIcon className="w-5 h-5 text-gray-400" />
                  )}
                </div>
              </div>

              {/* Expanded Content */}
              {expandedPipeline === result.pipeline_name && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="px-4 pb-4 border-t border-gray-100"
                >
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-4">
                    {/* Scores */}
                    <div>
                      <h5 className="text-sm font-medium text-gray-700 mb-3">Quality Scores</h5>
                      <div className="space-y-3">
                        {Object.entries(result.scores)
                          .filter(([key]) => key !== 'overall')
                          .map(([key, value]) => (
                            <div key={key}>
                              <div className="flex justify-between text-sm mb-1">
                                <span className="text-gray-600 capitalize">{key}</span>
                                <span className="font-medium text-gray-900">{(value * 100).toFixed(1)}%</span>
                              </div>
                              <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
                                <div
                                  className="h-full rounded-full transition-all duration-500"
                                  style={{
                                    width: `${value * 100}%`,
                                    backgroundColor: getPipelineColor(result.pipeline_name),
                                  }}
                                />
                              </div>
                            </div>
                          ))}
                      </div>
                    </div>

                    {/* Response */}
                    <div>
                      <h5 className="text-sm font-medium text-gray-700 mb-3">Response</h5>
                      <div className="p-4 rounded-xl bg-gray-50 border border-gray-100 max-h-48 overflow-y-auto scrollbar-thin">
                        <p className="text-sm text-gray-700 whitespace-pre-wrap">
                          {result.response}
                        </p>
                      </div>
                    </div>
                  </div>

                  {/* Config Tags */}
                  <div className="mt-4 pt-4 border-t border-gray-100">
                    <h5 className="text-sm font-medium text-gray-700 mb-2">Configuration</h5>
                    <div className="flex flex-wrap gap-2">
                      <span className="px-3 py-1 rounded-full bg-gray-100 text-xs font-medium text-gray-600">
                        Chunk: {result.strategy?.chunk_size}
                      </span>
                      <span className="px-3 py-1 rounded-full bg-gray-100 text-xs font-medium text-gray-600">
                        Overlap: {result.strategy?.chunk_overlap}
                      </span>
                      <span className="px-3 py-1 rounded-full bg-gray-100 text-xs font-medium text-gray-600">
                        Reranking: {result.strategy?.reranking_enabled ? 'Yes' : 'No'}
                      </span>
                      <span className="px-3 py-1 rounded-full bg-gray-100 text-xs font-medium text-gray-600">
                        Top-K: {result.strategy?.top_k}
                      </span>
                    </div>
                  </div>

                  {/* Prefer This Button */}
                  {sessionId && (
                    <div className="mt-4 pt-4 border-t border-gray-100 flex justify-end">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handlePreferPipeline(result.pipeline_name);
                        }}
                        className={`px-4 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                          preferredPipeline === result.pipeline_name
                            ? 'bg-green-100 text-green-700 border border-green-300'
                            : 'bg-purple-50 text-purple-700 hover:bg-purple-100 border border-purple-200'
                        }`}
                      >
                        {preferredPipeline === result.pipeline_name ? (
                          <>
                            <CheckCircleIcon className="w-4 h-4" />
                            Preferred!
                          </>
                        ) : (
                          <>
                            <HandThumbUpIcon className="w-4 h-4" />
                            I prefer this answer
                          </>
                        )}
                      </button>
                    </div>
                  )}
                </motion.div>
              )}
            </motion.div>
          ))}
        </div>
      </motion.div>

      {/* New Query Button */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.5 }}
        className="flex flex-col sm:flex-row justify-center gap-3 pt-4"
      >
        <button
          onClick={onNewQuery}
          className="px-6 py-3 rounded-full font-medium text-white bg-blue-500 hover:bg-blue-600 shadow-sm hover:shadow-md transition-all flex items-center justify-center gap-2"
        >
          <span>Ask Another Question</span>
          <ArrowRightIcon className="w-4 h-4" />
        </button>
        
        {sessionId && (
          <button
            onClick={() => setShowCustomBuilder(true)}
            className="px-6 py-3 rounded-full font-medium text-white bg-gradient-to-r from-purple-500 to-indigo-600 hover:from-purple-600 hover:to-indigo-700 shadow-sm hover:shadow-md transition-all flex items-center justify-center gap-2"
          >
            <BeakerIcon className="w-4 h-4" />
            <span>Create Custom Pipeline</span>
          </button>
        )}
      </motion.div>

      {/* Preference Success Message */}
      <AnimatePresence>
        {preferenceMessage && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className="fixed bottom-6 right-6 bg-green-500 text-white px-4 py-3 rounded-lg shadow-lg flex items-center gap-2"
          >
            <CheckCircleIcon className="w-5 h-5" />
            {preferenceMessage}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Custom Pipeline Builder Modal */}
      <AnimatePresence>
        {showCustomBuilder && (
          <CustomPipelineBuilder
            sessionId={sessionId}
            onClose={() => setShowCustomBuilder(false)}
            currentQuery={currentQueryResult?.query || results?.query}
          />
        )}
      </AnimatePresence>
    </div>
  );
};

export default ResultsDashboard;
