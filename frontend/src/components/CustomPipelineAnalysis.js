import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  BeakerIcon,
  ChartBarIcon,
  CogIcon,
  SparklesIcon,
  LightBulbIcon,
  CheckCircleIcon,
  ArrowPathIcon,
  ClockIcon,
  StarIcon,
  PlusIcon,
  TrashIcon,
  PlayIcon,
  DocumentTextIcon,
} from '@heroicons/react/24/outline';
import {
  getPreferences,
  getCustomPipelines,
  createCustomPipeline,
  queryCustomPipeline,
} from '../services/api';

const PIPELINE_INFO = {
  'pipeline_a_balanced': { 
    label: 'Pipeline A', 
    desc: 'Fast (Speed Focus)', 
    color: '#3b82f6',
    settings: { chunk_size: 400, overlap: 40, top_k: 3, reranking: false }
  },
  'pipeline_b_large_context': { 
    label: 'Pipeline B', 
    desc: 'Balanced (General Use)', 
    color: '#ef4444',
    settings: { chunk_size: 400, overlap: 40, top_k: 5, reranking: false }
  },
  'pipeline_c_reranking': { 
    label: 'Pipeline C', 
    desc: 'Precision (Reranking)', 
    color: '#f59e0b',
    settings: { chunk_size: 400, overlap: 40, top_k: 5, reranking: true }
  },
  'pipeline_d_hybrid': { 
    label: 'Pipeline D', 
    desc: 'Max Coverage (Complex)', 
    color: '#10b981',
    settings: { chunk_size: 400, overlap: 40, top_k: 7, reranking: true }
  },
};

const FUSION_STRATEGIES = {
  'synthesize': { name: 'Synthesize', desc: 'LLM combines best parts of all responses', icon: SparklesIcon },
  'best_of': { name: 'Best Of', desc: 'LLM picks the single best response', icon: StarIcon },
  'vote': { name: 'Vote', desc: 'Returns the most detailed response', icon: ChartBarIcon },
};

const CustomPipelineAnalysis = ({ sessionId }) => {
  const [preferences, setPreferences] = useState(null);
  const [customPipelines, setCustomPipelines] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);
  const [testQuery, setTestQuery] = useState('');
  const [testingPipeline, setTestingPipeline] = useState(null);
  const [testResult, setTestResult] = useState(null);
  const [showCreateForm, setShowCreateForm] = useState(false);
  
  // Create form state
  const [newPipelineName, setNewPipelineName] = useState('');
  const [selectedSources, setSelectedSources] = useState([]);
  const [selectedStrategy, setSelectedStrategy] = useState('synthesize');
  const [isCreating, setIsCreating] = useState(false);

  // Load data
  useEffect(() => {
    const loadData = async () => {
      if (!sessionId) return;
      
      setIsLoading(true);
      try {
        const [prefsData, pipelinesData] = await Promise.all([
          getPreferences(sessionId),
          getCustomPipelines(sessionId),
        ]);
        setPreferences(prefsData);
        setCustomPipelines(pipelinesData.custom_pipelines || []);
      } catch (err) {
        console.error('Error loading data:', err);
        setError('Failed to load pipeline data');
      } finally {
        setIsLoading(false);
      }
    };
    loadData();
  }, [sessionId]);

  const handleCreate = async () => {
    if (selectedSources.length < 2 || !newPipelineName.trim()) return;
    
    setIsCreating(true);
    try {
      await createCustomPipeline(sessionId, newPipelineName, selectedSources, selectedStrategy);
      
      // Refresh list
      const pipelinesData = await getCustomPipelines(sessionId);
      setCustomPipelines(pipelinesData.custom_pipelines || []);
      
      // Reset form
      setNewPipelineName('');
      setSelectedSources([]);
      setShowCreateForm(false);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to create pipeline');
    } finally {
      setIsCreating(false);
    }
  };

  const handleTest = async (pipelineName) => {
    if (!testQuery.trim()) return;
    
    setTestingPipeline(pipelineName);
    setTestResult(null);
    
    try {
      const result = await queryCustomPipeline(sessionId, pipelineName, testQuery);
      setTestResult({ pipeline: pipelineName, ...result });
    } catch (err) {
      setError(err.response?.data?.detail || 'Test failed');
    } finally {
      setTestingPipeline(null);
    }
  };

  const toggleSource = (pipelineName) => {
    setSelectedSources(prev => 
      prev.includes(pipelineName) 
        ? prev.filter(p => p !== pipelineName)
        : [...prev, pipelineName]
    );
  };

  if (!sessionId) {
    return (
      <div className="max-w-4xl mx-auto text-center py-16">
        <BeakerIcon className="w-16 h-16 text-gray-300 mx-auto mb-4" />
        <h2 className="text-xl font-semibold text-gray-700 mb-2">No Active Session</h2>
        <p className="text-gray-500">Upload documents and run some queries first to use custom pipelines.</p>
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="max-w-4xl mx-auto text-center py-16">
        <ArrowPathIcon className="w-12 h-12 text-purple-500 mx-auto mb-4 animate-spin" />
        <p className="text-gray-500">Loading pipeline analysis...</p>
      </div>
    );
  }

  const analysis = preferences?.analysis || {};
  const preferencesList = preferences?.preferences || [];
  const topPipelines = analysis?.top_pipelines || [];
  const recommendedConfig = analysis?.recommended_config || {};

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="text-center"
      >
        <div className="inline-flex items-center gap-2 px-4 py-2 bg-purple-100 text-purple-700 rounded-full text-sm font-medium mb-4">
          <BeakerIcon className="w-4 h-4" />
          Custom Pipeline Lab
        </div>
        <h1 className="text-3xl font-bold text-gray-900 mb-2">Pipeline Analysis & Builder</h1>
        <p className="text-gray-500">Create optimized pipelines based on your preferences</p>
      </motion.div>

      {/* Error Message */}
      <AnimatePresence>
        {error && (
          <motion.div
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="bg-red-50 border border-red-200 rounded-lg p-4 text-red-700"
          >
            {error}
            <button onClick={() => setError(null)} className="ml-2 underline">Dismiss</button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Stats Overview */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1 }}
        className="grid grid-cols-1 md:grid-cols-4 gap-4"
      >
        <div className="bg-white rounded-xl p-5 border border-gray-100 shadow-sm">
          <div className="flex items-center gap-3 mb-2">
            <div className="w-10 h-10 rounded-lg bg-blue-100 flex items-center justify-center">
              <DocumentTextIcon className="w-5 h-5 text-blue-600" />
            </div>
            <div>
              <p className="text-2xl font-bold text-gray-900">{preferencesList.length}</p>
              <p className="text-sm text-gray-500">Preferences Recorded</p>
            </div>
          </div>
        </div>
        
        <div className="bg-white rounded-xl p-5 border border-gray-100 shadow-sm">
          <div className="flex items-center gap-3 mb-2">
            <div className="w-10 h-10 rounded-lg bg-purple-100 flex items-center justify-center">
              <BeakerIcon className="w-5 h-5 text-purple-600" />
            </div>
            <div>
              <p className="text-2xl font-bold text-gray-900">{customPipelines.length}</p>
              <p className="text-sm text-gray-500">Custom Pipelines</p>
            </div>
          </div>
        </div>
        
        <div className="bg-white rounded-xl p-5 border border-gray-100 shadow-sm">
          <div className="flex items-center gap-3 mb-2">
            <div className="w-10 h-10 rounded-lg bg-green-100 flex items-center justify-center">
              <StarIcon className="w-5 h-5 text-green-600" />
            </div>
            <div>
              <p className="text-2xl font-bold text-gray-900">
                {topPipelines[0] ? PIPELINE_INFO[topPipelines[0]]?.label : '-'}
              </p>
              <p className="text-sm text-gray-500">Top Choice</p>
            </div>
          </div>
        </div>
        
        <div className="bg-white rounded-xl p-5 border border-gray-100 shadow-sm">
          <div className="flex items-center gap-3 mb-2">
            <div className="w-10 h-10 rounded-lg bg-amber-100 flex items-center justify-center">
              <CogIcon className="w-5 h-5 text-amber-600" />
            </div>
            <div>
              <p className="text-2xl font-bold text-gray-900">
                {recommendedConfig?.suggested_reranking ? 'Yes' : 'No'}
              </p>
              <p className="text-sm text-gray-500">Reranking Recommended</p>
            </div>
          </div>
        </div>
      </motion.div>

      {/* Recommended Settings */}
      {topPipelines.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="bg-gradient-to-br from-purple-50 to-indigo-50 rounded-2xl p-6 border border-purple-100"
        >
          <div className="flex items-center gap-3 mb-4">
            <div className="w-10 h-10 rounded-xl bg-purple-500 flex items-center justify-center">
              <LightBulbIcon className="w-5 h-5 text-white" />
            </div>
            <div>
              <h2 className="text-lg font-semibold text-gray-900">Recommended Configuration</h2>
              <p className="text-sm text-gray-600">Based on your {preferencesList.length} preference(s)</p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Top Pipelines */}
            <div>
              <h3 className="text-sm font-medium text-gray-700 mb-3">Your Preferred Pipelines</h3>
              <div className="space-y-2">
                {topPipelines.map((pipelineName, idx) => {
                  const info = PIPELINE_INFO[pipelineName];
                  return (
                    <div 
                      key={pipelineName}
                      className="flex items-center gap-3 bg-white rounded-lg p-3 border border-purple-100"
                    >
                      <div className="flex items-center justify-center w-8 h-8 rounded-full bg-purple-100 text-purple-700 font-bold text-sm">
                        #{idx + 1}
                      </div>
                      <div 
                        className="w-3 h-3 rounded-full" 
                        style={{ backgroundColor: info?.color }}
                      />
                      <div>
                        <p className="font-medium text-gray-900">{info?.label}</p>
                        <p className="text-xs text-gray-500">{info?.desc}</p>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Suggested Settings */}
            <div>
              <h3 className="text-sm font-medium text-gray-700 mb-3">Optimal Settings</h3>
              <div className="bg-white rounded-lg p-4 border border-purple-100 space-y-3">
                <div className="flex justify-between items-center">
                  <span className="text-gray-600">Top-K Results</span>
                  <span className="font-semibold text-purple-700 bg-purple-100 px-3 py-1 rounded-full text-sm">
                    {recommendedConfig?.suggested_top_k || 5}
                  </span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-gray-600">Use Reranking</span>
                  <span className={`font-semibold px-3 py-1 rounded-full text-sm ${
                    recommendedConfig?.suggested_reranking 
                      ? 'bg-green-100 text-green-700' 
                      : 'bg-gray-100 text-gray-700'
                  }`}>
                    {recommendedConfig?.suggested_reranking ? 'Yes' : 'No'}
                  </span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-gray-600">Chunk Size</span>
                  <span className="font-semibold text-gray-700 bg-gray-100 px-3 py-1 rounded-full text-sm">
                    400 chars
                  </span>
                </div>
                <div className="pt-3 border-t border-gray-100">
                  <p className="text-xs text-gray-500 italic">
                    {recommendedConfig?.reasoning || 'Run more queries to improve recommendations'}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {/* Preference History */}
      {preferencesList.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="bg-white rounded-2xl p-6 border border-gray-100 shadow-sm"
        >
          <h2 className="text-lg font-semibold text-gray-900 mb-4">Preference History</h2>
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr className="border-b border-gray-100">
                  <th className="text-left py-2 px-3 text-sm font-medium text-gray-500">Query</th>
                  <th className="text-left py-2 px-3 text-sm font-medium text-gray-500">Preferred Pipeline</th>
                  <th className="text-left py-2 px-3 text-sm font-medium text-gray-500">Time</th>
                </tr>
              </thead>
              <tbody>
                {preferencesList.slice(-10).reverse().map((pref, idx) => (
                  <tr key={idx} className="border-b border-gray-50 hover:bg-gray-50">
                    <td className="py-3 px-3 text-sm text-gray-700 max-w-xs truncate">
                      {pref.query}
                    </td>
                    <td className="py-3 px-3">
                      <span 
                        className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium"
                        style={{ 
                          backgroundColor: `${PIPELINE_INFO[pref.preferred_pipeline]?.color}20`,
                          color: PIPELINE_INFO[pref.preferred_pipeline]?.color
                        }}
                      >
                        <div 
                          className="w-2 h-2 rounded-full"
                          style={{ backgroundColor: PIPELINE_INFO[pref.preferred_pipeline]?.color }}
                        />
                        {PIPELINE_INFO[pref.preferred_pipeline]?.label}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-sm text-gray-500">
                      {new Date(pref.timestamp * 1000).toLocaleTimeString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </motion.div>
      )}

      {/* Custom Pipelines Section */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.4 }}
        className="bg-white rounded-2xl p-6 border border-gray-100 shadow-sm"
      >
        <div className="flex items-center justify-between mb-6">
          <h2 className="text-lg font-semibold text-gray-900">Your Custom Pipelines</h2>
          <button
            onClick={() => setShowCreateForm(!showCreateForm)}
            className="px-4 py-2 bg-purple-600 text-white rounded-lg hover:bg-purple-700 transition flex items-center gap-2 text-sm font-medium"
          >
            <PlusIcon className="w-4 h-4" />
            Create New
          </button>
        </div>

        {/* Create Form */}
        <AnimatePresence>
          {showCreateForm && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              className="mb-6 p-5 bg-purple-50 rounded-xl border border-purple-100"
            >
              <h3 className="font-medium text-gray-900 mb-4">Create Custom Pipeline</h3>
              
              {/* Name */}
              <div className="mb-4">
                <label className="block text-sm font-medium text-gray-700 mb-1">Pipeline Name</label>
                <input
                  type="text"
                  value={newPipelineName}
                  onChange={(e) => setNewPipelineName(e.target.value)}
                  placeholder="e.g., my_optimized_pipeline"
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                />
              </div>

              {/* Source Pipelines */}
              <div className="mb-4">
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Select Pipelines to Combine (min 2)
                </label>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                  {Object.entries(PIPELINE_INFO).map(([name, info]) => (
                    <button
                      key={name}
                      onClick={() => toggleSource(name)}
                      className={`p-3 rounded-lg border-2 text-left transition ${
                        selectedSources.includes(name)
                          ? 'border-purple-500 bg-white'
                          : 'border-gray-200 bg-white hover:border-gray-300'
                      }`}
                    >
                      <div className="flex items-center gap-2 mb-1">
                        <div className="w-3 h-3 rounded-full" style={{ backgroundColor: info.color }} />
                        <span className="font-medium text-sm">{info.label}</span>
                      </div>
                      <p className="text-xs text-gray-500">{info.desc}</p>
                    </button>
                  ))}
                </div>
              </div>

              {/* Fusion Strategy */}
              <div className="mb-4">
                <label className="block text-sm font-medium text-gray-700 mb-2">Fusion Strategy</label>
                <div className="grid grid-cols-3 gap-2">
                  {Object.entries(FUSION_STRATEGIES).map(([id, strategy]) => {
                    const Icon = strategy.icon;
                    return (
                      <button
                        key={id}
                        onClick={() => setSelectedStrategy(id)}
                        className={`p-3 rounded-lg border-2 text-left transition ${
                          selectedStrategy === id
                            ? 'border-purple-500 bg-white'
                            : 'border-gray-200 bg-white hover:border-gray-300'
                        }`}
                      >
                        <div className="flex items-center gap-2 mb-1">
                          <Icon className="w-4 h-4 text-purple-600" />
                          <span className="font-medium text-sm">{strategy.name}</span>
                        </div>
                        <p className="text-xs text-gray-500">{strategy.desc}</p>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Create Button */}
              <div className="flex gap-2">
                <button
                  onClick={handleCreate}
                  disabled={selectedSources.length < 2 || !newPipelineName.trim() || isCreating}
                  className="px-4 py-2 bg-purple-600 text-white rounded-lg hover:bg-purple-700 disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2"
                >
                  {isCreating ? (
                    <>
                      <ArrowPathIcon className="w-4 h-4 animate-spin" />
                      Creating...
                    </>
                  ) : (
                    <>
                      <CheckCircleIcon className="w-4 h-4" />
                      Create Pipeline
                    </>
                  )}
                </button>
                <button
                  onClick={() => setShowCreateForm(false)}
                  className="px-4 py-2 text-gray-600 hover:text-gray-800"
                >
                  Cancel
                </button>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Existing Pipelines */}
        {customPipelines.length === 0 ? (
          <div className="text-center py-8 text-gray-500">
            <BeakerIcon className="w-12 h-12 mx-auto mb-3 text-gray-300" />
            <p>No custom pipelines yet. Create one above!</p>
          </div>
        ) : (
          <div className="space-y-4">
            {customPipelines.map((pipeline) => (
              <div
                key={pipeline.name}
                className="p-4 bg-gradient-to-r from-purple-50 to-indigo-50 rounded-xl border border-purple-100"
              >
                <div className="flex items-start justify-between mb-3">
                  <div>
                    <h3 className="font-semibold text-gray-900 flex items-center gap-2">
                      <StarIcon className="w-4 h-4 text-purple-600" />
                      {pipeline.name}
                    </h3>
                    <p className="text-sm text-gray-600 mt-1">{pipeline.description}</p>
                  </div>
                  <span className="px-3 py-1 bg-purple-100 text-purple-700 rounded-full text-xs font-medium">
                    {FUSION_STRATEGIES[pipeline.fusion_strategy]?.name || pipeline.fusion_strategy}
                  </span>
                </div>

                {/* Source Pipelines */}
                <div className="flex flex-wrap gap-2 mb-4">
                  {pipeline.source_pipelines.map((src) => (
                    <span
                      key={src}
                      className="inline-flex items-center gap-1.5 px-2 py-1 rounded-full text-xs font-medium bg-white border border-gray-200"
                    >
                      <div 
                        className="w-2 h-2 rounded-full"
                        style={{ backgroundColor: PIPELINE_INFO[src]?.color }}
                      />
                      {PIPELINE_INFO[src]?.label}
                    </span>
                  ))}
                </div>

                {/* Pipeline Settings Display */}
                <div className="grid grid-cols-4 gap-2 mb-4 p-3 bg-white rounded-lg border border-purple-100">
                  <div className="text-center">
                    <p className="text-xs text-gray-500">Chunk Size</p>
                    <p className="font-semibold text-gray-900">400</p>
                  </div>
                  <div className="text-center">
                    <p className="text-xs text-gray-500">Overlap</p>
                    <p className="font-semibold text-gray-900">40</p>
                  </div>
                  <div className="text-center">
                    <p className="text-xs text-gray-500">Reranking</p>
                    <p className="font-semibold text-green-600">Yes</p>
                  </div>
                  <div className="text-center">
                    <p className="text-xs text-gray-500">Strategy</p>
                    <p className="font-semibold text-purple-600">{pipeline.fusion_strategy}</p>
                  </div>
                </div>

                {/* Test Section */}
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={testQuery}
                    onChange={(e) => setTestQuery(e.target.value)}
                    placeholder="Enter a test query..."
                    className="flex-1 px-3 py-2 text-sm border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                  <button
                    onClick={() => handleTest(pipeline.name)}
                    disabled={!testQuery.trim() || testingPipeline === pipeline.name}
                    className="px-4 py-2 bg-purple-600 text-white rounded-lg hover:bg-purple-700 disabled:opacity-50 flex items-center gap-2 text-sm"
                  >
                    {testingPipeline === pipeline.name ? (
                      <ArrowPathIcon className="w-4 h-4 animate-spin" />
                    ) : (
                      <PlayIcon className="w-4 h-4" />
                    )}
                    Test
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Test Result */}
        <AnimatePresence>
          {testResult && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="mt-6 p-4 bg-green-50 rounded-xl border border-green-200"
            >
              <div className="flex items-center gap-2 text-green-700 font-medium mb-2">
                <CheckCircleIcon className="w-5 h-5" />
                Test Result: {testResult.pipeline}
              </div>
              <p className="text-gray-700 whitespace-pre-wrap mb-3">{testResult.response}</p>
              <div className="flex gap-4 text-sm text-gray-500">
                <span className="flex items-center gap-1">
                  <ClockIcon className="w-4 h-4" />
                  {testResult.latency_ms?.toFixed(0)}ms
                </span>
                <span>Chunks: {testResult.retrieved_chunks_count}</span>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>

      {/* Empty State for No Preferences */}
      {preferencesList.length === 0 && customPipelines.length === 0 && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="text-center py-8"
        >
          <div className="bg-gray-50 rounded-2xl p-8 border-2 border-dashed border-gray-200">
            <LightBulbIcon className="w-12 h-12 text-gray-300 mx-auto mb-4" />
            <h3 className="text-lg font-medium text-gray-700 mb-2">Get Started</h3>
            <p className="text-gray-500 max-w-md mx-auto">
              Run some queries and click "I prefer this answer" on results you like. 
              The system will learn your preferences and help you create optimized custom pipelines.
            </p>
          </div>
        </motion.div>
      )}
    </div>
  );
};

export default CustomPipelineAnalysis;
