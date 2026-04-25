import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  SparklesIcon,
  PlusIcon,
  BeakerIcon,
  CheckCircleIcon,
  XMarkIcon,
  ArrowPathIcon,
  LightBulbIcon,
  StarIcon,
} from '@heroicons/react/24/outline';
import {
  createCustomPipeline,
  getCustomPipelines,
  queryCustomPipeline,
  getPreferences,
  getPipelineConfigs,
} from '../services/api';

// v2 pipeline names — also the fallback if the /pipelines API call fails.
const DEFAULT_pipelineInfo = {
  'pipeline_a_baseline':   { label: 'A — Baseline',    desc: 'Dense Retrieval',           color: '#3b82f6' },
  'pipeline_b_hybrid':     { label: 'B — Hybrid',      desc: 'BM25 + Dense Fusion',       color: '#8b5cf6' },
  'pipeline_c_hyde':       { label: 'C — HyDE',        desc: 'HyDE Query Expansion',      color: '#f59e0b' },
  'pipeline_d_multiquery': { label: 'D — Multi-query', desc: 'Multi-query + Reranking',   color: '#10b981' },
};

// Colour palette used for any pipeline name not in DEFAULT_pipelineInfo
const FALLBACK_COLORS = ['#3b82f6', '#8b5cf6', '#f59e0b', '#10b981', '#ec4899', '#06b6d4'];

// Format a snake_case pipeline name into a readable label
const formatLabel = (name) =>
  name
    .replace(/^pipeline_/i, '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());

const FUSION_STRATEGIES = [
  { id: 'synthesize', name: 'Synthesize', desc: 'LLM combines best parts of all responses' },
  { id: 'best_of', name: 'Best Of', desc: 'LLM picks the single best response' },
  { id: 'vote', name: 'Vote', desc: 'Returns the most detailed response' },
];

const CustomPipelineBuilder = ({ sessionId, onClose, currentQuery }) => {
  const [step, setStep] = useState(1); // 1: Select, 2: Configure, 3: Test
  const [selectedPipelines, setSelectedPipelines] = useState([]);
  const [fusionStrategy, setFusionStrategy] = useState('synthesize');
  const [customName, setCustomName] = useState('');
  const [customPipelines, setCustomPipelines] = useState([]);
  const [preferences, setPreferences] = useState(null);
  const [pipelineInfo, setPipelineInfo] = useState(DEFAULT_pipelineInfo);
  const [isCreating, setIsCreating] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [testResult, setTestResult] = useState(null);
  const [testQuery, setTestQuery] = useState(currentQuery || '');
  const [error, setError] = useState(null);
  const [successMessage, setSuccessMessage] = useState(null);

  // Load existing custom pipelines, preferences, AND live pipeline configs
  useEffect(() => {
    const loadData = async () => {
      try {
        const [pipelinesData, prefsData, configsData] = await Promise.all([
          getCustomPipelines(sessionId),
          getPreferences(sessionId),
          getPipelineConfigs(),
        ]);
        setCustomPipelines(pipelinesData.custom_pipelines || []);
        setPreferences(prefsData);

        // Build pipelineInfo from the backend's actual pipeline list —
        // guarantees we always send names the backend recognises.
        const livePipelines = configsData?.pipelines || [];
        if (livePipelines.length > 0) {
          const info = {};
          livePipelines.forEach((p, idx) => {
            const fallback = DEFAULT_pipelineInfo[p.name] || {};
            info[p.name] = {
              label: fallback.label || formatLabel(p.name),
              desc: fallback.desc || p.description || p.retrieval_strategy || '',
              color: fallback.color || FALLBACK_COLORS[idx % FALLBACK_COLORS.length],
            };
          });
          setPipelineInfo(info);
        }

        // Auto-select recommended pipelines if available
        if (prefsData?.analysis?.top_pipelines?.length >= 2) {
          setSelectedPipelines(prefsData.analysis.top_pipelines.slice(0, 2));
        }
      } catch (err) {
        console.error('Error loading data:', err);
      }
    };
    loadData();
  }, [sessionId]);

  const togglePipeline = (pipelineName) => {
    setSelectedPipelines((prev) => {
      if (prev.includes(pipelineName)) {
        return prev.filter((p) => p !== pipelineName);
      }
      return [...prev, pipelineName];
    });
  };

  const handleCreate = async () => {
    if (selectedPipelines.length < 2) {
      setError('Please select at least 2 pipelines to combine');
      return;
    }
    if (!customName.trim()) {
      setError('Please enter a name for your custom pipeline');
      return;
    }

    setIsCreating(true);
    setError(null);

    try {
      await createCustomPipeline(sessionId, customName, selectedPipelines, fusionStrategy);
      setSuccessMessage(`Custom pipeline "${customName}" created successfully!`);
      
      // Refresh the list
      const pipelinesData = await getCustomPipelines(sessionId);
      setCustomPipelines(pipelinesData.custom_pipelines || []);
      
      // Move to test step
      setStep(3);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to create custom pipeline');
    } finally {
      setIsCreating(false);
    }
  };

  const handleTest = async (pipelineName) => {
    if (!testQuery.trim()) {
      setError('Please enter a test query');
      return;
    }

    setIsTesting(true);
    setError(null);
    setTestResult(null);

    try {
      const result = await queryCustomPipeline(sessionId, pipelineName, testQuery);
      setTestResult(result);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to test custom pipeline');
    } finally {
      setIsTesting(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4"
      onClick={onClose}
    >
      <motion.div
        initial={{ scale: 0.9, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        exit={{ scale: 0.9, opacity: 0 }}
        className="bg-white rounded-2xl shadow-2xl max-w-2xl w-full max-h-[90vh] overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="bg-gradient-to-r from-purple-600 to-indigo-600 px-6 py-4 text-white">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <BeakerIcon className="w-6 h-6" />
              <h2 className="text-xl font-bold">Custom Pipeline Builder</h2>
            </div>
            <button onClick={onClose} className="p-1 hover:bg-white/20 rounded-lg transition">
              <XMarkIcon className="w-6 h-6" />
            </button>
          </div>
          {/* Steps indicator */}
          <div className="flex gap-2 mt-4">
            {[1, 2, 3].map((s) => (
              <div
                key={s}
                className={`flex-1 h-1 rounded-full transition ${
                  s <= step ? 'bg-white' : 'bg-white/30'
                }`}
              />
            ))}
          </div>
        </div>

        {/* Content */}
        <div className="p-6 overflow-y-auto max-h-[60vh]">
          {/* Error/Success Messages */}
          <AnimatePresence>
            {error && (
              <motion.div
                initial={{ opacity: 0, y: -10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm"
              >
                {error}
              </motion.div>
            )}
            {successMessage && (
              <motion.div
                initial={{ opacity: 0, y: -10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                className="mb-4 p-3 bg-green-50 border border-green-200 rounded-lg text-green-700 text-sm flex items-center gap-2"
              >
                <CheckCircleIcon className="w-5 h-5" />
                {successMessage}
              </motion.div>
            )}
          </AnimatePresence>

          {/* Step 1: Select Pipelines */}
          {step === 1 && (
            <div className="space-y-4">
              <div className="flex items-center gap-2 text-gray-700 mb-2">
                <SparklesIcon className="w-5 h-5 text-purple-600" />
                <h3 className="font-semibold">Select Pipelines to Combine</h3>
              </div>

              {/* Recommendation based on preferences */}
              {preferences?.analysis?.top_pipelines?.length >= 2 && (
                <div className="bg-purple-50 border border-purple-200 rounded-lg p-3 mb-4">
                  <div className="flex items-center gap-2 text-purple-700 text-sm font-medium mb-1">
                    <LightBulbIcon className="w-4 h-4" />
                    Recommendation based on your preferences
                  </div>
                  <p className="text-purple-600 text-sm">
                    You liked <strong>{preferences.analysis.top_pipelines.join(' & ')}</strong> the most
                  </p>
                </div>
              )}

              <div className="grid grid-cols-2 gap-3">
                {Object.entries(pipelineInfo).map(([name, info]) => (
                  <motion.button
                    key={name}
                    whileHover={{ scale: 1.02 }}
                    whileTap={{ scale: 0.98 }}
                    onClick={() => togglePipeline(name)}
                    className={`p-4 rounded-xl border-2 text-left transition ${
                      selectedPipelines.includes(name)
                        ? 'border-purple-500 bg-purple-50'
                        : 'border-gray-200 hover:border-gray-300'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <div
                        className="w-3 h-3 rounded-full"
                        style={{ backgroundColor: info.color }}
                      />
                      {selectedPipelines.includes(name) && (
                        <CheckCircleIcon className="w-5 h-5 text-purple-600" />
                      )}
                    </div>
                    <div className="font-semibold text-gray-900">{info.label}</div>
                    <div className="text-sm text-gray-500">{info.desc}</div>
                  </motion.button>
                ))}
              </div>

              <p className="text-sm text-gray-500 mt-2">
                Selected: {selectedPipelines.length}/4 (minimum 2 required)
              </p>
            </div>
          )}

          {/* Step 2: Configure */}
          {step === 2 && (
            <div className="space-y-4">
              <div className="flex items-center gap-2 text-gray-700 mb-2">
                <PlusIcon className="w-5 h-5 text-purple-600" />
                <h3 className="font-semibold">Configure Your Pipeline</h3>
              </div>

              {/* Name input */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Pipeline Name
                </label>
                <input
                  type="text"
                  value={customName}
                  onChange={(e) => setCustomName(e.target.value)}
                  placeholder="e.g., my_optimized_pipeline"
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                />
              </div>

              {/* Fusion Strategy */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Fusion Strategy
                </label>
                <div className="space-y-2">
                  {FUSION_STRATEGIES.map((strategy) => (
                    <motion.button
                      key={strategy.id}
                      whileHover={{ scale: 1.01 }}
                      onClick={() => setFusionStrategy(strategy.id)}
                      className={`w-full p-3 rounded-lg border-2 text-left transition ${
                        fusionStrategy === strategy.id
                          ? 'border-purple-500 bg-purple-50'
                          : 'border-gray-200 hover:border-gray-300'
                      }`}
                    >
                      <div className="font-medium text-gray-900">{strategy.name}</div>
                      <div className="text-sm text-gray-500">{strategy.desc}</div>
                    </motion.button>
                  ))}
                </div>
              </div>

              {/* Summary */}
              <div className="bg-gray-50 rounded-lg p-4 mt-4">
                <h4 className="font-medium text-gray-700 mb-2">Summary</h4>
                <ul className="text-sm text-gray-600 space-y-1">
                  <li>
                    <strong>Combining:</strong>{' '}
                    {selectedPipelines.map((p) => pipelineInfo[p]?.label).join(' + ')}
                  </li>
                  <li>
                    <strong>Strategy:</strong>{' '}
                    {FUSION_STRATEGIES.find((s) => s.id === fusionStrategy)?.name}
                  </li>
                </ul>
              </div>
            </div>
          )}

          {/* Step 3: Test */}
          {step === 3 && (
            <div className="space-y-4">
              <div className="flex items-center gap-2 text-gray-700 mb-2">
                <BeakerIcon className="w-5 h-5 text-purple-600" />
                <h3 className="font-semibold">Test Your Custom Pipeline</h3>
              </div>

              {/* Existing custom pipelines */}
              {customPipelines.length > 0 && (
                <div className="space-y-2">
                  <label className="block text-sm font-medium text-gray-700">
                    Your Custom Pipelines
                  </label>
                  {customPipelines.map((cp) => (
                    <div
                      key={cp.name}
                      className="p-3 bg-gradient-to-r from-purple-50 to-indigo-50 border border-purple-200 rounded-lg"
                    >
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="font-medium text-purple-900 flex items-center gap-2">
                            <StarIcon className="w-4 h-4 text-purple-600" />
                            {cp.name}
                          </div>
                          <div className="text-sm text-purple-700">
                            {cp.source_pipelines.map((p) => pipelineInfo[p]?.label).join(' + ')}{' '}
                            ({cp.fusion_strategy})
                          </div>
                        </div>
                        <button
                          onClick={() => handleTest(cp.name)}
                          disabled={isTesting || !testQuery.trim()}
                          className="px-3 py-1.5 bg-purple-600 text-white text-sm rounded-lg hover:bg-purple-700 disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          {isTesting ? 'Testing...' : 'Test'}
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* Test query input */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Test Query
                </label>
                <textarea
                  value={testQuery}
                  onChange={(e) => setTestQuery(e.target.value)}
                  placeholder="Enter a question to test your custom pipeline..."
                  rows={2}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                />
              </div>

              {/* Test Result */}
              {testResult && (
                <motion.div
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="bg-green-50 border border-green-200 rounded-lg p-4"
                >
                  <div className="flex items-center gap-2 text-green-700 font-medium mb-2">
                    <CheckCircleIcon className="w-5 h-5" />
                    Custom Pipeline Response
                  </div>
                  <p className="text-gray-700 text-sm whitespace-pre-wrap">
                    {testResult.response}
                  </p>
                  <div className="mt-3 pt-3 border-t border-green-200 text-xs text-green-600">
                    Latency: {testResult.latency_ms?.toFixed(0)}ms | Chunks used:{' '}
                    {testResult.retrieved_chunks_count}
                  </div>
                </motion.div>
              )}

              {isTesting && (
                <div className="flex items-center justify-center py-8">
                  <ArrowPathIcon className="w-8 h-8 text-purple-600 animate-spin" />
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="border-t px-6 py-4 bg-gray-50 flex justify-between">
          {step > 1 ? (
            <button
              onClick={() => setStep(step - 1)}
              className="px-4 py-2 text-gray-600 hover:text-gray-900"
            >
              Back
            </button>
          ) : (
            <div />
          )}

          {step < 3 ? (
            <button
              onClick={() => {
                if (step === 1 && selectedPipelines.length < 2) {
                  setError('Please select at least 2 pipelines');
                  return;
                }
                if (step === 2) {
                  handleCreate();
                  return;
                }
                setError(null);
                setStep(step + 1);
              }}
              disabled={isCreating}
              className="px-6 py-2 bg-purple-600 text-white rounded-lg hover:bg-purple-700 disabled:opacity-50 flex items-center gap-2"
            >
              {isCreating ? (
                <>
                  <ArrowPathIcon className="w-4 h-4 animate-spin" />
                  Creating...
                </>
              ) : step === 2 ? (
                'Create Pipeline'
              ) : (
                'Next'
              )}
            </button>
          ) : (
            <button
              onClick={onClose}
              className="px-6 py-2 bg-purple-600 text-white rounded-lg hover:bg-purple-700"
            >
              Done
            </button>
          )}
        </div>
      </motion.div>
    </motion.div>
  );
};

export default CustomPipelineBuilder;
