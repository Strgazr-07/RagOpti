import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { 
  PaperAirplaneIcon,
  DocumentIcon,
  SparklesIcon,
  ArrowPathIcon,
  LightBulbIcon,
  MagnifyingGlassIcon,
  PlusIcon,
  XMarkIcon
} from '@heroicons/react/24/outline';
import toast from 'react-hot-toast';
import { queryPipelinesMultiple } from '../services/api';
import HelpTooltip from './HelpTooltip';

const QueryInterface = ({ sessionId, documents, onQueryResults, isLoading, setIsLoading }) => {
  const [queries, setQueries] = useState(['']);

  const exampleQueries = [
    "What is the main topic?",
    "Summarize the key points",
    "What are the features?",
    "Explain the process"
  ];

  const addQuery = () => {
    setQueries([...queries, '']);
  };

  const removeQuery = (index) => {
    if (queries.length > 1) {
      const newQueries = queries.filter((_, i) => i !== index);
      setQueries(newQueries);
    }
  };

  const updateQuery = (index, value) => {
    const newQueries = [...queries];
    newQueries[index] = value;
    setQueries(newQueries);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    const validQueries = queries.filter(q => q.trim());
    if (validQueries.length === 0) {
      toast.error('Please enter at least one question');
      return;
    }

    setIsLoading(true);

    try {
      const results = await queryPipelinesMultiple(sessionId, validQueries);
      onQueryResults(results);
      toast.success(`${validQueries.length} ${validQueries.length === 1 ? 'query' : 'queries'} processed across all pipelines!`);
    } catch (error) {
      console.error('Query error:', error);
      toast.error(error.response?.data?.detail || 'Failed to process queries');
    } finally {
      setIsLoading(false);
    }
  };

  const setExampleQuery = (example) => {
    if (queries.length === 1 && queries[0] === '') {
      setQueries([example]);
    } else {
      setQueries([...queries, example]);
    }
  };

  return (
    <div className="max-w-3xl mx-auto">
      {/* Session Info Card */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="mb-6"
      >
        <div className="bg-white rounded-2xl p-5 shadow-sm border border-gray-100">
          <div className="flex items-center justify-between flex-wrap gap-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-green-100 flex items-center justify-center">
                <SparklesIcon className="w-5 h-5 text-green-600" />
              </div>
              <div>
                <h2 className="font-semibold text-gray-900">Ready to Query</h2>
                <p className="text-gray-500 text-sm">
                  {documents.length} document{documents.length !== 1 ? 's' : ''} indexed
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 flex-wrap">
              {documents.slice(0, 3).map((doc, index) => (
                <div
                  key={index}
                  className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-gray-100 text-gray-600"
                >
                  <DocumentIcon className="w-3.5 h-3.5" />
                  <span className="text-xs font-medium max-w-[80px] truncate">
                    {doc.filename}
                  </span>
                </div>
              ))}
              {documents.length > 3 && (
                <span className="text-xs text-gray-500 font-medium">
                  +{documents.length - 3} more
                </span>
              )}
            </div>
          </div>
        </div>
      </motion.div>

      {/* Query Input Card */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1 }}
        className="bg-white rounded-2xl p-6 shadow-sm border border-gray-100"
      >
        <div className="flex items-center justify-between mb-5">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-blue-100 flex items-center justify-center">
              <MagnifyingGlassIcon className="w-5 h-5 text-blue-600" />
            </div>
            <div>
              <h3 className="font-semibold text-gray-900">Ask Questions</h3>
              <p className="text-sm text-gray-500">
                All 4 pipelines will process your {queries.filter(q => q.trim()).length || 0} {queries.filter(q => q.trim()).length === 1 ? 'query' : 'queries'}
              </p>
            </div>
          </div>
          <HelpTooltip 
            title="Query Processing"
            content="Your questions will be sent to 4 different RAG pipeline configurations. Each uses different chunking sizes, embeddings, and retrieval strategies. Results are evaluated by Gemini AI."
            position="left"
          />
        </div>

        <form onSubmit={handleSubmit}>
          {/* Multiple query inputs */}
          <div className="space-y-3">
            {queries.map((query, index) => (
              <div key={index} className="relative flex items-center gap-2">
                <div className="relative flex-1">
                  <MagnifyingGlassIcon className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-gray-400" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => updateQuery(index, e.target.value)}
                    placeholder={`Question ${index + 1}...`}
                    className="w-full pl-12 pr-4 py-4 rounded-full border border-gray-200 text-gray-900 placeholder-gray-400 focus:outline-none focus:border-blue-400 focus:ring-2 focus:ring-blue-100 transition-all shadow-sm hover:shadow-md focus:shadow-md"
                    disabled={isLoading}
                  />
                </div>
                {queries.length > 1 && (
                  <button
                    type="button"
                    onClick={() => removeQuery(index)}
                    className="w-10 h-10 rounded-full bg-red-100 hover:bg-red-200 flex items-center justify-center text-red-600 transition-all"
                    disabled={isLoading}
                  >
                    <XMarkIcon className="w-5 h-5" />
                  </button>
                )}
              </div>
            ))}
          </div>

          {/* Add Query and Submit buttons */}
          <div className="flex items-center justify-between mt-4">
            <button
              type="button"
              onClick={addQuery}
              disabled={isLoading}
              className="flex items-center gap-2 px-4 py-2 rounded-full bg-gray-100 hover:bg-gray-200 text-gray-700 font-medium transition-all disabled:opacity-50"
            >
              <PlusIcon className="w-5 h-5" />
              <span>Add Question</span>
            </button>
            
            <button
              type="submit"
              disabled={queries.every(q => !q.trim()) || isLoading}
              className="flex items-center gap-2 px-6 py-3 rounded-full bg-blue-500 hover:bg-blue-600 disabled:bg-gray-300 text-white font-medium transition-all"
            >
              {isLoading ? (
                <>
                  <ArrowPathIcon className="w-5 h-5 animate-spin" />
                  <span>Processing...</span>
                </>
              ) : (
                <>
                  <PaperAirplaneIcon className="w-5 h-5" />
                  <span>Run All Pipelines</span>
                </>
              )}
            </button>
          </div>
        </form>

        {/* Example Queries */}
        <div className="mt-5">
          <div className="flex items-center gap-2 mb-3">
            <LightBulbIcon className="w-4 h-4 text-yellow-500" />
            <span className="text-sm text-gray-500">Try an example:</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {exampleQueries.map((example, index) => (
              <button
                key={index}
                onClick={() => setExampleQuery(example)}
                className="px-3 py-1.5 rounded-full bg-gray-100 hover:bg-gray-200 text-sm text-gray-600 hover:text-gray-900 transition-all"
              >
                {example}
              </button>
            ))}
          </div>
        </div>
      </motion.div>

      {/* Loading State */}
      {isLoading && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="mt-6 bg-white rounded-2xl p-8 shadow-sm border border-gray-100"
        >
          <div className="flex flex-col items-center text-center">
            {/* Animated loader */}
            <div className="relative w-20 h-20 mb-6">
              <div className="absolute inset-0 rounded-full border-4 border-gray-100" />
              <div className="absolute inset-0 rounded-full border-4 border-blue-500 border-t-transparent animate-spin" />
              <div className="absolute inset-3 rounded-full border-4 border-green-400 border-b-transparent animate-spin" style={{ animationDirection: 'reverse', animationDuration: '0.8s' }} />
            </div>
            <h3 className="text-lg font-semibold text-gray-900 mb-2">
              Processing {queries.filter(q => q.trim()).length} {queries.filter(q => q.trim()).length === 1 ? 'Query' : 'Queries'}
            </h3>
            <p className="text-gray-500 text-sm mb-6">Running 4 pipelines for each query and evaluating with AI</p>

            {/* Query list being processed */}
            <div className="w-full mb-6 text-left">
              <p className="text-xs text-gray-500 mb-2">Questions being processed:</p>
              <div className="space-y-2">
                {queries.filter(q => q.trim()).map((q, idx) => (
                  <div key={idx} className="flex items-center gap-2 px-3 py-2 bg-blue-50 rounded-lg">
                    <ArrowPathIcon className="w-4 h-4 text-blue-500 animate-spin" />
                    <span className="text-sm text-gray-700 truncate">{q}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Pipeline Status Grid */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 w-full">
              {[
                { name: 'Pipeline A', desc: 'Small Chunks', color: 'blue' },
                { name: 'Pipeline B', desc: 'Large Chunks', color: 'red' },
                { name: 'Pipeline C', desc: 'With Reranking', color: 'yellow' },
                { name: 'Pipeline D', desc: 'Hybrid', color: 'green' },
              ].map((pipeline, index) => (
                <motion.div
                  key={pipeline.name}
                  initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={{ delay: index * 0.1 }}
                  className="p-3 rounded-xl bg-gray-50 border border-gray-100"
                >
                  <div className="flex items-center gap-2 mb-1">
                    <div className={`w-2 h-2 rounded-full animate-pulse bg-${pipeline.color}-500`} />
                    <span className="text-sm font-medium text-gray-900">{pipeline.name}</span>
                  </div>
                  <p className="text-xs text-gray-500">{pipeline.desc}</p>
                </motion.div>
              ))}
            </div>
          </div>
        </motion.div>
      )}
    </div>
  );
};

export default QueryInterface;
