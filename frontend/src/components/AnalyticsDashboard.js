import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  AreaChart,
  Area
} from 'recharts';
import {
  ChartBarIcon,
  TrophyIcon,
  ArrowTrendingUpIcon,
  SparklesIcon
} from '@heroicons/react/24/outline';
import { getSessionAnalytics } from '../services/api';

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

// Helper function to get pipeline info with fallbacks
const getPipelineColor = (name) => PIPELINE_COLORS[name] || '#6b7280';
const getPipelineLabel = (name) => PIPELINE_LABELS[name] || name?.replace(/_/g, ' ').replace(/pipeline/i, 'Pipeline') || 'Unknown';

const AnalyticsDashboard = ({ sessionId }) => {
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchAnalytics = async () => {
      try {
        const data = await getSessionAnalytics(sessionId);
        setAnalytics(data.analytics);
      } catch (error) {
        console.error('Failed to fetch analytics:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchAnalytics();
  }, [sessionId]);

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="relative w-16 h-16">
          <div className="absolute inset-0 rounded-full border-4 border-gray-200" />
          <div className="absolute inset-0 rounded-full border-4 border-blue-500 border-t-transparent animate-spin" />
        </div>
      </div>
    );
  }

  if (!analytics || analytics.total_queries === 0) {
    return (
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="bg-white rounded-2xl shadow-sm border border-gray-100 text-center py-12 px-6"
      >
        <ChartBarIcon className="w-16 h-16 text-gray-300 mx-auto mb-4" />
        <h3 className="text-xl font-semibold text-gray-900 mb-2">No Analytics Yet</h3>
        <p className="text-gray-500">
          Run some queries to see aggregated analytics and insights
        </p>
      </motion.div>
    );
  }

  // Prepare pie chart data for average scores (more meaningful than win rates when all are 0)
  const winRateData = Object.entries(analytics.pipelines || {}).map(([name, data]) => {
    // Use average overall score if win rate is 0, otherwise use win rate
    const winRate = data.win_rate * 100;
    const avgScore = (data.average_scores?.overall || 0) * 100;
    const displayValue = winRate > 0 ? winRate : avgScore;
    return {
      name: getPipelineLabel(name),
      value: parseFloat(displayValue.toFixed(1)),
      displayValue: displayValue.toFixed(1),
      color: getPipelineColor(name),
      isWinRate: winRate > 0,
    };
  }).filter(item => item.value > 0);

  // Prepare trend data
  const trendData = (analytics.trends || []).map((trend, index) => ({
    name: `Q${index + 1}`,
    score: (trend.best_score * 100).toFixed(1),
    query: trend.query,
  }));

  // Calculate summary stats
  const pipelineStats = Object.entries(analytics.pipelines || {});
  const bestPipeline = pipelineStats.reduce(
    (best, [name, data]) => {
      const avgOverall = data.average_scores?.overall || 0;
      return avgOverall > (best.score || 0) ? { name, score: avgOverall, data } : best;
    },
    { name: '', score: 0, data: {} }
  );

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <h1 className="text-3xl font-bold text-gray-900 mb-2">Session Analytics</h1>
        <p className="text-gray-500">
          Aggregated insights from {analytics.total_queries} queries
        </p>
      </motion.div>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          {
            icon: ChartBarIcon,
            label: 'Total Queries',
            value: analytics.total_queries,
            color: 'blue',
          },
          {
            icon: TrophyIcon,
            label: 'Best Pipeline',
            value: getPipelineLabel(bestPipeline.name),
            color: 'yellow',
          },
          {
            icon: SparklesIcon,
            label: 'Avg Best Score',
            value: `${(bestPipeline.score * 100).toFixed(1)}%`,
            color: 'green',
          },
          {
            icon: ArrowTrendingUpIcon,
            label: 'Win Rate',
            value: `${((bestPipeline.data?.win_rate || 0) * 100).toFixed(0)}%`,
            color: 'purple',
          },
        ].map((stat, index) => (
          <motion.div
            key={stat.label}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: index * 0.1 }}
            className="bg-white rounded-2xl p-5 shadow-sm border border-gray-100"
          >
            <div className="flex items-center gap-4">
              <div className={`w-12 h-12 rounded-xl flex items-center justify-center ${
                stat.color === 'blue' ? 'bg-blue-100' :
                stat.color === 'yellow' ? 'bg-yellow-100' :
                stat.color === 'green' ? 'bg-green-100' :
                'bg-purple-100'
              }`}>
                <stat.icon className={`w-6 h-6 ${
                  stat.color === 'blue' ? 'text-blue-600' :
                  stat.color === 'yellow' ? 'text-yellow-600' :
                  stat.color === 'green' ? 'text-green-600' :
                  'text-purple-600'
                }`} />
              </div>
              <div>
                <p className="text-sm text-gray-500">{stat.label}</p>
                <p className="text-xl font-bold text-gray-900">{stat.value}</p>
              </div>
            </div>
          </motion.div>
        ))}
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Win Rate Pie Chart */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="bg-white rounded-2xl p-6 shadow-sm border border-gray-100"
        >
          <h3 className="text-lg font-semibold text-gray-900 mb-4">
            {winRateData.some(d => d.isWinRate) ? 'Pipeline Win Rates' : 'Pipeline Performance'}
          </h3>
          <div className="h-64">
            {winRateData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={winRateData}
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={80}
                  paddingAngle={5}
                  dataKey="value"
                >
                  {winRateData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color || '#3b82f6'} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#fff',
                    border: '1px solid #e5e7eb',
                    borderRadius: '12px',
                    boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)',
                  }}
                  formatter={(value, name, props) => [
                    `${value}%`, 
                    props.payload?.isWinRate ? 'Win Rate' : 'Avg Score'
                  ]}
                />
              </PieChart>
            </ResponsiveContainer>
            ) : (
              <div className="flex flex-col items-center justify-center h-full text-gray-400">
                <ChartBarIcon className="w-12 h-12 mb-2" />
                <p className="text-sm">Run more queries to see win rates</p>
              </div>
            )}
          </div>
          <div className="flex flex-wrap justify-center gap-4 mt-4">
            {winRateData.map((entry) => (
              <div key={entry.name} className="flex items-center gap-2">
                <div
                  className="w-3 h-3 rounded-full"
                  style={{ backgroundColor: entry.color || '#3b82f6' }}
                />
                <span className="text-sm text-gray-600">{entry.name}</span>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Score Trend */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.4 }}
          className="bg-white rounded-2xl p-6 shadow-sm border border-gray-100"
        >
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Best Score Trend</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={trendData}>
                <defs>
                  <linearGradient id="scoreGradient" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <XAxis dataKey="name" tick={{ fill: '#6b7280' }} axisLine={{ stroke: '#e5e7eb' }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#6b7280' }} axisLine={{ stroke: '#e5e7eb' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#fff',
                    border: '1px solid #e5e7eb',
                    borderRadius: '12px',
                    boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)',
                  }}
                  formatter={(value) => [`${value}%`, 'Score']}
                  labelFormatter={(label, payload) => payload[0]?.payload?.query || label}
                />
                <Area
                  type="monotone"
                  dataKey="score"
                  stroke="#3b82f6"
                  fillOpacity={1}
                  fill="url(#scoreGradient)"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </motion.div>
      </div>

      {/* Pipeline Performance Table */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.5 }}
        className="bg-white rounded-2xl shadow-sm border border-gray-100 overflow-hidden"
      >
        <div className="p-6 pb-4">
          <h3 className="text-lg font-semibold text-gray-900">Pipeline Performance Summary</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-t border-b border-gray-100 bg-gray-50">
                <th className="text-left py-3 px-6 text-gray-600 font-medium text-sm">Pipeline</th>
                <th className="text-center py-3 px-4 text-gray-600 font-medium text-sm">Win Rate</th>
                <th className="text-center py-3 px-4 text-gray-600 font-medium text-sm">Avg Accuracy</th>
                <th className="text-center py-3 px-4 text-gray-600 font-medium text-sm">Avg Relevance</th>
                <th className="text-center py-3 px-4 text-gray-600 font-medium text-sm">Avg Latency</th>
                <th className="text-center py-3 px-4 text-gray-600 font-medium text-sm">Avg Cost</th>
              </tr>
            </thead>
            <tbody>
              {pipelineStats.map(([name, data], index) => (
                <tr
                  key={name}
                  className={`border-b border-gray-50 ${
                    name === bestPipeline.name ? 'bg-blue-50' : 'hover:bg-gray-50'
                  }`}
                >
                  <td className="py-4 px-6">
                    <div className="flex items-center gap-3">
                      <div
                        className="w-3 h-3 rounded-full"
                        style={{ backgroundColor: getPipelineColor(name) }}
                      />
                      <span className="text-gray-900 font-medium">
                        {getPipelineLabel(name)}
                      </span>
                      {name === bestPipeline.name && (
                        <TrophyIcon className="w-4 h-4 text-yellow-500" />
                      )}
                    </div>
                  </td>
                  <td className="text-center py-4 px-4 text-gray-700">
                    {((data.win_rate || 0) * 100).toFixed(0)}%
                  </td>
                  <td className="text-center py-4 px-4 text-gray-700">
                    {((data.average_scores?.accuracy || 0) * 100).toFixed(1)}%
                  </td>
                  <td className="text-center py-4 px-4 text-gray-700">
                    {((data.average_scores?.relevance || 0) * 100).toFixed(1)}%
                  </td>
                  <td className="text-center py-4 px-4 text-gray-700">
                    {(data.average_latency_ms || 0).toFixed(0)}ms
                  </td>
                  <td className="text-center py-4 px-4 text-gray-700">
                    ${(data.average_cost || 0).toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </motion.div>

      {/* Latest Recommendation */}
      {analytics.latest_recommendation && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.6 }}
          className="bg-white rounded-2xl p-6 shadow-sm border border-gray-100"
        >
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Latest Recommendation</h3>
          <p className="text-gray-600 leading-relaxed">
            {analytics.latest_recommendation.summary}
          </p>
        </motion.div>
      )}
    </div>
  );
};

export default AnalyticsDashboard;
