import React from 'react';
import { motion } from 'framer-motion';
import { 
  SparklesIcon,
  ChartBarIcon,
  CpuChipIcon,
  BoltIcon,
  QuestionMarkCircleIcon
} from '@heroicons/react/24/outline';
import HelpTooltip from './HelpTooltip';

const Hero = () => {
  const features = [
    {
      icon: CpuChipIcon,
      title: '4 Pipeline Strategies',
      description: 'Compare different chunking, embedding, and reranking strategies',
      color: 'blue'
    },
    {
      icon: SparklesIcon,
      title: 'AI-Powered Evaluation',
      description: 'Gemini AI judges accuracy, relevance, and quality',
      color: 'purple'
    },
    {
      icon: ChartBarIcon,
      title: 'Visual Analytics',
      description: 'Beautiful dashboards showing performance insights',
      color: 'green'
    },
    {
      icon: BoltIcon,
      title: 'Real-time Comparison',
      description: 'Run all pipelines in parallel and see results instantly',
      color: 'orange'
    },
  ];

  const colorClasses = {
    blue: 'bg-blue-50 text-blue-600',
    purple: 'bg-purple-50 text-purple-600',
    green: 'bg-green-50 text-green-600',
    orange: 'bg-orange-50 text-orange-600',
  };

  return (
    <div className="text-center max-w-4xl mx-auto pt-8 pb-4">
      {/* Main Title */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
      >
        <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-blue-50 text-blue-600 text-sm font-medium mb-6">
          <SparklesIcon className="w-4 h-4" />
          <span>MLOps Pipeline Optimization</span>
        </div>
        
        <h1 className="text-4xl md:text-5xl lg:text-6xl font-bold text-gray-900 mb-6 leading-tight tracking-tight">
          Find Your{' '}
          <motion.span 
            className="bg-gradient-to-r from-blue-500 via-purple-500 to-blue-500 bg-clip-text text-transparent bg-[length:200%_auto]"
            animate={{ backgroundPosition: ['0%', '100%', '0%'] }}
            transition={{ duration: 5, repeat: Infinity, ease: 'linear' }}
          >
            Optimal RAG
          </motion.span>
          {' '}Configuration
        </h1>
        
        <p className="text-lg md:text-xl text-gray-600 mb-8 max-w-2xl mx-auto leading-relaxed">
          Stop guessing. Upload your documents and let AI compare 4 different 
          RAG strategies to find the best approach for your data.
        </p>
      </motion.div>

      {/* Features Grid */}
      <motion.div
        initial={{ opacity: 0, y: 30 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.2 }}
        className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mt-12"
      >
        {features.map((feature, index) => (
          <motion.div
            key={feature.title}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.3 + index * 0.1 }}
            className="bg-white rounded-2xl p-5 border border-gray-100 shadow-sm hover:shadow-md hover:-translate-y-0.5 transition-all duration-200 text-left"
          >
            <div className={`w-10 h-10 rounded-xl ${colorClasses[feature.color]} flex items-center justify-center mb-3`}>
              <feature.icon className="w-5 h-5" />
            </div>
            <h3 className="text-gray-900 font-semibold mb-1">{feature.title}</h3>
            <p className="text-sm text-gray-500">{feature.description}</p>
          </motion.div>
        ))}
      </motion.div>

      {/* Stats */}
      <motion.div
        initial={{ opacity: 0, y: 30 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.5 }}
        className="flex flex-wrap justify-center gap-12 mt-12 py-8 border-t border-gray-100"
      >
        {[
          { value: '4', label: 'Pipeline Strategies' },
          { value: '5', label: 'Quality Metrics' },
          { value: '~2s', label: 'Avg Response Time' },
          { value: '100%', label: 'Open Source' },
        ].map((stat, index) => (
          <div key={stat.label} className="text-center">
            <div className="text-3xl md:text-4xl font-bold text-gray-900">{stat.value}</div>
            <div className="text-sm text-gray-500 mt-1">{stat.label}</div>
          </div>
        ))}
      </motion.div>
    </div>
  );
};

export default Hero;
