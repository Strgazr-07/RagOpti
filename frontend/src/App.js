import React, { useState, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import Header from './components/Header';
import Hero from './components/Hero';
import FileUpload from './components/FileUpload';
import QueryInterface from './components/QueryInterface';
import ResultsDashboard from './components/ResultsDashboard';
import PipelineConfigs from './components/PipelineConfigs';
import AnalyticsDashboard from './components/AnalyticsDashboard';
import CustomPipelineAnalysis from './components/CustomPipelineAnalysis';
import Footer from './components/Footer';

function App() {
  const [sessionId, setSessionId] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [queryResults, setQueryResults] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('upload'); // upload, query, results, analytics

  const handleUploadSuccess = useCallback((data) => {
    setSessionId(data.session_id);
    setDocuments(data.documents || []);
    setActiveTab('query');
  }, []);

  const handleQueryResults = useCallback((results) => {
    setQueryResults(results);
    setActiveTab('results');
  }, []);

  const resetSession = useCallback(() => {
    setSessionId(null);
    setDocuments([]);
    setQueryResults(null);
    setActiveTab('upload');
  }, []);

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col">
      {/* Main Content */}
      <div className="relative flex-1 flex flex-col">
        <Header 
          sessionId={sessionId} 
          onReset={resetSession}
          activeTab={activeTab}
          setActiveTab={setActiveTab}
        />

        <main className="flex-1 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full">
          <AnimatePresence mode="wait">
            {!sessionId && activeTab === 'upload' && (
              <motion.div
                key="hero"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -20 }}
                transition={{ duration: 0.4 }}
              >
                <Hero />
                <div className="mt-12">
                  <FileUpload 
                    onUploadSuccess={handleUploadSuccess}
                    isLoading={isLoading}
                    setIsLoading={setIsLoading}
                  />
                </div>
                <div className="mt-16">
                  <PipelineConfigs />
                </div>
              </motion.div>
            )}

            {sessionId && activeTab === 'query' && (
              <motion.div
                key="query"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -20 }}
                transition={{ duration: 0.4 }}
              >
                <QueryInterface
                  sessionId={sessionId}
                  documents={documents}
                  onQueryResults={handleQueryResults}
                  isLoading={isLoading}
                  setIsLoading={setIsLoading}
                />
              </motion.div>
            )}

            {sessionId && activeTab === 'results' && queryResults && (
              <motion.div
                key="results"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -20 }}
                transition={{ duration: 0.4 }}
              >
                <ResultsDashboard
                  results={queryResults}
                  onNewQuery={() => setActiveTab('query')}
                  sessionId={sessionId}
                />
              </motion.div>
            )}

            {sessionId && activeTab === 'analytics' && (
              <motion.div
                key="analytics"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -20 }}
                transition={{ duration: 0.4 }}
              >
                <AnalyticsDashboard sessionId={sessionId} />
              </motion.div>
            )}

            {sessionId && activeTab === 'pipelines' && (
              <motion.div
                key="pipelines"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -20 }}
                transition={{ duration: 0.4 }}
              >
                <CustomPipelineAnalysis sessionId={sessionId} />
              </motion.div>
            )}
          </AnimatePresence>
        </main>

        <Footer />
      </div>
    </div>
  );
}

export default App;
