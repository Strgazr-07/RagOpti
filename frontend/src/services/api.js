import axios from 'axios';

// In Vite, use import.meta.env (not process.env).
// Empty string means relative URLs — the dev-server proxy (vite.config.js)
// and the production Nginx config both forward API calls to the backend.
const API_BASE_URL = import.meta.env.VITE_API_URL ?? '';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 300000, // 5 minutes timeout for long operations
});

export const uploadDocuments = async (files, sessionId = null) => {
  const formData = new FormData();
  files.forEach((file) => {
    formData.append('files', file);
  });
  
  if (sessionId) {
    formData.append('session_id', sessionId);
  }

  const response = await api.post('/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    timeout: 600000, // 10 minutes for upload/indexing
  });
  
  return response.data;
};

export const queryPipelines = async (sessionId, query) => {
  const response = await api.post('/query', {
    session_id: sessionId,
    query: query,
  }, {
    timeout: 180000, // 3 minutes for query
  });
  
  return response.data;
};

export const queryPipelinesMultiple = async (sessionId, queries) => {
  const response = await api.post('/query/batch', {
    session_id: sessionId,
    queries: queries,
  }, {
    timeout: 300000, // 5 minutes for multiple queries
  });
  
  return response.data;
};

export const getSessionHistory = async (sessionId) => {
  const response = await api.get(`/sessions/${sessionId}/history`);
  return response.data;
};

export const getSessionAnalytics = async (sessionId) => {
  const response = await api.get(`/sessions/${sessionId}/analytics`);
  return response.data;
};

export const getPipelineConfigs = async () => {
  const response = await api.get('/pipelines');
  return response.data;
};

export const deleteSession = async (sessionId) => {
  const response = await api.delete(`/sessions/${sessionId}`);
  return response.data;
};

export const healthCheck = async () => {
  const response = await api.get('/health');
  return response.data;
};

// ==================== CUSTOM PIPELINE APIs ====================

export const recordPreference = async (sessionId, query, preferredPipeline) => {
  const response = await api.post('/preference', {
    session_id: sessionId,
    query: query,
    preferred_pipeline: preferredPipeline,
  });
  return response.data;
};

export const getPreferences = async (sessionId) => {
  const response = await api.get(`/sessions/${sessionId}/preferences`);
  return response.data;
};

export const createCustomPipeline = async (sessionId, name, sourcePipelines, fusionStrategy = 'synthesize') => {
  const response = await api.post('/custom-pipeline/create', {
    session_id: sessionId,
    name: name,
    source_pipelines: sourcePipelines,
    fusion_strategy: fusionStrategy,
  });
  return response.data;
};

export const getCustomPipelines = async (sessionId) => {
  const response = await api.get(`/sessions/${sessionId}/custom-pipelines`);
  return response.data;
};

export const queryCustomPipeline = async (sessionId, customPipelineName, query) => {
  const response = await api.post('/custom-pipeline/query', {
    session_id: sessionId,
    custom_pipeline_name: customPipelineName,
    query: query,
  }, {
    timeout: 300000,
  });
  return response.data;
};

export default api;
