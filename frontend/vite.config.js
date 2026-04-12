import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],

  // Tell Vite's esbuild transformer to use the JSX loader for .js source files.
  // This fixes the `vite:import-analysis` parse error that fires before the
  // React plugin gets a chance to transform JSX in .js files.
  esbuild: {
    loader: 'jsx',
    include: /src\/.*\.js$/,
    exclude: [],
  },

  // Same fix for dependency pre-bundling (esbuild runs separately there).
  optimizeDeps: {
    esbuildOptions: {
      loader: {
        '.js': 'jsx',
      },
    },
  },

  server: {
    port: 3000,
    proxy: {
      '/upload': 'http://localhost:8000',
      '/query': 'http://localhost:8000',
      '/pipelines': 'http://localhost:8000',
      '/sessions': 'http://localhost:8000',
      '/preference': 'http://localhost:8000',
      '/custom-pipeline': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
    },
  },

  build: {
    outDir: 'build',
    sourcemap: false,
  },
});
