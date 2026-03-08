import React from 'react';
import { HeartIcon } from '@heroicons/react/24/solid';

const Footer = () => {
  return (
    <footer className="border-t border-gray-200 bg-white mt-auto">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
        <div className="flex flex-col md:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-1 text-gray-500 text-sm">
            <span>Built with</span>
            <HeartIcon className="w-4 h-4 text-red-500 animate-pulse" />
          </div>

          <div className="flex items-center gap-6">
            <a
              href="https://github.com/spshr"
              target="_blank"
              rel="noopener noreferrer"
              className="text-gray-500 hover:text-gray-900 transition-colors text-sm font-medium"
            >
              GitHub
            </a>
            <a
              href="https://linkedin.com/in/spshr"
              target="_blank"
              rel="noopener noreferrer"
              className="text-gray-500 hover:text-gray-900 transition-colors text-sm font-medium"
            >
              LinkedIn
            </a>
            <a
              href="mailto:contact@example.com"
              className="text-gray-500 hover:text-gray-900 transition-colors text-sm font-medium"
            >
              Contact
            </a>
          </div>

          <div className="text-gray-400 text-sm">
            © 2025 RAG Pipeline Optimizer
          </div>
        </div>
      </div>
    </footer>
  );
};

export default Footer;
