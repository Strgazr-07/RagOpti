import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { QuestionMarkCircleIcon, XMarkIcon } from '@heroicons/react/24/outline';

const HelpTooltip = ({ title, content, position = 'right' }) => {
  const [isOpen, setIsOpen] = useState(false);

  const positionClasses = {
    right: 'left-full ml-2 top-1/2 -translate-y-1/2',
    left: 'right-full mr-2 top-1/2 -translate-y-1/2',
    top: 'bottom-full mb-2 left-1/2 -translate-x-1/2',
    bottom: 'top-full mt-2 left-1/2 -translate-x-1/2',
  };

  const arrowClasses = {
    right: 'left-0 -translate-x-1 top-1/2 -translate-y-1/2 border-r-white/10',
    left: 'right-0 translate-x-1 top-1/2 -translate-y-1/2 border-l-white/10',
    top: 'bottom-0 translate-y-1 left-1/2 -translate-x-1/2 border-t-white/10',
    bottom: 'top-0 -translate-y-1 left-1/2 -translate-x-1/2 border-b-white/10',
  };

  return (
    <div className="relative inline-flex">
      <button
        onClick={() => setIsOpen(!isOpen)}
        onMouseEnter={() => setIsOpen(true)}
        onMouseLeave={() => setIsOpen(false)}
        className="p-1 rounded-full text-gray-400 hover:text-blue-500 hover:bg-blue-50 transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-blue-200"
        aria-label="Help"
      >
        <QuestionMarkCircleIcon className="w-5 h-5" />
      </button>

      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            transition={{ duration: 0.15 }}
            className={`absolute z-50 ${positionClasses[position]}`}
          >
            <div className="w-72 p-4 bg-white rounded-xl shadow-xl border border-gray-100">
              <div className="flex items-start justify-between mb-2">
                <h4 className="font-semibold text-gray-900 text-sm">{title}</h4>
                <button
                  onClick={() => setIsOpen(false)}
                  className="p-0.5 rounded text-gray-400 hover:text-gray-600"
                >
                  <XMarkIcon className="w-4 h-4" />
                </button>
              </div>
              <p className="text-sm text-gray-600 leading-relaxed">{content}</p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default HelpTooltip;
