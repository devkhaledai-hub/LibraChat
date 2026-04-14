/**
 * Index file for LibreChat Deep Search Tools
 * Export all custom tools for easy import
 */

const DeepSearchTool = require('./DeepSearchTool');
const ResearchPlannerTool = require('./ResearchPlannerTool');
const ResearchCriticTool = require('./ResearchCriticTool');
const ReportWriterTool = require('./ReportWriterTool');

module.exports = {
  DeepSearchTool,
  ResearchPlannerTool,
  ResearchCriticTool,
  ReportWriterTool
};
