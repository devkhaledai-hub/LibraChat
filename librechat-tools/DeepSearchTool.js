const { Tool } = require('langchain/tools');
const { z } = require('zod');

/**
 * Deep Search Tool for LibreChat
 * Performs web searches using DuckDuckGo and returns structured results
 */
class DeepSearchTool extends Tool {
  constructor(fields) {
    super();
    this.name = 'deep-search';
    this.description = 'Perform comprehensive web searches and return structured results with summaries and credible sources. Use for research tasks requiring multiple perspectives.';
    this.description_for_model = `// Perform deep web searches for research purposes.
// Input should be a specific search query.
// Returns: summary of results, top 5 sources with URLs, and key findings.
// Use this tool multiple times with different queries for comprehensive research.
// Always include recent year (2024 or 2025) in queries for up-to-date information.`;
  }

  /**
   * Perform the search using DuckDuckGo
   */
  async _call(input) {
    try {
      // Parse input - can be JSON with query and reason, or just query string
      let query = input;
      let reason = '';
      
      try {
        const parsed = JSON.parse(input);
        query = parsed.query || input;
        reason = parsed.reason || '';
      } catch (e) {
        // Input is just a query string
      }

      // Import duckduckgo-search dynamically
      const { DDGS } = await import('duckduckgo-search');
      const ddgs = new DDGS();
      
      // Get search results
      const searchResults = await ddgs.text(query, { maxResults: 10 });
      
      if (!searchResults || searchResults.length === 0) {
        return JSON.stringify({
          query: query,
          summary: 'No results found for this query.',
          sources: [],
          key_findings: []
        });
      }

      // Extract top 5 sources
      const sources = searchResults
        .filter(r => r.href && r.title)
        .slice(0, 5)
        .map(r => ({
          title: r.title,
          url: r.href
        }));

      // Create summary from snippets
      const snippets = searchResults.slice(0, 5).map(r => r.body || '');
      const summary = snippets.join('\n\n').substring(0, 1500);

      // Extract key findings
      const keyFindings = searchResults
        .slice(0, 5)
        .map(r => r.body?.substring(0, 150))
        .filter(Boolean);

      const result = {
        query: query,
        reason: reason,
        summary: summary,
        sources: sources,
        key_findings: keyFindings
      };

      return JSON.stringify(result);
    } catch (error) {
      // Return error string instead of throwing (prevents agent crashes)
      return `Error performing search: ${error.message}. Please try a different query.`;
    }
  }
}

module.exports = DeepSearchTool;
