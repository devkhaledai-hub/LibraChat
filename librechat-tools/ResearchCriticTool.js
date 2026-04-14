const { Tool } = require('langchain/tools');

/**
 * Research Critic Tool for LibreChat
 * Reviews collected research and determines if more searches are needed
 */
class ResearchCriticTool extends Tool {
  constructor(fields) {
    super();
    this.name = 'research-critic';
    this.description = 'Review collected research summaries and sources to evaluate quality, identify gaps, and determine if additional searches are needed.';
    this.description_for_model = `// Act as a research quality reviewer and critic.
// Evaluate: source diversity, recency, evidence quality, missing perspectives,
// counterarguments, and coverage breadth/depth.
// Input: JSON with original_query and search_results (array of summaries and sources)
// Output: JSON with needs_more_search (boolean), follow_up_queries (array), reason (string)
// If quality is insufficient, set needs_more_search=true and provide 1-3 focused follow-up queries.
// If sufficient, set needs_more_search=false and keep follow_up_queries empty.`;
  }

  /**
   * Review research quality
   */
  async _call(input) {
    try {
      // Parse input
      let data;
      try {
        data = typeof input === 'string' ? JSON.parse(input) : input;
      } catch (e) {
        return JSON.stringify({
          needs_more_search: false,
          follow_up_queries: [],
          reason: 'Error parsing input: invalid JSON'
        });
      }

      const originalQuery = data.original_query || '';
      const searchResults = data.search_results || [];

      // Analyze search results
      const numResults = searchResults.length;
      const totalSources = searchResults.reduce(
        (sum, r) => sum + (r.sources?.length || 0),
        0
      );

      // Quality checks
      const issues = [];
      const followUps = [];

      // Check number of searches
      if (numResults < 3) {
        issues.push('Insufficient number of searches');
        followUps.push(`${originalQuery} comprehensive overview guide`);
      }

      // Check source diversity
      if (totalSources < 10) {
        issues.push('Limited source diversity');
        followUps.push(`${originalQuery} authoritative sources research`);
      }

      // Check for recent sources (2024-2025)
      const hasRecent = searchResults.some(r =>
        r.summary?.includes('2024') || r.summary?.includes('2025')
      );
      if (!hasRecent) {
        issues.push('Lacks recent developments');
        followUps.push(`${originalQuery} latest news 2024 2025`);
      }

      // Check for critical perspectives
      const hasCritical = searchResults.some(r => {
        const summary = (r.summary || '').toLowerCase();
        return (
          summary.includes('limitation') ||
          summary.includes('criticism') ||
          summary.includes('controversy') ||
          summary.includes('challenge')
        );
      });
      if (!hasCritical) {
        issues.push('Missing counterarguments');
        followUps.push(`${originalQuery} criticism limitations debate`);
      }

      // Decision: need more search if issues exist and less than 6 results
      const needsMore = issues.length > 0 && numResults < 6;

      const result = {
        needs_more_search: needsMore,
        follow_up_queries: needsMore ? followUps.slice(0, 3) : [],
        reason: issues.length > 0 ? issues.join('; ') : 'Research quality is sufficient'
      };

      return JSON.stringify(result);
    } catch (error) {
      return JSON.stringify({
        needs_more_search: false,
        follow_up_queries: [],
        reason: `Error in review: ${error.message}`
      });
    }
  }
}

module.exports = ResearchCriticTool;
