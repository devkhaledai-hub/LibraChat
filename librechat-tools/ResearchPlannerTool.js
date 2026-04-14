const { Tool } = require('langchain/tools');

/**
 * Research Planner Tool for LibreChat
 * Analyzes research queries and creates optimal search plans
 */
class ResearchPlannerTool extends Tool {
  constructor(fields) {
    super();
    this.name = 'research-planner';
    this.description = 'Analyze research queries and create detailed search plans with complexity assessment and multiple search strategies.';
    this.description_for_model = `// Analyze research queries and create comprehensive search plans.
// Determines complexity level (simple/medium/complex).
// Generates 3, 5, or 8 specific search queries based on complexity.
// Each query targets different aspects: overview, recent news, academic research, 
// practical applications, critical perspectives, historical context, future trends, comparisons.
// Input: research query string
// Output: JSON with complexity, search_count, and array of searches with query and reason.`;
  }

  /**
   * Analyze query and generate search plan
   */
  async _call(input) {
    try {
      const query = typeof input === 'string' ? input : input.query || '';
      const queryLower = query.toLowerCase();

      // Analyze complexity
      const complexityKeywords = [
        'compare', 'versus', 'vs', 'difference',
        'impact', 'effect', 'influence', 'cause',
        'history', 'evolution', 'development',
        'pros and cons', 'advantages', 'disadvantages',
        'comprehensive', 'analysis', 'evaluation'
      ];

      let complexityScore = 0;
      for (const keyword of complexityKeywords) {
        if (queryLower.includes(keyword)) {
          complexityScore++;
        }
      }

      // Determine complexity and search count
      let complexity, searchCount;
      if (complexityScore >= 3) {
        complexity = 'complex';
        searchCount = 8;
      } else if (complexityScore >= 1) {
        complexity = 'medium';
        searchCount = 5;
      } else {
        complexity = 'simple';
        searchCount = 3;
      }

      // Generate search queries
      const searches = this.generateSearchQueries(query, searchCount);

      const result = {
        complexity: complexity,
        search_count: searchCount,
        searches: searches
      };

      return JSON.stringify(result);
    } catch (error) {
      return `Error planning research: ${error.message}`;
    }
  }

  /**
   * Generate diverse, non-overlapping search queries
   */
  generateSearchQueries(query, count) {
    const searches = [];

    // Base search
    searches.push({
      query: query,
      reason: 'Primary research on the main topic'
    });

    if (count >= 3) {
      searches.push(
        {
          query: `${query} 2024 2025 recent developments`,
          reason: 'Recent developments and news'
        },
        {
          query: `${query} research study analysis academic`,
          reason: 'Expert analysis and academic sources'
        }
      );
    }

    if (count >= 5) {
      searches.push(
        {
          query: `${query} practical applications case studies examples`,
          reason: 'Practical applications and real-world examples'
        },
        {
          query: `${query} criticism limitations challenges controversies`,
          reason: 'Critical perspectives and limitations'
        }
      );
    }

    if (count >= 8) {
      searches.push(
        {
          query: `${query} history background context evolution`,
          reason: 'Historical context and evolution'
        },
        {
          query: `${query} future trends predictions 2025 2026`,
          reason: 'Future trends and predictions'
        },
        {
          query: `${query} comparison alternatives vs versus`,
          reason: 'Comparative analysis with alternatives'
        }
      );
    }

    return searches.slice(0, count);
  }
}

module.exports = ResearchPlannerTool;
