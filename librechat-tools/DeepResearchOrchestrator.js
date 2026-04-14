const { ResearchPlannerTool } = require('./ResearchPlannerTool');
const { DeepSearchTool } = require('./DeepSearchTool');
const { ResearchCriticTool } = require('./ResearchCriticTool');
const { ReportWriterTool } = require('./ReportWriterTool');

/**
 * Deep Research Workflow Orchestrator for LibreChat
 * Manages the complete research workflow: Plan → Search → Critique → Write
 * Can be used as a meta-tool or called directly
 */
class DeepResearchOrchestrator {
  constructor() {
    this.planner = new ResearchPlannerTool();
    this.searcher = new DeepSearchTool();
    this.critic = new ResearchCriticTool();
    this.writer = new ReportWriterTool();
    this.maxIterations = 2;
  }

  /**
   * Execute complete deep research workflow
   * @param {string} query - Research query
   * @returns {Promise<object>} - Complete research report
   */
  async execute(query) {
    console.log(`\n🔍 Starting Deep Research for: "${query}"\n`);

    try {
      // Phase 1: Planning
      console.log('📋 Phase 1: Planning research...');
      const planResult = await this.planner._call(query);
      const plan = JSON.parse(planResult);
      console.log(`   Complexity: ${plan.complexity}`);
      console.log(`   Searches planned: ${plan.search_count}\n`);

      // Phase 2: Execution
      console.log('🔎 Phase 2: Executing searches...');
      let searchResults = [];
      
      for (let i = 0; i < plan.searches.length; i++) {
        const searchItem = plan.searches[i];
        console.log(`   Search ${i + 1}/${plan.searches.length}: ${searchItem.query}`);
        
        const searchInput = JSON.stringify({
          query: searchItem.query,
          reason: searchItem.reason
        });
        
        const result = await this.searcher._call(searchInput);
        searchResults.push(JSON.parse(result));
      }
      console.log(`   Completed ${searchResults.length} searches\n`);

      // Phase 3: Critique & Reflection
      console.log('🧐 Phase 3: Reviewing research quality...');
      let iterations = 0;
      
      const reviewInput = JSON.stringify({
        original_query: query,
        search_results: searchResults
      });
      
      let review = JSON.parse(await this.critic._call(reviewInput));
      console.log(`   Review: ${review.reason}\n`);

      while (review.needs_more_search && iterations < this.maxIterations) {
        iterations++;
        console.log(`🔄 Reflection iteration ${iterations}/${this.maxIterations}`);
        
        // Execute follow-up searches
        for (const followUpQuery of review.follow_up_queries) {
          console.log(`   Follow-up search: ${followUpQuery}`);
          const result = await this.searcher._call(followUpQuery);
          searchResults.push(JSON.parse(result));
        }
        
        // Re-review
        const newReviewInput = JSON.stringify({
          original_query: query,
          search_results: searchResults
        });
        review = JSON.parse(await this.critic._call(newReviewInput));
        console.log(`   Updated review: ${review.reason}\n`);
      }

      console.log(`✅ Research complete. Iterations used: ${iterations}\n`);

      // Phase 4: Report Generation
      console.log('📝 Phase 4: Generating report...');
      const writerInput = JSON.stringify({
        original_query: query,
        research_inputs: searchResults
      });
      
      const reportResult = JSON.parse(await this.writer._call(writerInput));
      console.log('✅ Report generated successfully!\n');

      // Return complete result
      return {
        success: true,
        query: query,
        plan: plan,
        iterations_used: iterations,
        total_searches: searchResults.length,
        report: reportResult,
        timestamp: new Date().toISOString()
      };
    } catch (error) {
      console.error('❌ Error in deep research workflow:', error);
      return {
        success: false,
        error: error.message,
        query: query
      };
    }
  }
}

// Export for use in LibreChat
module.exports = DeepResearchOrchestrator;

// Example usage
if (require.main === module) {
  async function main() {
    const orchestrator = new DeepResearchOrchestrator();
    const query = process.argv[2] || 'Impact of artificial intelligence on healthcare';
    
    const result = await orchestrator.execute(query);
    
    if (result.success) {
      console.log('\n' + '='.repeat(80));
      console.log(result.report.markdown_report);
      console.log('='.repeat(80));
    } else {
      console.error('\nWorkflow failed:', result.error);
    }
  }
  
  main().catch(console.error);
}
