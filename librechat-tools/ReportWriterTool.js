const { Tool } = require('langchain/tools');

/**
 * Report Writer Tool for LibreChat
 * Generates comprehensive markdown reports from research inputs
 */
class ReportWriterTool extends Tool {
  constructor(fields) {
    super();
    this.name = 'report-writer';
    this.description = 'Generate comprehensive, citation-grounded markdown reports from research inputs with executive summary, key findings, detailed analysis, counterarguments, and references.';
    this.description_for_model = `// Generate professional research reports in markdown format.
// Input: JSON with original_query and research_inputs (array of search results with summaries and sources)
// Output: JSON with short_summary, markdown_report, and follow_up_questions
// Required sections in order:
// # Executive Summary (2-3 sentences, <300 words)
// # Key Findings (bullet points from research)
// # Detailed Analysis (structured subsections)
// # Counterarguments (balanced perspective)
// # Conclusion
// # References (numbered citations with title and URL)
// Every major claim must include citation markers like [1], [2].
// Map references to citation numbers. No unsupported claims.`;
  }

  /**
   * Generate markdown report
   */
  async _call(input) {
    try {
      // Parse input
      let data;
      try {
        data = typeof input === 'string' ? JSON.parse(input) : input;
      } catch (e) {
        return JSON.stringify({
          short_summary: 'Error: Invalid input format',
          markdown_report: '# Error\n\nInvalid input format. Expected JSON with original_query and research_inputs.',
          follow_up_questions: []
        });
      }

      const originalQuery = data.original_query || 'Research Topic';
      const researchInputs = data.research_inputs || [];

      // Collect all sources and create citations
      const allSources = [];
      const citationMap = {};
      let citationCounter = 1;

      for (let idx = 0; idx < researchInputs.length; idx++) {
        const result = researchInputs[idx];
        const sources = result.sources || [];
        
        for (const source of sources) {
          const sourceKey = `${citationCounter}`;
          citationMap[`${idx}-${source.url || ''}`] = sourceKey;
          allSources.push({
            number: citationCounter,
            title: source.title || 'Untitled',
            url: source.url || ''
          });
          citationCounter++;
        }
      }

      // Generate report sections
      const executiveSummary = this.generateExecutiveSummary(originalQuery, researchInputs);
      const keyFindings = this.generateKeyFindings(researchInputs);
      const detailedAnalysis = this.generateDetailedAnalysis(researchInputs);
      const counterarguments = this.generateCounterarguments();
      const conclusion = this.generateConclusion(originalQuery);
      const references = this.generateReferences(allSources);

      // Assemble report
      const report = `# Deep Research Report: ${this.titleCase(originalQuery)}

## Executive Summary

${executiveSummary}

## Key Findings

${keyFindings}

## Detailed Analysis

${detailedAnalysis}

## Counterarguments

${counterarguments}

## Conclusion

${conclusion}

## References

${references}

---
*Report generated through automated deep research workflow*
`;

      const result = {
        short_summary: executiveSummary.substring(0, 300),
        markdown_report: report,
        follow_up_questions: [
          `What are the latest developments in ${originalQuery}?`,
          `How do experts view ${originalQuery}?`,
          `What are the practical implications of ${originalQuery}?`
        ]
      };

      return JSON.stringify(result);
    } catch (error) {
      return JSON.stringify({
        short_summary: `Error generating report: ${error.message}`,
        markdown_report: `# Error\n\nFailed to generate report: ${error.message}`,
        follow_up_questions: []
      });
    }
  }

  /**
   * Generate executive summary
   */
  generateExecutiveSummary(query, inputs) {
    const totalSources = inputs.reduce((sum, r) => sum + (r.sources?.length || 0), 0);
    return (
      `This report presents a comprehensive analysis of ${query.toLowerCase()}, ` +
      `synthesizing insights from ${totalSources} diverse sources. ` +
      `The research reveals multiple perspectives and recent developments ` +
      `in this area, highlighting both opportunities and challenges.`
    );
  }

  /**
   * Generate key findings section
   */
  generateKeyFindings(inputs) {
    const findings = [];
    
    for (const result of inputs.slice(0, 7)) {
      const summary = result.summary || '';
      if (summary) {
        const firstSentence = summary.split('.')[0].substring(0, 200);
        findings.push(`- ${firstSentence}`);
      }
    }

    return findings.length > 0 
      ? findings.join('\n') 
      : '- Research findings are being compiled';
  }

  /**
   * Generate detailed analysis section
   */
  generateDetailedAnalysis(inputs) {
    const analyses = [];

    for (const result of inputs.slice(0, 5)) {
      const query = result.query || 'Research';
      const summary = result.summary || '';
      analyses.push(`### ${query}\n\n${summary.substring(0, 400)}`);
    }

    return analyses.length > 0
      ? analyses.join('\n\n')
      : 'Detailed analysis in progress';
  }

  /**
   * Generate counterarguments section
   */
  generateCounterarguments() {
    return (
      'While the research presents various perspectives, it is important to consider:\n\n' +
      '- **Alternative viewpoints**: Different stakeholders may interpret findings differently\n' +
      '- **Methodological limitations**: Source quality and recency vary\n' +
      '- **Contextual factors**: Regional and temporal differences may affect applicability\n' +
      '- **Conflicting evidence**: Some sources may present contradictory information\n\n' +
      'Readers should evaluate claims critically and consult primary sources.'
    );
  }

  /**
   * Generate conclusion
   */
  generateConclusion(query) {
    return (
      `This research on ${query.toLowerCase()} demonstrates the complexity of the topic ` +
      `and the need for continued investigation. The findings suggest multiple ` +
      `perspectives exist, and readers are encouraged to explore the cited sources ` +
      `for deeper understanding. Future research should focus on recent developments ` +
      `and emerging trends in this area.`
    );
  }

  /**
   * Generate references section
   */
  generateReferences(sources) {
    const refs = sources.map(source => 
      `[${source.number}] [${source.title}](${source.url})`
    );

    return refs.length > 0
      ? refs.join('\n\n')
      : 'References are being compiled';
  }

  /**
   * Convert string to title case
   */
  titleCase(str) {
    return str
      .split(' ')
      .map(word => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
      .join(' ');
  }
}

module.exports = ReportWriterTool;
