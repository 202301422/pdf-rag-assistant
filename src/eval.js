import 'dotenv/config';
import { DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K, retrieve } from './retrieve.js';
import { vectorStore } from './vectorStore.js';

/**
 * In-scope retrieval evaluation test cases for the indexed research papers.
 */
export const testCases = [
  {
    question: 'What is the difference between RAG-Sequence and RAG-Token models?',
    expectedFile: '2005.11401v4.pdf',
    expectedPage: 3,
  },
  {
    question: 'Which pre-trained retriever and generator models do the authors use in RAG?',
    expectedFile: '2005.11401v4.pdf',
    expectedPage: 3,
  },
  {
    question: 'What non-parametric memory index is used in the RAG paper?',
    expectedFile: '2005.11401v4.pdf',
    expectedPage: 19,
  },
  {
    question:
      'Why does the Transformer use scaled dot-product attention instead of regular dot-product attention?',
    expectedFile: '1706.03762v7.pdf',
    expectedPage: 4,
  },
  {
    question: 'How many encoder and decoder layers are in the base Transformer model?',
    expectedFile: '1706.03762v7.pdf',
    expectedPage: 3,
  },
  {
    question: 'What optimizer and learning rate schedule were used to train the Transformer?',
    expectedFile: '1706.03762v7.pdf',
    expectedPage: 7,
  },
  {
    question:
      'Compare how the Transformer paper and the RAG paper use sequence-to-sequence architectures.',
    expectedFile: '1706.03762v7.pdf',
    expectedPage: 2,
  },
  {
    question: 'What are the main limitations or failure cases mentioned in the RAG paper?',
    expectedFile: '2005.11401v4.pdf',
    expectedPage: 6,
  },
];

/**
 * Out-of-scope queries that should yield 0 chunks above the similarity threshold.
 */
export const outOfScopeCases = [
  'How do I configure a MongoDB Atlas connection string in Express.js?',
  'What was the winner of the 2024 IPL?',
  'What is the recipe for making butter chicken?',
];

function formatRetrievedSummary(results) {
  if (results.length === 0) {
    return `none (0 chunks >= ${DEFAULT_SIMILARITY_THRESHOLD.toFixed(2)})`;
  }
  return results
    .map((r) => `[${r.metadata.file}, p. ${r.metadata.page}] (${r.score.toFixed(3)})`)
    .join(', ');
}

function printSummaryTable({ hits, inScopeTotal, hitRate, rejections, outOfScopeTotal, rejectionRate }) {
  const rows = [
    ['In-Scope Retrieval Hit Rate', `${hits}/${inScopeTotal}`, `${hitRate.toFixed(1)}%`],
    ['Out-of-Scope Rejection Rate', `${rejections}/${outOfScopeTotal}`, `${rejectionRate.toFixed(1)}%`],
  ];

  const col1 = Math.max('Metric'.length, ...rows.map((r) => r[0].length));
  const col2 = Math.max('Passed'.length, ...rows.map((r) => r[1].length));
  const col3 = Math.max('Rate'.length, ...rows.map((r) => r[2].length));

  const border = `+-${'-'.repeat(col1)}-+-${'-'.repeat(col2)}-+-${'-'.repeat(col3)}-+`;
  const formatRow = (a, b, c) =>
    `| ${a.padEnd(col1)} | ${b.padEnd(col2)} | ${c.padStart(col3)} |`;

  console.log('=== Evaluation Summary ===');
  console.log(border);
  console.log(formatRow('Metric', 'Passed', 'Rate'));
  console.log(border);
  for (const [metric, passed, rate] of rows) {
    console.log(formatRow(metric, passed, rate));
  }
  console.log(border);
}

/**
 * Evaluate in-scope retrieval hit rate and out-of-scope rejection rate.
 */
export async function runEvaluation(
  inScope = testCases,
  outOfScope = outOfScopeCases
) {
  const records = await vectorStore.load();
  if (records.length === 0) {
    console.log('Vector store is empty. Drop PDF files into docs/ and run "npm run ingest" first.');
    return {
      hits: 0,
      inScopeTotal: inScope.length,
      hitRate: 0,
      rejections: 0,
      outOfScopeTotal: outOfScope.length,
      rejectionRate: 0,
    };
  }

  console.log(
    `Evaluating ${inScope.length} in-scope + ${outOfScope.length} out-of-scope queries (topK=${DEFAULT_TOP_K}, minScore=${DEFAULT_SIMILARITY_THRESHOLD.toFixed(2)})...\n`
  );

  console.log('--- In-Scope Retrieval Tests ---');
  let hits = 0;

  for (let i = 0; i < inScope.length; i++) {
    const { question, expectedFile, expectedPage } = inScope[i];
    const results = await retrieve(question);
    const isHit = results.some(
      (chunk) =>
        chunk.metadata?.file === expectedFile && chunk.metadata?.page === expectedPage
    );

    if (isHit) hits += 1;

    console.log(`${i + 1}. [${isHit ? 'HIT ' : 'MISS'}] "${question}"`);
    console.log(`   Expected:  [${expectedFile}, p. ${expectedPage}]`);
    console.log(`   Retrieved: ${formatRetrievedSummary(results)}\n`);
  }

  console.log('--- Out-of-Scope Rejection Tests ---');
  let rejections = 0;

  for (let i = 0; i < outOfScope.length; i++) {
    const question = outOfScope[i];
    const results = await retrieve(question);
    const isRejected = results.length === 0;

    if (isRejected) rejections += 1;

    console.log(`${i + 1}. [${isRejected ? 'PASS' : 'FAIL'}] "${question}"`);
    console.log(`   Expected:  0 chunks >= ${DEFAULT_SIMILARITY_THRESHOLD.toFixed(2)}`);
    console.log(`   Retrieved: ${formatRetrievedSummary(results)}\n`);
  }

  const hitRate = inScope.length > 0 ? (hits / inScope.length) * 100 : 0;
  const rejectionRate = outOfScope.length > 0 ? (rejections / outOfScope.length) * 100 : 0;

  printSummaryTable({
    hits,
    inScopeTotal: inScope.length,
    hitRate,
    rejections,
    outOfScopeTotal: outOfScope.length,
    rejectionRate,
  });

  return {
    hits,
    inScopeTotal: inScope.length,
    hitRate,
    rejections,
    outOfScopeTotal: outOfScope.length,
    rejectionRate,
  };
}

runEvaluation().catch((error) => {
  console.error('Evaluation failed:', error.message);
  process.exitCode = 1;
});
