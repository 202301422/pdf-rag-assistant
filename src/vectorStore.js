import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_STORE_PATH = path.resolve(__dirname, '..', 'data', 'vectors.json');

const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
  'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the', 'to', 'was', 'were',
  'will', 'with', 'this', 'these', 'those', 'they', 'their', 'what', 'which',
  'who', 'whom', 'how', 'when', 'where', 'why', 'can', 'could', 'should', 'would',
  'do', 'does', 'did', 'have', 'had', 'not', 'no', 'but', 'if', 'into', 'than',
  'then', 'we', 'you', 'your', 'our', 'about', 'all', 'also', 'any', 'both',
  'each', 'more', 'most', 'other', 'some', 'such', 'only', 'own', 'same', 'so',
  'too', 'very', 'just', 'between', 'during', 'before', 'after', 'above', 'below',
]);

/**
 * Tokenize text into lowercase alphanumeric terms, stripping punctuation and stopwords.
 *
 * @param {string} text
 * @returns {string[]}
 */
export function tokenize(text) {
  if (!text || typeof text !== 'string') return [];
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((token) => token.length > 0 && !STOPWORDS.has(token));
}

/**
 * Compute Okapi BM25 scores for a query across an array of document strings.
 *
 * @param {string} query
 * @param {string[]} documents
 * @param {object} [options]
 * @param {number} [options.k1=1.5]
 * @param {number} [options.b=0.75]
 * @returns {number[]}
 */
export function computeBm25Scores(query, documents, { k1 = 1.5, b = 0.75 } = {}) {
  const docCount = documents.length;
  if (docCount === 0) return [];

  const queryTokens = tokenize(query);
  if (queryTokens.length === 0) {
    return new Array(docCount).fill(0);
  }

  const uniqueQueryTerms = [...new Set(queryTokens)];
  const docTokensList = documents.map((doc) => tokenize(doc));
  const totalTokens = docTokensList.reduce((sum, tokens) => sum + tokens.length, 0);
  const avgDocLength = totalTokens / docCount || 1;

  // Document frequency for each unique query term
  const df = new Map();
  for (const term of uniqueQueryTerms) {
    df.set(term, 0);
  }

  const docTermFreqs = docTokensList.map((tokens) => {
    const tfMap = new Map();
    for (const token of tokens) {
      tfMap.set(token, (tfMap.get(token) ?? 0) + 1);
    }
    for (const term of uniqueQueryTerms) {
      if (tfMap.has(term)) {
        df.set(term, df.get(term) + 1);
      }
    }
    return { tfMap, length: tokens.length };
  });

  // Compute Lucene-style non-negative BM25 IDF per query term
  const idf = new Map();
  for (const term of uniqueQueryTerms) {
    const termDf = df.get(term) ?? 0;
    idf.set(term, Math.log(1 + (docCount - termDf + 0.5) / (termDf + 0.5)));
  }

  return docTermFreqs.map(({ tfMap, length }) => {
    let score = 0;
    const lengthNorm = 1 - b + b * (length / avgDocLength);

    for (const term of queryTokens) {
      const tf = tfMap.get(term) ?? 0;
      if (tf === 0) continue;
      const termIdf = idf.get(term) ?? 0;
      score += termIdf * ((tf * (k1 + 1)) / (tf + k1 * lengthNorm));
    }

    return score;
  });
}

/**
 * Compute cosine similarity between two numeric vectors.
 * Returns a value in [-1, 1], or 0 if either vector has zero magnitude.
 *
 * @param {number[]} vecA
 * @param {number[]} vecB
 * @returns {number}
 */
export function cosineSimilarity(vecA, vecB) {
  if (!Array.isArray(vecA) || !Array.isArray(vecB) || vecA.length === 0 || vecA.length !== vecB.length) {
    return 0;
  }

  let dotProduct = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < vecA.length; i++) {
    const a = vecA[i];
    const b = vecB[i];
    dotProduct += a * b;
    normA += a * a;
    normB += b * b;
  }

  const denominator = Math.sqrt(normA) * Math.sqrt(normB);
  if (denominator === 0) return 0;

  return dotProduct / denominator;
}

/**
 * Modular local JSON vector store.
 * Keeping save/load/search behind this interface makes it straightforward
 * to swap in MongoDB Atlas Vector Search or another database later.
 */
export class VectorStore {
  /**
   * @param {string} [filePath]
   */
  constructor(filePath = DEFAULT_STORE_PATH) {
    this.filePath = filePath;
  }

  /**
   * Persist an array of vector records to disk.
   * Each record has the shape: { id, text, embedding, metadata: { file, page } }.
   *
   * @param {Array<{ id: string, text: string, embedding: number[], metadata: { file: string, page: number } }>} records
   */
  async save(records) {
    await fs.mkdir(path.dirname(this.filePath), { recursive: true });
    await fs.writeFile(this.filePath, JSON.stringify(records, null, 2), 'utf-8');
  }

  /**
   * Load all stored vector records from disk.
   * Returns an empty array if the vector store file does not exist yet.
   *
   * @returns {Promise<Array<{ id: string, text: string, embedding: number[], metadata: { file: string, page: number } }>>}
   */
  async load() {
    try {
      const raw = await fs.readFile(this.filePath, 'utf-8');
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch (error) {
      if (error.code === 'ENOENT') {
        return [];
      }
      throw new Error(`Failed to load vector store from ${this.filePath}: ${error.message}`);
    }
  }

  /**
   * Search stored vectors by cosine similarity against a query embedding.
   *
   * @param {number[]} queryEmbedding
   * @param {number} [topK=8]
   * @returns {Promise<Array<{ id: string, text: string, metadata: { file: string, page: number }, score: number }>>}
   */
  async search(queryEmbedding, topK = 8) {
    const records = await this.load();
    if (records.length === 0) {
      return [];
    }

    const scored = records.map((record) => ({
      id: record.id,
      text: record.text,
      metadata: record.metadata,
      score: cosineSimilarity(queryEmbedding, record.embedding),
    }));

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, topK);
  }

  /**
   * Hybrid search combining dense cosine similarity (0.7) and normalized BM25 (0.3).
   * Rejects out-of-scope queries immediately if the maximum vector similarity is below minVectorScore.
   *
   * @param {string} query
   * @param {number[]} queryEmbedding
   * @param {object} [options]
   * @param {number} [options.topK=8]
   * @param {number} [options.minVectorScore=0.35]
   * @returns {Promise<Array<{ id: string, text: string, metadata: { file: string, page: number }, score: number, vectorScore: number, bm25Score: number }>>}
   */
  async hybridSearch(query, queryEmbedding, { topK = 8, minVectorScore = 0.35 } = {}) {
    const records = await this.load();
    if (records.length === 0) {
      return [];
    }

    const vectorScores = records.map((record) =>
      cosineSimilarity(queryEmbedding, record.embedding)
    );
    const maxVectorScore = Math.max(...vectorScores);

    // Hallucination guardrail: if no chunk meets the dense similarity floor, reject as out-of-scope.
    if (maxVectorScore < minVectorScore) {
      return [];
    }

    const rawBm25Scores = computeBm25Scores(
      query,
      records.map((record) => record.text)
    );
    const maxBm25 = Math.max(...rawBm25Scores, 0);

    const combined = records.map((record, idx) => {
      const vectorScore = vectorScores[idx];
      const normalizedBm25Score = maxBm25 > 0 ? rawBm25Scores[idx] / maxBm25 : 0;
      const hybridScore = 0.7 * vectorScore + 0.3 * normalizedBm25Score;

      return {
        id: record.id,
        text: record.text,
        metadata: record.metadata,
        score: hybridScore,
        vectorScore,
        bm25Score: normalizedBm25Score,
      };
    });

    combined.sort((a, b) => b.score - a.score);
    return combined.slice(0, topK);
  }
}

export const vectorStore = new VectorStore();
