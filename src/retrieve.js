import 'dotenv/config';
import { pipeline } from '@huggingface/transformers';
import { vectorStore } from './vectorStore.js';

export const EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2';
export const DEFAULT_TOP_K = 8;
export const DEFAULT_SIMILARITY_THRESHOLD = 0.35;

let extractorPromise = null;

/**
 * Load and cache the local Hugging Face feature-extraction pipeline.
 *
 * @returns {Promise<any>}
 */
export async function getEmbeddingPipeline() {
  if (!extractorPromise) {
    extractorPromise = pipeline('feature-extraction', EMBEDDING_MODEL);
  }
  return extractorPromise;
}

/**
 * Generate normalized mean-pooled embeddings locally for one or more strings.
 *
 * @param {string[]} texts
 * @returns {Promise<number[][]>}
 */
export async function embedTexts(texts) {
  if (!Array.isArray(texts) || texts.length === 0) {
    return [];
  }

  const extractor = await getEmbeddingPipeline();
  const output = await extractor(texts, {
    pooling: 'mean',
    normalize: true,
  });

  const vectors = output.tolist();
  if (!Array.isArray(vectors) || vectors.length !== texts.length) {
    throw new Error('Local embedding pipeline returned an unexpected vector shape.');
  }

  return vectors;
}

/**
 * Embed a single search query using Xenova/all-MiniLM-L6-v2.
 *
 * @param {string} query
 * @returns {Promise<number[]>}
 */
export async function embedQuery(query) {
  const [vector] = await embedTexts([query]);
  if (!vector || vector.length === 0) {
    throw new Error('Local embedding model returned an empty vector for the query.');
  }
  return vector;
}

/**
 * Retrieve the top-K most relevant chunks using hybrid search (dense cosine + BM25),
 * returning [] immediately if the highest dense similarity score is below minScore.
 *
 * @param {string} query
 * @param {object} [options]
 * @param {number} [options.topK=8]
 * @param {number} [options.minScore=0.35]
 * @returns {Promise<Array<{ id: string, text: string, metadata: { file: string, page: number }, score: number, vectorScore: number, bm25Score: number }>>}
 */
export async function retrieve(
  query,
  { topK = DEFAULT_TOP_K, minScore = DEFAULT_SIMILARITY_THRESHOLD } = {}
) {
  if (!query || typeof query !== 'string' || !query.trim()) {
    throw new Error('Query must be a non-empty string.');
  }

  const trimmedQuery = query.trim();
  const queryEmbedding = await embedQuery(trimmedQuery);
  return vectorStore.hybridSearch(trimmedQuery, queryEmbedding, {
    topK,
    minVectorScore: minScore,
  });
}
