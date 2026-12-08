import 'dotenv/config';
import OpenAI from 'openai';
import { retrieve } from './retrieve.js';

export const GROQ_BASE_URL = 'https://api.groq.com/openai/v1';
export const GENERATION_MODEL =
  process.env.GROQ_MODEL?.trim() || 'openai/gpt-oss-120b';
export const NOT_FOUND_MESSAGE = "I couldn't find the answer in the uploaded PDFs.";

let cachedClient = null;

/**
 * Create or return a cached OpenAI-compatible client configured for Groq.
 *
 * @returns {OpenAI}
 */
export function getGroqClient() {
  if (cachedClient) {
    return cachedClient;
  }

  const apiKey = process.env.GROQ_API_KEY?.trim();
  if (!apiKey || apiKey === 'your_key_here') {
    throw new Error(
      'GROQ_API_KEY is missing or still set to the placeholder value. Set a valid key in your .env file.'
    );
  }

  cachedClient = new OpenAI({
    apiKey,
    baseURL: GROQ_BASE_URL,
  });
  return cachedClient;
}

const SYSTEM_PROMPT = `You are a strict, factual document assistant.
Answer the user's question ONLY using the provided PDF context excerpts.
Rules:
1. Never use outside knowledge, assumptions, or extrapolate beyond the provided context.
2. If the provided context does not contain enough information to answer the question, respond with: "${NOT_FOUND_MESSAGE}"
3. Cite every factual claim inline immediately after the sentence or clause using the exact format [filename, p. X], matching the source metadata provided in the context.
4. Write math in plain text (no LaTeX backslashes) and always cite sources strictly as [filename, p. X]—never use 【Source 1】.
5. Keep the answer clear, concise, and well-structured.`;

/**
 * Format retrieved chunks into a labeled context block for the LLM.
 *
 * @param {Array<{ text: string, metadata: { file: string, page: number }, score: number }>} chunks
 * @returns {string}
 */
function buildContextBlock(chunks) {
  return chunks
    .map(
      (chunk, idx) =>
        `Source ${idx + 1} [${chunk.metadata.file}, p. ${chunk.metadata.page}] (similarity: ${chunk.score.toFixed(3)}):\n${chunk.text}`
    )
    .join('\n\n---\n\n');
}

/**
 * Retrieve relevant PDF chunks and generate a grounded answer with citations.
 *
 * @param {string} question
 * @returns {Promise<{ answer: string, sources: Array<{ file: string, page: number, score: number, vectorScore: number, bm25Score: number, text: string }> }>}
 */
export async function generateAnswer(question) {
  const chunks = await retrieve(question);

  // Hallucination guard: short-circuit without calling the LLM if nothing meets the 0.35 threshold.
  if (chunks.length === 0) {
    return {
      answer: NOT_FOUND_MESSAGE,
      sources: [],
    };
  }

  const client = getGroqClient();
  const context = buildContextBlock(chunks);
  const userPrompt = `Context:\n${context}\n\nQuestion: ${question}\n\nAnswer using only the context above and cite sources inline as [filename, p. X].`;

  const response = await client.chat.completions.create({
    model: GENERATION_MODEL,
    temperature: 0.1,
    messages: [
      { role: 'system', content: SYSTEM_PROMPT },
      { role: 'user', content: userPrompt },
    ],
  });

  const answer = response.choices?.[0]?.message?.content?.trim() || NOT_FOUND_MESSAGE;
  const sources = chunks.map((chunk) => ({
    file: chunk.metadata.file,
    page: chunk.metadata.page,
    score: Number(chunk.score.toFixed(4)),
    vectorScore: Number((chunk.vectorScore ?? chunk.score).toFixed(4)),
    bm25Score: Number((chunk.bm25Score ?? 0).toFixed(4)),
    text: chunk.text,
  }));

  return { answer, sources };
}
