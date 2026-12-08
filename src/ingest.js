import 'dotenv/config';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { vectorStore } from './vectorStore.js';
import { EMBEDDING_MODEL, embedTexts } from './retrieve.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const DOCS_DIR = path.resolve(__dirname, '..', 'docs');

const CHUNK_SIZE = 1000;
const CHUNK_OVERLAP = 150;
const EMBED_BATCH_SIZE = 32;

/**
 * List all .pdf filenames inside the docs/ directory.
 *
 * @returns {Promise<string[]>}
 */
export async function listPdfFiles() {
  await fs.mkdir(DOCS_DIR, { recursive: true });
  const entries = await fs.readdir(DOCS_DIR, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isFile() && entry.name.toLowerCase().endsWith('.pdf'))
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b));
}

/**
 * Extract plain text page-by-page from a PDF file using pdfjs-dist.
 *
 * @param {string} filePath
 * @returns {Promise<Array<{ page: number, text: string }>>}
 */
async function extractPagesFromPdf(filePath) {
  const fileBytes = await fs.readFile(filePath);
  const loadingTask = getDocument({
    data: new Uint8Array(fileBytes),
    verbosity: 0,
  });
  const pdfDoc = await loadingTask.promise;

  try {
    const pages = [];
    for (let pageNum = 1; pageNum <= pdfDoc.numPages; pageNum++) {
      const page = await pdfDoc.getPage(pageNum);
      const textContent = await page.getTextContent();

      let pageText = '';
      for (const item of textContent.items) {
        if (!('str' in item)) continue;
        pageText += item.str;
        pageText += item.hasEOL ? '\n' : ' ';
      }

      const cleaned = pageText
        .replace(/[ \t]+\n/g, '\n')
        .replace(/\n{3,}/g, '\n\n')
        .replace(/[ \t]{2,}/g, ' ')
        .trim();

      if (cleaned.length > 0) {
        pages.push({ page: pageNum, text: cleaned });
      }
    }

    return pages;
  } finally {
    await loadingTask.destroy();
  }
}

/**
 * Embed chunk texts locally in batches using Xenova/all-MiniLM-L6-v2.
 *
 * @param {string[]} texts
 * @returns {Promise<number[][]>}
 */
async function embedTextsInBatches(texts) {
  const embeddings = [];

  for (let i = 0; i < texts.length; i += EMBED_BATCH_SIZE) {
    const batch = texts.slice(i, i + EMBED_BATCH_SIZE);
    const batchVectors = await embedTexts(batch);
    embeddings.push(...batchVectors);
  }

  return embeddings;
}

/**
 * Read all PDFs in /docs, split page-by-page, embed chunks locally, and save to data/vectors.json.
 *
 * @returns {Promise<{ filesProcessed: number, chunksSaved: number, files: string[], message: string }>}
 */
export async function ingestAll() {
  const pdfFiles = await listPdfFiles();

  if (pdfFiles.length === 0) {
    await vectorStore.save([]);
    return {
      filesProcessed: 0,
      chunksSaved: 0,
      files: [],
      message: 'No PDF files found in docs/. Add .pdf files and run ingest again.',
    };
  }

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
  });

  const pendingChunks = [];

  for (const fileName of pdfFiles) {
    const filePath = path.join(DOCS_DIR, fileName);
    console.log(`Reading ${fileName}...`);

    const pages = await extractPagesFromPdf(filePath);
    for (const { page, text } of pages) {
      const splitChunks = await splitter.splitText(text);
      splitChunks.forEach((chunkText, chunkIdx) => {
        const trimmed = chunkText.trim();
        if (!trimmed) return;
        pendingChunks.push({
          id: `${fileName}::p${page}::c${chunkIdx + 1}`,
          text: trimmed,
          metadata: {
            file: fileName,
            page,
          },
        });
      });
    }
  }

  if (pendingChunks.length === 0) {
    await vectorStore.save([]);
    return {
      filesProcessed: pdfFiles.length,
      chunksSaved: 0,
      files: pdfFiles,
      message: 'PDFs were read, but no extractable text was found (the PDFs may be scanned images).',
    };
  }

  console.log(`Embedding ${pendingChunks.length} chunk(s) locally with ${EMBEDDING_MODEL}...`);
  const embeddings = await embedTextsInBatches(pendingChunks.map((c) => c.text));

  const records = pendingChunks.map((chunk, idx) => ({
    id: chunk.id,
    text: chunk.text,
    embedding: embeddings[idx],
    metadata: chunk.metadata,
  }));

  await vectorStore.save(records);
  console.log(`Saved ${records.length} vector record(s) from ${pdfFiles.length} PDF(s) to data/vectors.json.`);

  return {
    filesProcessed: pdfFiles.length,
    chunksSaved: records.length,
    files: pdfFiles,
    message: `Ingested ${records.length} chunks from ${pdfFiles.length} PDF file(s).`,
  };
}

const isDirectRun =
  process.argv[1] && path.resolve(process.argv[1]) === __filename;

if (isDirectRun) {
  ingestAll()
    .then((summary) => {
      console.log(summary.message);
    })
    .catch((error) => {
      console.error('Ingestion failed:', error.message);
      process.exitCode = 1;
    });
}
