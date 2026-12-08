import 'dotenv/config';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import multer from 'multer';
import { generateAnswer } from './generate.js';
import { DOCS_DIR, ingestAll, listPdfFiles } from './ingest.js';
import { vectorStore } from './vectorStore.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.resolve(__dirname, '..', 'public');
const PORT = Number(process.env.PORT) || 3000;
const MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024; // 20 MB

const app = express();
app.use(express.json({ limit: '1mb' }));
app.use(express.static(PUBLIC_DIR));

let isIngesting = false;

// Stage uploads in OS temp dir first so re-uploading a PDF already inside docs/
// never truncates or locks the file while the browser is reading it.
const storage = multer.diskStorage({
  destination: (_req, _file, cb) => {
    cb(null, os.tmpdir());
  },
  filename: (_req, _file, cb) => {
    cb(null, `pdf-rag-${crypto.randomUUID()}.pdf`);
  },
});

const upload = multer({
  storage,
  limits: {
    fileSize: MAX_UPLOAD_SIZE_BYTES,
    files: 20,
  },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    const allowedMimes = new Set([
      'application/pdf',
      'application/x-pdf',
      'application/octet-stream',
      '',
    ]);

    if (ext !== '.pdf' || !allowedMimes.has(file.mimetype)) {
      const err = new Error(`Invalid file "${file.originalname}". Only .pdf files are allowed.`);
      err.statusCode = 400;
      return cb(err);
    }
    cb(null, true);
  },
});

/**
 * Verify that an uploaded file contains a PDF header (%PDF-) within its first 1024 bytes.
 *
 * @param {string} filePath
 * @returns {Promise<boolean>}
 */
async function hasPdfMagicHeader(filePath) {
  const handle = await fs.open(filePath, 'r');
  try {
    const buffer = Buffer.alloc(1024);
    const { bytesRead } = await handle.read(buffer, 0, 1024, 0);
    return buffer.subarray(0, bytesRead).includes('%PDF-');
  } finally {
    await handle.close();
  }
}

function rejectIfIngesting(_req, res, next) {
  if (isIngesting) {
    return res.status(409).json({
      error: 'Ingestion is already in progress. Please wait for it to finish.',
    });
  }
  next();
}

/**
 * GET /api/status
 * Reports available PDFs in /docs and currently indexed chunk count.
 */
app.get('/api/status', async (_req, res, next) => {
  try {
    const [pdfFiles, records] = await Promise.all([
      listPdfFiles(),
      vectorStore.load(),
    ]);

    res.json({
      pdfFiles,
      chunkCount: records.length,
    });
  } catch (error) {
    next(error);
  }
});

/**
 * POST /api/upload
 * Accepts one or more PDF files (max 20MB each), validates them in temp storage,
 * copies them to /docs, and automatically triggers ingestion.
 */
app.post('/api/upload', rejectIfIngesting, upload.any(), async (req, res, next) => {
  const stagedFiles = req.files ?? [];
  if (stagedFiles.length === 0) {
    return res.status(400).json({
      error: 'Please select at least one .pdf file to upload.',
    });
  }

  try {
    for (const file of stagedFiles) {
      const isPdf = await hasPdfMagicHeader(file.path);
      if (!isPdf) {
        return res.status(400).json({
          error: `"${file.originalname}" is not a valid PDF file.`,
        });
      }
    }

    await fs.mkdir(DOCS_DIR, { recursive: true });
    for (const file of stagedFiles) {
      const targetPath = path.join(DOCS_DIR, path.basename(file.originalname));
      // copyFile works across drives (e.g. C:\Temp -> D:\pdf-rag-assistant\docs)
      await fs.copyFile(file.path, targetPath);
    }

    isIngesting = true;
    try {
      const summary = await ingestAll();
      res.json({
        message: summary.message,
        totalPdfs: summary.filesProcessed,
        totalChunks: summary.chunksSaved,
      });
    } finally {
      isIngesting = false;
    }
  } catch (error) {
    next(error);
  } finally {
    await Promise.all(stagedFiles.map((f) => fs.rm(f.path, { force: true })));
  }
});

/**
 * POST /api/ingest
 * Re-reads all PDFs from /docs, splits page-by-page, embeds, and saves data/vectors.json.
 */
app.post('/api/ingest', rejectIfIngesting, async (_req, res, next) => {
  isIngesting = true;
  try {
    const summary = await ingestAll();
    res.json(summary);
  } catch (error) {
    next(error);
  } finally {
    isIngesting = false;
  }
});

/**
 * POST /api/ask
 * Accepts { question } and returns { answer, sources }.
 */
app.post('/api/ask', async (req, res, next) => {
  try {
    const question = req.body?.question;
    if (!question || typeof question !== 'string' || !question.trim()) {
      return res.status(400).json({
        error: 'Request body must include a non-empty "question" string.',
      });
    }

    const records = await vectorStore.load();
    if (records.length === 0) {
      return res.status(400).json({
        error: 'No indexed PDFs found. Add PDF files to docs/ and run ingestion first.',
      });
    }

    const result = await generateAnswer(question.trim());
    res.json(result);
  } catch (error) {
    next(error);
  }
});

// Centralized JSON error handler (including Multer upload validation errors)
app.use((error, _req, res, _next) => {
  if (error instanceof multer.MulterError) {
    const message =
      error.code === 'LIMIT_FILE_SIZE'
        ? 'File size exceeds the 20MB limit.'
        : error.message;
    return res.status(400).json({ error: message });
  }

  if (error.statusCode === 400) {
    return res.status(400).json({ error: error.message });
  }

  console.error('Server error:', error);
  res.status(500).json({
    error: error.message || 'An unexpected server error occurred.',
  });
});

app.listen(PORT, () => {
  console.log(`PDF RAG Assistant running at http://localhost:${PORT}`);
});
