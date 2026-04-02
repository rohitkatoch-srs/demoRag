import * as dotenv from 'dotenv';
dotenv.config();

import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import { PineconeStore } from '@langchain/pinecone';

async function indexDocument() {

  // --- PDF Loading ---
  const pdfLoader = new PDFLoader('./dsa.pdf');
  const rawDocs = await pdfLoader.load();
  console.log(`✅ PDF loaded — ${rawDocs.length} pages`);

  // --- Chunking ---
  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });
  const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
  console.log(`✅ ${chunkedDocs.length} chunks created`);

  if (chunkedDocs.length === 0) throw new Error('No chunks — check your PDF');

  // --- Embedding Model ---
  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'text-embedding-004',
  });

  // --- Critical Debug: test embedding output ---
  console.log('🔍 Testing embedding on first chunk...');
  const testEmbed = await embeddings.embedDocuments([chunkedDocs[0].pageContent]);
  console.log(`   embedDocuments() returned ${testEmbed.length} vector(s)`);
  console.log(`   Each vector has ${testEmbed[0]?.length} dimensions`);

  if (!testEmbed.length || !testEmbed[0]?.length) {
    throw new Error('❌ Embedding returned empty — check GEMINI_API_KEY and model name');
  }

  // --- Pinecone ---
  const pinecone = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY,
  });

  // Check index info before upserting
  const indexInfo = await pinecone.describeIndex(process.env.PINECONE_INDEX_NAME);
  console.log(`🔍 Pinecone index dimension: ${indexInfo.dimension}`);
  console.log(`🔍 Embedding dimension:      ${testEmbed[0].length}`);

  if (indexInfo.dimension !== testEmbed[0].length) {
    throw new Error(
      `❌ Dimension mismatch! Pinecone index=${indexInfo.dimension}, ` +
      `embedding=${testEmbed[0].length}. ` +
      `Delete your Pinecone index and recreate it with dimension=${testEmbed[0].length}.`
    );
  }

  const pineconeIndex = pinecone.Index(
    process.env.PINECONE_INDEX_NAME,
    process.env.PINECONE_INDEX_HOST
  );

  console.log('🚀 Uploading to Pinecone...');
  await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
    pineconeIndex,
    maxConcurrency: 5,
  });

  console.log('✅ All data stored successfully!');
}

indexDocument().catch(console.error);