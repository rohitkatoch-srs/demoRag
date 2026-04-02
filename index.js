import * as dotenv from 'dotenv';
dotenv.config();

import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';

async function indexDocument() {

  // --- Step 1: Load PDF ---
  console.log('📄 Loading PDF...');
  const pdfLoader = new PDFLoader('./dsa.pdf');
  const rawDocs = await pdfLoader.load();
  console.log(`✅ PDF loaded — ${rawDocs.length} pages`);

  // --- Step 2: Chunk ---
  console.log('✂️  Chunking...');
  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });
  const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
  console.log(`✅ ${chunkedDocs.length} chunks created`);

  // --- Step 3: Embedding Model ---
  console.log('🧠 Configuring embedding model...');
  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'gemini-embedding-001',
  });
  console.log('✅ Embedding model ready');

  // --- Step 4: Pinecone ---
  console.log('🌲 Connecting to Pinecone...');
  const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
  const pineconeIndex = pinecone.Index(
    process.env.PINECONE_INDEX_NAME,
    process.env.PINECONE_INDEX_HOST
  );
  console.log('✅ Pinecone connected');

  // --- Step 5: Filter empty chunks ---
  const validChunks = chunkedDocs.filter(doc => doc.pageContent.trim().length > 0);
  console.log(`✅ ${validChunks.length} valid chunks (filtered from ${chunkedDocs.length})`);

  // --- Step 6: Embed + Upsert in batches ---
  console.log('🚀 Embedding and uploading in batches...');
  const BATCH_SIZE = 50;
  let uploaded = 0;

  for (let i = 0; i < validChunks.length; i += BATCH_SIZE) {
    const batch = validChunks.slice(i, i + BATCH_SIZE);
    const texts = batch.map(doc => doc.pageContent.trim());

    const vectors = await embeddings.embedDocuments(texts);

    const records = batch
      .map((doc, j) => ({
        id: `doc-${i + j}`,
        values: Array.from(vectors[j]).map(Number),
        metadata: {
          text: doc.pageContent,
          page: doc.metadata?.page ?? i + j,
          source: doc.metadata?.source ?? 'dsa.pdf',
        },
      }))
      .filter(record => record.values.length > 0); // skip 0-dim vectors

    if (records.length === 0) {
      console.log(`   ⚠️  Skipping batch at ${i} — all vectors empty`);
      continue;
    }

    await pineconeIndex.upsert(records);
    uploaded += records.length;
    console.log(`   ✅ Uploaded ${uploaded}/${validChunks.length} chunks`);
  }

  console.log('\n🎉 All data stored successfully in Pinecone!');
}

indexDocument().catch(console.error);