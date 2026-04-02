import * as dotenv from 'dotenv';
dotenv.config();

import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';

async function testPipeline() {

  // --- Step 1: Test Embedding ---
  console.log('🔍 Step 1: Testing embedding...');
  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'gemini-embedding-001',
  });

  const testVector = await embeddings.embedQuery('hello world');
  console.log(`✅ Embedding OK — dimension: ${testVector.length}`);

  // --- Step 2: Pinecone Connection ---
  console.log('🔍 Step 2: Connecting to Pinecone...');
  const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
  const pineconeIndex = pinecone.Index(
    process.env.PINECONE_INDEX_NAME,
    process.env.PINECONE_INDEX_HOST
  );
  console.log('✅ Pinecone connected');

  // --- Step 3: Embed dummy texts ---
  console.log('🔍 Step 3: Embedding dummy texts...');
  const dummyTexts = [
    'This is a test document about arrays in DSA.',
    'Binary search is an efficient algorithm.',
  ];

  const vectors = await embeddings.embedDocuments(dummyTexts);
  console.log(`✅ Got ${vectors.length} vectors, dimension: ${vectors[0].length}`);

  // --- Step 4: Inspect and fix records ---
  console.log('🔍 Step 4: Inspecting records before upsert...');
  const records = dummyTexts.map((text, i) => ({
    id: `test-doc-${i}`,
    values: Array.from(vectors[i]).map(Number), // force plain number[]
    metadata: { text },
  }));

  console.log('  Count:', records.length);
  console.log('  values isArray:', Array.isArray(records[0].values));
  console.log('  values length:', records[0].values.length);
  console.log('  first value sample:', records[0].values[0]);
  console.log('  first value type:', typeof records[0].values[0]);

  // --- Step 5: Upsert ---
  console.log('📦 Upserting records directly to Pinecone...');
  await pineconeIndex.upsert(records);
  console.log('✅ Upsert successful!');

  console.log('\n🎉 Full pipeline works! Ready to update index.js');
}

testPipeline().catch(console.error);