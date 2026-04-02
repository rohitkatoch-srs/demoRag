import * as dotenv from 'dotenv';
dotenv.config();

import readlineSync from 'readline-sync';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const History = [];

async function transformQuery(question) {
  History.push({
    role: 'user',
    parts: [{ text: question }]
  });

  const response = await ai.models.generateContent({
    model: "gemini-2.0-flash",
    contents: History,
    config: {
      systemInstruction: `You are a query rewriting expert. Based on the provided chat history, rephrase the "Follow Up user Question" into a complete, standalone question that can be understood without the chat history.
      Only output the rewritten question and nothing else.`,
    },
  });

  History.pop();
  return response.text;
}

async function chatting(question) {

  // --- Step 1: Rewrite query ---
  const queries = await transformQuery(question);
  console.log(`\n🔍 Rewritten query: ${queries}`);

  // --- Step 2: Embed query ---  
  // ✅ Fixed: use gemini-embedding-001 (same model used in index.js)
  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'gemini-embedding-001',  // ✅ was text-embedding-004
  });

  const queryVector = await embeddings.embedQuery(queries);
  console.log(`✅ Query embedded — dimension: ${queryVector.length}`);

  // --- Step 3: Search Pinecone ---
  // ✅ Fixed: pass apiKey explicitly + index host
  const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
  const pineconeIndex = pinecone.Index(
    process.env.PINECONE_INDEX_NAME,
    process.env.PINECONE_INDEX_HOST   // ✅ added host
  );

  const searchResults = await pineconeIndex.query({
    topK: 10,
    vector: queryVector,
    includeMetadata: true,
  });

  console.log(`✅ Found ${searchResults.matches.length} relevant chunks`);

  // --- Step 4: Build context ---
  const context = searchResults.matches
    .map(match => match.metadata.text)
    .join("\n\n---\n\n");

  if (!context.trim()) {
    console.log("⚠️  No relevant context found in Pinecone.");
  }

  // --- Step 5: Generate answer ---
  History.push({
    role: 'user',
    parts: [{ text: queries }]
  });

  const response = await ai.models.generateContent({
    model: "gemini-2.0-flash",
    contents: History,
    config: {
      systemInstruction: `You have to behave like a Data Structure and Algorithm Expert.
      You will be given a context of relevant information and a user question.
      Your task is to answer the user's question based ONLY on the provided context.
      If the answer is not in the context, you must say "I could not find the answer in the provided document."
      Keep your answers clear, concise, and educational.
      
      Context: ${context}`,
    },
  });

  History.push({
    role: 'model',
    parts: [{ text: response.text }]
  });

  console.log("\n🤖 Answer:");
  console.log(response.text);
}

async function main() {
  const userProblem = readlineSync.question("\nAsk me anything --> ");
  await chatting(userProblem);
  await main();
}

main();


