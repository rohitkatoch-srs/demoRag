import * as dotenv from 'dotenv';
dotenv.config();

import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const models = ['gemini-2.0-flash', 'gemini-1.5-flash', 'gemini-1.5-pro'];

for (const model of models) {
  try {
    const res = await ai.models.generateContent({
      model,
      contents: [{ role: 'user', parts: [{ text: 'say hi' }] }],
    });
    console.log(`✅ ${model} — works!`);
  } catch (err) {
    console.log(`❌ ${model} — ${err.status === 429 ? 'quota exhausted' : err.message}`);
  }
}