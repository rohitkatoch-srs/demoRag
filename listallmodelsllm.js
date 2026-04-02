import * as dotenv from 'dotenv';
dotenv.config();

const API_KEY = process.env.GEMINI_API_KEY;
const url = `https://generativelanguage.googleapis.com/v1beta/models?key=${API_KEY}`;

const res = await fetch(url);
const data = await res.json();

if (data.error) {
  console.error('❌ API Error:', data.error.message);
} else {
  console.log('✅ Available generateContent models:\n');
  const llmModels = data.models.filter(m =>
    m.supportedGenerationMethods?.includes('generateContent')
  );
  llmModels.forEach(m => console.log(' -', m.name));
}