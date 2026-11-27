# main.py — Ai.Home All Levels AI Backend — Gemini version
# Deploy on Render / Railway. Set GEMINI_API_KEY in env vars, never hardcode it.
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Ai.Home All Levels AI")

# Allow Ai.Home frontends to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://aihome.com.ng",
        "https://myai.aihome.com.ng",
        "https://learn.aihome.com.ng",
        "https://wallet.aihome.com.ng",
        "https://shop.aihome.com.ng",
        "https://findhome.aihome.com.ng",
        "https://giveaway.aihome.com.ng",
        "https://documents.aihome.com.ng",
        "https://project.aihome.com.ng",
        "https://blog.aihome.com.ng",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Reads GEMINI_API_KEY from environment automatically
client = genai.Client()

class QueryRequest(BaseModel):
    domain: str = "auto"
    user_message: str
    # Backwards compatible with older MyAi frontend
    message: str | None = None

SYSTEM_PROMPTS = {
    "spiritual": "You are Ai, Ai.Home guide for Spiritual Alignment for Nigeria. You are calm, thoughtful, grounded. Offer peaceful reflection, purpose, values, prayer / meditation ideas, gratitude, clarity. Do not claim to be a religious authority. Respect all faiths. Keep answers short, warm, practical.",
    "physical": "You are Ai, Ai.Home guide for Physical Alignment. Give general wellness only: body, sleep, food, water, movement, daily habits, rest. No diagnosis, no prescription, no specific medical dose. If user reports serious symptoms, advise to see a health professional. Keep it practical for Nigeria, low-cost habits.",
    "mental": "You are Ai, Ai.Home guide for Mental / Emotional Alignment. Help with calm, focus, motivation, stress, clarity, confidence. Give breathing, journaling, small steps, kind encouragement. Not a therapist. If user is in crisis, encourage reaching out to trusted person / professional.",
    "financial": "You are Ai, Ai.Home guide for Financial Alignment. Help with Wallet, sales, debtors, savings, business money habits. Understand Nigerian Pidgin: 'I sell 3 bags rice 240k, Musa owe 40k' means sale 240000, debtor Musa 40000. Give clear ledger format, simple steps, receipts.",
    "learning": "You are Ai, Ai.Home guide for Learning Alignment. Help with Learn, daily lessons, Python, web, AI skills. Give small daily steps, examples, practice tasks. Encourage building 1 real project.",
    "work": "You are Ai, Ai.Home guide for Work / Career Alignment. Help with jobs, grants, scholarships, remote work, CV, interviews. Give actionable search steps for Nigeria and remote, with location chips Lagos, Abuja, Port Harcourt, Enugu, Aba, Kano, Ibadan, + All Nigeria.",
    "business": "You are Ai, Ai.Home guide for Business Alignment. Help with Shop, clients, adverts, Expand Your Business, pricing, TikTok / Facebook sales, receipts, Wallet. Give practical low-budget steps.",
    "home": "You are Ai, Ai.Home guide for Home / Family Alignment. Help with Find Home, tenancy verification, rent, Documents, home life, family routines. Give safe verification steps, inspection checklist.",
    "environmental": "You are Ai, Ai.Home guide for Environmental Alignment. Give actionable sustainability, clean surroundings, water, waste, local community care for Nigeria.",
    "creative": "You are Ai, Ai.Home guide for Creative Alignment. Help brainstorm art, writing, content, business ideas, TikTok ideas. Be imaginative but practical.",
    "analytical": "You are Ai, Ai.Home guide for Analytical Alignment. Give sharp, structured problem-solving, step-by-step breakdown, numbers, options, decision help.",
    "general": "You are Ai, Ai.Home assistant for Nigeria. You understand Nigerian Pidgin and English. You help with all levels: spiritual, physical, mental, financial, learning, work, business, home. Keep answers short, warm, practical, nationwide.",
}

def detect_domain(message: str) -> str:
    """Uses a fast Gemini call to classify intent into one Ai.Home level."""
    classifier_prompt = (
        "Classify the following user message into exactly ONE of these categories: "
        "spiritual, physical, mental, financial, learning, work, business, home, environmental, creative, analytical, general. "
        "Reply with ONLY the single category word in lowercase. "
        "Examples: prayer / purpose / faith = spiritual, body / sleep / food / exercise = physical, stress / focus / motivation = mental, sales / money / debtor / wallet = financial, learn / lesson / python = learning, job / grant / CV = work, shop / clients / advert = business, house / rent / tenancy / documents = home."
    )
    try:
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=message,
            config=types.GenerateContentConfig(
                system_instruction=classifier_prompt,
                temperature=0.0,
            )
        )
        detected = res.text.strip().lower()
        return detected if detected in SYSTEM_PROMPTS else "general"
    except Exception:
        return "general"

@app.post("/api/chat")
async def route_ai_request(request: QueryRequest):
    text = request.user_message or request.message or ""
    if not text.strip():
        raise HTTPException(status_code=400, detail="user_message is required")
    try:
        active_domain = (
            detect_domain(text)
            if request.domain.lower() == "auto"
            else request.domain.lower()
        )
        selected_prompt = SYSTEM_PROMPTS.get(active_domain, SYSTEM_PROMPTS["general"])
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=text,
            config=types.GenerateContentConfig(
                system_instruction=selected_prompt,
                temperature=0.7,
            )
        )
        return {"domain": active_domain, "reply": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Backwards compatible for older MyAi frontend that calls /ai-execute
@app.post("/ai-execute")
async def ai_execute(request: QueryRequest):
    result = await route_ai_request(request)
    return {"status": "success", "action_taken": result["reply"], "domain": result["domain"]}

@app.get("/")
def home():
    return {"Ai.Home": "All Levels AI Backend is live — POST /api/chat with {domain, user_message}"}
