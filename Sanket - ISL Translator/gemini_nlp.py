import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_KEY and GEMINI_KEY != "YOUR_KEY_HERE":
    genai.configure(api_key=GEMINI_KEY)
    model = genai.GenerativeModel('gemini-2.5-flash')
else:
    model = None

def construct_sentence(raw_text, vocab_list=None):
    """
    Takes raw predicted sign language words (e.g. "me go school")
    and constructs a fluent English sentence using Gemini.

    Args:
        raw_text: Space-separated string of predicted words.
        vocab_list: Optional list of all INCLUDE vocabulary words.
                    Passed so Gemini stays within known signs only.
    """
    if model is None:
        return raw_text.capitalize() + "."

    # Build vocabulary context hint to prevent Gemini hallucinating unknown words
    vocab_hint = ""
    if vocab_list:
        vocab_hint = f"\nThe predicted words come from the official ISL dataset vocabulary.\nYou must use the provided words to construct the sentence.\n"

    prompt = f"""You are an expert Indian Sign Language (ISL) Translator.
I will give you a sequence of raw sign language gloss words predicted by a neural network.
Your ONLY job is to stitch them into a single fluent, natural English sentence.
Fix any minor grammatical errors or capitalization issues. Do not explain yourself. Output only the final sentence.
{vocab_hint}
Raw Signs: {raw_text}
"""

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        print(f"[*] Gemini API Error: {e}")
        return raw_text.capitalize() + "."
