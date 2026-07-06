# Part 1: AI-Powered Review Discovery Engine (The Plan)

## 1. What are we building?
We are building a **Publicly Deployed Streamlit Web App** that acts as the "AI Review Engine". 
- **The Interface:** A simple, clean dashboard where the evaluator clicks "Analyze Spotify Reviews".
- **The Brain:** The app will use an LLM (Claude/GPT via API) to process raw user reviews and categorize their frustrations regarding Spotify's "Music Discovery" feature.
- **The Output:** The app will display the exact answers the NextLeap brief demands (e.g., *Why do users struggle to discover new music? What causes repetitive listening?*).

## 2. Where is the data coming from?
- **The Initial Problem:** Direct live scraping of Reddit (`reddit.com/r/spotify.json`) is heavily protected by Cloudflare/Fastly network security (HTTP 403 Forbidden error). Building a stealth scraper just for an MVP is over-engineering and prone to breaking during the evaluator's review.
- **The Solution:** We will use **Static Sourced Data**. 
    - We will download an existing open-source dataset of Spotify App Store / Play Store reviews (from Kaggle) or manually curate a CSV of 50-100 high-quality, verified complaints from Reddit and the Spotify Community Forum.
    - We will bundle this `spotify_reviews.csv` file directly into our application code repository.

## 3. How will the data flow work?
1. **Hosting:** The Python code (`app.py`) and the data (`reviews.csv`) will be hosted on GitHub.
2. **Deployment:** We will connect the GitHub repo to **Streamlit Community Cloud** (which is 100% free and requires zero devops).
3. **Execution:** 
    - The evaluator clicks the public link (e.g., `https://spotify-discovery-engine.streamlit.app`).
    - The app reads the bundled CSV file.
    - The app sends a prompt + the review data to an LLM API (like OpenAI or Groq for speed).
    - The LLM processes the text and returns a synthesized summary of the "Discovery Friction".
    - The app prints this beautifully on the screen.

## 4. Why are we doing it this way? (The PM Rationale)
- **Satisfies the Brief:** The brief explicitly allows "Claude, GPTs, Agents, Workflows". It asks to "deploy these to production." Streamlit is a universally accepted production-grade MVP deployment tool for AI products.
- **Bulletproof Reliability:** By using a static, bundled dataset instead of a live web scraper, we guarantee that the app will **never crash or hit a 403 error** when the NextLeap mentor clicks the link. (A broken link = 0 marks).
- **Speed to Market (Feasibility):** We don't waste 4 days fighting anti-bot captchas. We spend 1 day building the engine and 6 days perfecting the 10-slide Top Fellow deck.
- **Shows PM Maturity:** Good PMs de-risk technical dependencies. Realizing that live scraping is blocked and pivoting to a static sample size (N=50) to prove the AI logic demonstrates strong MVP scoping.

## 5. Next Steps for Execution
1. Create a dummy `spotify_reviews.csv` containing 20 realistic user complaints about Spotify's recommendation algorithm.
2. Write `app.py` using the Streamlit library.
3. Push to a public GitHub repository.
4. Deploy to Streamlit Cloud.
5. Capture the final URL and create the "1-Slider Workflow" required for the presentation deck.
