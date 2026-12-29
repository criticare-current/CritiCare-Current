import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
from google import genai
from google.genai import types

# --- SETTINGS ---
EMAIL = os.environ.get("CONTACT_EMAIL", "your-email@example.com")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash-lite"
LOOKBACK_DAYS = 365
MIN_IMPACT = 1.0
OUTPUT_PATH = Path("data/articles.json")

ICU_SEARCH = (
    '("intensive care" OR "critical care" OR "sepsis" OR "septic shock" '
    'OR "ARDS" OR "mechanical ventilation" OR "ECMO" OR "vasopressor" OR "extubation")'
)

CORE_TERMS = [
    "intensive care", "critical care", "icu", "sepsis", "septic shock",
    "ards", "acute respiratory distress", "mechanical ventilation", "ecmo",
    "vasopressor", "norepinephrine", "extubation", "intubation", "crrt",
    "renal replacement", "delirium", "prone positioning", "tracheostomy",
    "cardiogenic shock", "hemodynamic"
]
EXCLUDE_TERMS = [
    "neonat", "nicu", "newborn", "preterm", "premature infant",
    "low birth weight", "vlbw", "elbw", "infant", "perinatal",
    "gestational", "birth weight", "maternal", "fetal", "foetal",
    "pediatric", "paediatric", "picu", "childhood", "children",
    "neonate", "neonates"
]

HEADERS = {"User-Agent": f"CritiCareCurrent/1.0 (mailto:{EMAIL})"}
source_impact_cache = {}
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def get_journal_impact(source_id):
    if not source_id:
        return 0.0
    if source_id in source_impact_cache:
        return source_impact_cache[source_id]
    try:
        api_url = source_id.replace("https://openalex.org/", "https://api.openalex.org/sources/")
        r = requests.get(api_url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            stats = r.json().get("summary_stats") or {}
            score = float(stats.get("2yr_mean_citedness") or 0.0)
            source_impact_cache[source_id] = score
            time.sleep(0.1)
            return score
    except Exception:
        pass
    source_impact_cache[source_id] = 0.0
    return 0.0


def reconstruct_abstract(inverted_index):
    if not inverted_index:
        return ""
    words = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


def summarize_with_gemini(title, journal, abstract):
    if not gemini_client or not abstract:
        return ""
    prompt = (
        "You are a senior critical care physician summarizing a new study for busy ICU colleagues.\n"
        "Based ONLY on the title and abstract below, write exactly 3 concise bullet points:\n"
        "- **PICO:** Population, Intervention, Comparator, Primary Outcome (one tight line).\n"
        "- **Key Result:** Exact effect size, 95% CI, and p-value if reported; otherwise the main finding.\n"
        "- **Bottom Line:** One practical sentence on bedside impact (tag as Practice-Changing, Confirms Current Practice, or Hypothesis-Generating).\n\n"
        f"Title: {title}\n"
        f"Journal: {journal}\n"
        f"Abstract:\n{abstract}"
    )
    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=300),
        )
        return (response.text or "").strip()
    except Exception as e:
        print(f"Gemini summary skipped: {e}")
        return ""



MAX_PAGES = 5  # 5 pages × 100 = up to 500 candidate papers per run

def fetch_openalex_icu():
    now = datetime.now(timezone.utc)
    since_date = (now - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    today_date = now.strftime("%Y-%m-%d")
    url = "https://api.openalex.org/works"
    all_results = []

    for page in range(1, MAX_PAGES + 1):
        params = {
            "filter": (
                f"title_and_abstract.search:{ICU_SEARCH},"
                f"from_publication_date:{since_date},"
                f"to_publication_date:{today_date},"
                "type:article,"
                "primary_location.source.type:journal"
            ),
            "sort": "cited_by_count:desc",
            "per-page": 100,
            "page": page,
            "mailto": EMAIL,
        }
        batch = []
        for attempt in range(3):
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code in (500, 502, 503, 504):
                wait = 5 * (attempt + 1)
                print(f"OpenAlex {r.status_code} on page {page}, retrying in {wait}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            batch = r.json().get("results", [])
            break
        if not batch:
            break
        all_results.extend(batch)
        time.sleep(0.2)

    return all_results


def main():
    existing = {}
    if OUTPUT_PATH.exists():
        try:
            old_data = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
            for item in old_data.get("articles", []):
                existing[item["id"]] = item
        except Exception:
            pass

    results = fetch_openalex_icu()
    print(f"Fetched {len(results)} candidate ICU works from OpenAlex.")

    kept = 0
    for w in results:
        work_id = w.get("id", "")
        if not work_id or work_id in existing:
            continue

        loc = w.get("primary_location") or {}
        source = loc.get("source") or {}
        journal_name = source.get("display_name") or "Unknown Journal"
        impact = get_journal_impact(source.get("id"))

        if impact <= MIN_IMPACT:
            continue

        abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
        title_text = w.get("title") or "Untitled"
        text_blob = f"{title_text.lower()} {abstract.lower()}"

        if not any(term in text_blob for term in CORE_TERMS):
            continue
        text_blob = f"{title_text.lower()} {abstract.lower()} {journal_name.lower()}"

        if not any(term in text_blob for term in CORE_TERMS):
            continue

       
        oa_info = w.get("open_access") or {}
        is_oa = bool(oa_info.get("is_oa"))
        oa_url = oa_info.get("oa_url") or loc.get("pdf_url") or ""
        doi = (w.get("doi") or "").replace("https://doi.org/", "")

        authorships = w.get("authorships") or []
        first_author = ""
        if authorships:
            name = (authorships[0].get("author") or {}).get("display_name") or ""
            first_author = name + (" et al." if len(authorships) > 1 else "")

        ai_summary = ""
        if gemini_client and abstract and kept < 15:
            ai_summary = summarize_with_gemini(title_text, journal_name, abstract)
            time.sleep(6.5)

        existing[work_id] = {
            "id": work_id,
            "doi": doi,
            "title": title_text,
            "journal": journal_name,
            "impact_proxy": round(impact, 2),
            "authors": first_author,
            "pub_date": w.get("publication_date") or "",
            "is_oa": is_oa,
            "oa_url": oa_url,
            "abstract": abstract,
            "ai_summary": ai_summary,
        }
        kept += 1

    all_articles = sorted(
        existing.values(),
        key=lambda x: (x.get("pub_date", ""), x.get("impact_proxy", 0)),
        reverse=True,
    )[:500]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "count": len(all_articles),
        "articles": all_articles,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(all_articles)} total articles ({kept} new).")


if __name__ == "__main__":
    main()
