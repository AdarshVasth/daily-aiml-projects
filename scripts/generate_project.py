import datetime
import json
import os
import re
import time
from pathlib import Path
from google import genai
from google.genai import errors, types

PROJECTS_DIR = Path("projects")


def get_existing_topics() -> list[str]:
    if not PROJECTS_DIR.exists():
        return []
    return sorted(p.name for p in PROJECTS_DIR.iterdir() if p.is_dir())


def generate_with_retry(client: genai.Client, prompt: str, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema={
                        "type": "OBJECT",
                        "properties": {
                            "folder_slug": {"type": "STRING"},
                            "files": {
                                "type": "ARRAY",
                                "items": {
                                    "type": "OBJECT",
                                    "properties": {
                                        "path": {"type": "STRING"},
                                        "content": {"type": "STRING"},
                                    },
                                    "required": ["path", "content"],
                                },
                            },
                        },
                        "required": ["folder_slug", "files"],
                    },
                    temperature=0.8,
                ),
            )
        except errors.ServerError as exc:
            if attempt == max_retries - 1:
                raise
            wait_seconds = 15 * (attempt + 1)
            print(f"Server busy ({exc}); retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)


def main() -> None:
    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

    existing = get_existing_topics()
    existing_note = (
        f"Avoid repeating these existing projects: {', '.join(existing[-30:])}."
        if existing
        else "This is the first project in the repository."
    )

    prompt = f"""
Design a high-end, innovative, practical AI/ML engineering project in Python.
Pick a distinct, modern topic (for example: agentic evaluation, multimodal RAG,
mechanistic interpretability, LoRA/PEFT fine-tuning, synthetic data pipelines,
graph neural networks, or real-time anomaly detection). {existing_note}

Return a JSON object with:
- "folder_slug": lowercase-hyphenated-slug (max 40 chars)
- "files": an array of objects, each with "path" (relative to the project folder) and "content" (full file text).

Include at minimum:
1. "README.md" with architecture overview, setup, and usage instructions
2. "requirements.txt" with pinned or clean package names
3. "src/main.py" with complete, clean, runnable Python code (no TODO placeholders)
4. "tests/test_main.py" with basic pytest unit tests
"""

    response = generate_with_retry(client, prompt)
    data = json.loads(response.text)

    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    raw_slug = data["folder_slug"].lower()
    slug = re.sub(r"[^a-z0-9-]+", "-", raw_slug).strip("-")[:40] or "aiml-project"

    project_root = (PROJECTS_DIR / f"{today}-{slug}").resolve()
    project_root.mkdir(parents=True, exist_ok=True)

    for item in data["files"]:
        rel_path = Path(item["path"])
        target = (project_root / rel_path).resolve()
        if not str(target).startswith(str(project_root)):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(item["content"], encoding="utf-8")

    print(f"Generated project at {project_root}")


if __name__ == "__main__":
    main()
