import html
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
APPIDS_FILE = ROOT / "appids.txt"
DIST_DIR = ROOT / "dist"
DATA_FILE = DIST_DIR / "data" / "games.json"
SITE_URL = os.environ.get("SITE_URL", "https://nomotion-games.kukububu7676.workers.dev").rstrip("/")
MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"]

COUPANG_ITEMS = [
    ("씨밴드 지압 멀미밴드 보기", "https://link.coupang.com/a/jLUnzlNvHw"),
    ("모노리움 지압 멀미밴드 보기", "https://link.coupang.com/a/jLUiWmAOf6"),
]

KEYWORDS = [
    "motion sickness", "nausea", "nauseous", "dizzy", "dizziness", "headache",
    "vertigo", "fov", "head bob", "camera shake", "motion blur", "vomit",
    "멀미", "어지럼", "어지러", "울렁", "두통", "시야각", "카메라 흔들", "화면 흔들"
]


def to_str(val) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return " ".join(to_str(x) for x in val if x is not None).strip()
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False)
    return str(val).strip()


def to_list(val) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [to_str(x) for x in val if to_str(x)]
    s = to_str(val)
    return [s] if s else []


def esc(val) -> str:
    return html.escape(to_str(val))


def slugify(text: str, appid: int) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", to_str(text).lower()).strip("-")
    return s or f"app-{appid}"


def load_appids() -> list[int]:
    if not APPIDS_FILE.exists():
        return []
    ids = []
    for line in APPIDS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line.isdigit():
            val = int(line)
            if val not in ids:
                ids.append(val)
    return ids


def fetch_store_info(appid: int, lang: str) -> dict:
    url = f"https://store.steampowered.com/api/appdetails?appids={appid}&l={lang}"
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        data = r.json().get(str(appid), {})
        if data.get("success"):
            return data.get("data", {})
    except Exception as e:
        print(f"[WARN] store {appid} ({lang}): {e}")
    return {}


def fetch_motion_reviews(appid: int) -> tuple[int, int, list[str]]:
    total = 0
    matched = []
    for lang in ("english", "korean"):
        url = (
            f"https://store.steampowered.com/appreviews/{appid}"
            f"?json=1&language={lang}&filter=all&num_per_page=100&purchase_type=all"
        )
        try:
            r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            reviews = r.json().get("reviews", [])
            total += len(reviews)
            for rev in reviews:
                txt = rev.get("review", "")
                low = txt.lower()
                if any(k in low for k in KEYWORDS):
                    clean = re.sub(r"\s+", " ", txt).strip()[:280]
                    matched.append(clean)
        except Exception as e:
            print(f"[WARN] reviews {appid} ({lang}): {e}")
        time.sleep(0.5)
    return total, len(matched), matched[:12]


def analyze_with_gemini(client: genai.Client, game_meta: dict, samples: list[str], total_rev: int, hit_rev: int) -> dict:
    ratio = round(hit_rev / total_rev, 4) if total_rev else 0.0
    prompt = f"""You analyze video games for 3D motion sickness safety.
Return ONLY valid JSON with these exact keys:
- "safety_grade": "A" (2D/fixed isometric/topdown, zero 3D camera rotation), "B" (gentle 3D or turn-based or great comfort options), "C" (free 3D camera, manageable with settings), or "D" (first-person/narrow FOV/fast 3D motion, high motion sickness risk)
- "camera_type": one of "2d", "topdown", "fixed3d", "free3d"
- "free_3d_camera": boolean
- "fov_option": boolean (true if known to have FOV or comfort settings)
- "turn_based": boolean
- "motion_triggers_en": array of 1-3 short English tags
- "motion_triggers_ko": array of 1-3 short Korean tags matching the English ones
- "summary_en": single string (1-2 clear sentences explaining motion sickness risk)
- "summary_ko": single string (natural Korean explanation of summary_en)
- "tips_en": single string (1-2 practical in-game settings tips to prevent dizziness)
- "tips_ko": single string (natural Korean version of tips_en)

Game: {game_meta['title_en']} ({game_meta['title_ko']})
Genres: {', '.join(game_meta['genres_en'])}
Description: {game_meta['desc_en']}
Sampled Steam reviews: {total_rev}, motion-sickness keyword hits: {hit_rev} (ratio: {ratio})
Matched review excerpts:
{json.dumps(samples, ensure_ascii=False)}
"""
    last_err = None
    for model_name in MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            raw = (resp.text or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed:
                parsed = parsed[0]
            if parsed.get("safety_grade") not in ("A", "B", "C", "D"):
                parsed["safety_grade"] = "C"
            return parsed
        except Exception as e:
            last_err = e
            print(f"[WARN] Gemini {model_name} failed for {game_meta['title_en']}: {e}")
            time.sleep(2)
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def build_data() -> list[dict]:
    existing = {}
    if DATA_FILE.exists():
        try:
            for g in json.loads(DATA_FILE.read_text(encoding="utf-8")):
                existing[int(g["appid"])] = g
        except Exception:
            pass

    appids = load_appids()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    client = genai.Client(api_key=api_key) if api_key else None
    results = []
    used_slugs = set()

    for appid in appids:
        if appid in existing:
            item = existing[appid]
            used_slugs.add(item["slug"])
            results.append(item)
            continue

        print(f"[INFO] Processing AppID {appid}...")
        en = fetch_store_info(appid, "english")
        time.sleep(0.5)
        ko = fetch_store_info(appid, "korean")
        if not en:
            print(f"[SKIP] Could not fetch Steam data for {appid}")
            continue

        title_en = to_str(en.get("name", f"App {appid}"))
        title_ko = to_str(ko.get("name", title_en))
        base_slug = slugify(title_en, appid)
        slug = base_slug if base_slug not in used_slugs else f"{base_slug}-{appid}"
        used_slugs.add(slug)

        cats = [c.get("description", "") for c in en.get("categories", [])]
        meta = {
            "title_en": title_en,
            "title_ko": title_ko,
            "desc_en": re.sub(r"<[^>]+>", "", en.get("short_description", ""))[:400],
            "genres_en": [g.get("description", "") for g in en.get("genres", [])],
            "genres_ko": [g.get("description", "") for g in ko.get("genres", [])] or [g.get("description", "") for g in en.get("genres", [])],
            "offline_single": any("single-player" in c.lower() for c in cats),
            "header_image": en.get("header_image", f"https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/{appid}/header.jpg"),
        }
        total_rev, hit_rev, samples = fetch_motion_reviews(appid)

        if not client:
            raise RuntimeError("GEMINI_API_KEY is missing")

        ai = analyze_with_gemini(client, meta, samples, total_rev, hit_rev)
        record = {
            "appid": appid,
            "slug": slug,
            "title_en": title_en,
            "title_ko": title_ko,
            "header_image": to_str(meta["header_image"]),
            "genres_en": to_list(meta["genres_en"]),
            "genres_ko": to_list(meta["genres_ko"]),
            "offline_single": bool(meta["offline_single"]),
            "safety_grade": to_str(ai.get("safety_grade", "C")) or "C",
            "camera_type": to_str(ai.get("camera_type", "free3d")) or "free3d",
            "free_3d_camera": bool(ai.get("free_3d_camera", True)),
            "fov_option": bool(ai.get("fov_option", False)),
            "turn_based": bool(ai.get("turn_based", False)),
            "motion_triggers_en": to_list(ai.get("motion_triggers_en")),
            "motion_triggers_ko": to_list(ai.get("motion_triggers_ko")),
            "summary_en": to_str(ai.get("summary_en")),
            "summary_ko": to_str(ai.get("summary_ko")),
            "tips_en": to_str(ai.get("tips_en")),
            "tips_ko": to_str(ai.get("tips_ko")),
            "review_sample_count": total_rev,
            "motion_hit_count": hit_rev,
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        }
        results.append(record)
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        DATA_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(4.5)

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


COMMON_CSS = """
:root{--bg:#0f172a;--card:#1e293b;--border:#334155;--text:#f8fafc;--muted:#94a3b8;--accent:#38bdf8;--A:#10b981;--B:#3b82f6;--C:#f59e0b;--D:#ef4444}
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:var(--bg);color:var(--text);line-height:1.55}
a{color:inherit;text-decoration:none}.wrap{max-width:960px;margin:0 auto;padding:16px}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:12px 0;border-bottom:1px solid var(--border);margin-bottom:16px}
.logo{font-weight:800;font-size:1.1rem;color:var(--accent)}.lang-btn{background:var(--card);border:1px solid var(--border);padding:6px 12px;border-radius:999px;font-size:.85rem}
.hero h1{font-size:1.45rem;margin:0 0 6px}.hero p{margin:0 0 14px;color:var(--muted);font-size:.95rem}
.search{width:100%;padding:12px 14px;border-radius:12px;border:1px solid var(--border);background:var(--card);color:var(--text);font-size:1rem;margin-bottom:12px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px}
.chip{background:var(--card);border:1px solid var(--border);color:var(--text);padding:8px 12px;border-radius:999px;font-size:.85rem;cursor:pointer}
.chip.active{background:var(--accent);color:#0f172a;border-color:var(--accent);font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;overflow:hidden;display:flex;flex-direction:column}
.card img{width:100%;aspect-ratio:460/215;object-fit:cover;display:block}
.card-body{padding:12px;display:flex;flex-direction:column;gap:8px;flex:1}
.row{display:flex;justify-content:space-between;align-items:center;gap:8px}
.title{font-weight:700;font-size:1rem}.badge{padding:3px 9px;border-radius:8px;font-weight:800;font-size:.8rem;color:#fff;white-space:nowrap}
.gA{background:var(--A)}.gB{background:var(--B)}.gC{background:var(--C)}.gD{background:var(--D)}
.tags{display:flex;flex-wrap:wrap;gap:6px}.tag{background:#0f172a;border:1px solid var(--border);color:var(--muted);padding:2px 8px;border-radius:6px;font-size:.75rem}
.desc{font-size:.86rem;color:#cbd5e1;margin:0}
.box{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:16px;margin-bottom:14px}
.cta{display:inline-block;background:var(--accent);color:#0f172a;font-weight:800;padding:11px 16px;border-radius:10px;margin-top:8px}
.aff-grid{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0 8px}
.aff-btn{display:inline-block;background:#0f172a;border:1px solid var(--accent);color:var(--accent);font-weight:700;padding:10px 14px;border-radius:10px;font-size:.9rem}
.aff-note{font-size:.75rem;color:var(--muted);margin:6px 0 0}
footer{margin-top:28px;padding-top:16px;border-top:1px solid var(--border);color:var(--muted);font-size:.78rem}
"""


def render_list_page(games: list[dict], lang: str) -> str:
    is_ko = lang == "ko"
    other = "en" if is_ko else "ko"
    page_title = "3D 멀미 없는 게임 검색 DB | NoMotionGames" if is_ko else "Motion Sickness Safe Games DB | NoMotionGames"
    h1 = "3D 멀미 없는 게임 필터 DB" if is_ko else "Motion Sickness Safe Games DB"
    sub = "스팀 유저 리뷰와 카메라 시점 분석 기반 멀미 안전 등급 (A~D)" if is_ko else "Find 2D, isometric, and comfort-tested PC games without 3D dizziness."
    search_ph = "게임 이름 검색 (예: 하데스, Cyberpunk)..." if is_ko else "Search games (e.g., Hades, Cyberpunk)..."
    disclaimer = (
        "※ 본 사이트의 멀미 안전 등급은 공개된 Steam 유저 리뷰와 카메라 시점 정보를 바탕으로 AI가 정리한 참고 지표이며 의학적 보장이 아닙니다. 일부 링크는 제휴 수수료를 받을 수 있습니다."
        if is_ko else
        "Disclaimer: Safety grades are reference indicators based on public Steam reviews and camera specs, not medical advice. Some outbound links may be affiliate links."
    )
    safe_json = json.dumps(games, ensure_ascii=False).replace("</", "<\\/")

    tpl = """<!doctype html>
<html lang="__LANG__">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<meta name="description" content="__SUB__">
<link rel="alternate" hreflang="en" href="__SITE__/en/">
<link rel="alternate" hreflang="ko" href="__SITE__/ko/">
<link rel="alternate" hreflang="x-default" href="__SITE__/en/">
<style>__CSS__</style>
</head>
<body>
<div class="wrap">
<header>
  <a class="logo" href="/__LANG__/">NoMotionGames</a>
  <a class="lang-btn" href="/__OTHER__/">__OTHER_LABEL__</a>
</header>
<section class="hero">
  <h1>__H1__</h1>
  <p>__SUB__</p>
  <input id="q" class="search" type="search" placeholder="__PH__">
  <div class="chips" id="filters">
    <button class="chip active" data-k="grade" data-v="all">__F_ALL__</button>
    <button class="chip" data-k="grade" data-v="A">__F_A__</button>
    <button class="chip" data-k="grade" data-v="AB">__F_AB__</button>
    <button class="chip" data-k="no3d" data-v="1">__F_NO3D__</button>
    <button class="chip" data-k="single" data-v="1">__F_SINGLE__</button>
    <button class="chip" data-k="turn" data-v="1">__F_TURN__</button>
  </div>
</section>
<div id="count" style="color:#94a3b8;font-size:.85rem;margin-bottom:10px"></div>
<main id="grid" class="grid"></main>
<footer>__DISC__</footer>
</div>
<script>
const LANG="__LANG__";
const GAMES=__JSON__;
const state={grade:"all",no3d:false,single:false,turn:false,q:""};
const camLabels=LANG==="ko"?{ "2d":"2D","topdown":"탑다운/쿼터뷰","fixed3d":"고정 3D","free3d":"자유 3D" }:{ "2d":"2D","topdown":"Top-Down/Iso","fixed3d":"Fixed 3D","free3d":"Free 3D" };
function esc(s){return String(s||"").replace(/[&<>"']/g,m=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[m]));}
function render(){
  const list=GAMES.filter(g=>{
    if(state.grade==="A" && g.safety_grade!=="A") return false;
    if(state.grade==="AB" && !["A","B"].includes(g.safety_grade)) return false;
    if(state.no3d && g.free_3d_camera) return false;
    if(state.single && !g.offline_single) return false;
    if(state.turn && !g.turn_based) return false;
    if(state.q){
      const hay=(g.title_en+" "+g.title_ko).toLowerCase();
      if(!hay.includes(state.q)) return false;
    }
    return true;
  });
  document.getElementById("count").textContent=LANG==="ko"?`표시된 게임: ${list.length}개`:`Showing ${list.length} games`;
  document.getElementById("grid").innerHTML=list.map(g=>{
    const title=LANG==="ko"?g.title_ko:g.title_en;
    const sum=LANG==="ko"?g.summary_ko:g.summary_en;
    const cam=camLabels[g.camera_type]||g.camera_type;
    return `<a class="card" href="/${LANG}/game/${esc(g.slug)}/">
      <img src="${esc(g.header_image)}" alt="${esc(title)}" loading="lazy">
      <div class="card-body">
        <div class="row"><div class="title">${esc(title)}</div><span class="badge g${esc(g.safety_grade)}">Grade ${esc(g.safety_grade)}</span></div>
        <div class="tags"><span class="tag">${esc(cam)}</span>${g.free_3d_camera?"":`<span class="tag">${LANG==="ko"?"카메라 회전 없음":"No 3D Rotation"}</span>`}${g.turn_based?`<span class="tag">${LANG==="ko"?"턴제":"Turn-Based"}</span>`:""}</div>
        <p class="desc">${esc(sum)}</p>
      </div></a>`;
  }).join("");
}
document.getElementById("q").addEventListener("input",e=>{state.q=e.target.value.trim().toLowerCase();render();});
document.querySelectorAll("#filters .chip").forEach(btn=>{
  btn.addEventListener("click",()=>{
    const k=btn.dataset.k,v=btn.dataset.v;
    if(k==="grade"){
      state.grade=v;
      document.querySelectorAll('#filters .chip[data-k="grade"]').forEach(b=>b.classList.toggle("active",b.dataset.v===v));
    }else{
      state[k]=!state[k];
      btn.classList.toggle("active",state[k]);
    }
    render();
  });
});
render();
</script>
</body></html>"""
    return (
        tpl.replace("__LANG__", lang)
        .replace("__OTHER__", other)
        .replace("__OTHER_LABEL__", "English" if is_ko else "한국어")
        .replace("__TITLE__", esc(page_title))
        .replace("__SUB__", esc(sub))
        .replace("__H1__", esc(h1))
        .replace("__PH__", esc(search_ph))
        .replace("__SITE__", SITE_URL)
        .replace("__CSS__", COMMON_CSS)
        .replace("__JSON__", safe_json)
        .replace("__DISC__", esc(disclaimer))
        .replace("__F_ALL__", "전체" if is_ko else "All")
        .replace("__F_A__", "A등급 (완전 안전)" if is_ko else "Grade A (Safe)")
        .replace("__F_AB__", "A~B등급" if is_ko else "Grade A-B")
        .replace("__F_NO3D__", "3D 회전 없음" if is_ko else "No 3D Rotation")
        .replace("__F_SINGLE__", "싱글플레이" if is_ko else "Single-Player")
        .replace("__F_TURN__", "턴제" if is_ko else "Turn-Based")
    )


def render_detail_page(g: dict, safe_alts: list[dict], lang: str) -> str:
    is_ko = lang == "ko"
    other = "en" if is_ko else "ko"
    title = to_str(g.get("title_ko") if is_ko else g.get("title_en"))
    summary = to_str(g.get("summary_ko") if is_ko else g.get("summary_en"))
    tips = to_str(g.get("tips_ko") if is_ko else g.get("tips_en"))
    triggers = to_list(g.get("motion_triggers_ko") if is_ko else g.get("motion_triggers_en"))
    grade = to_str(g.get("safety_grade", "C"))
    seo_title = f"{title} 3D 멀미 등급({grade}) 및 완화 설정 | NoMotionGames" if is_ko else f"Does {title} Cause Motion Sickness? Grade {grade} | NoMotionGames"
    trig_html = "".join(f'<span class="tag">{esc(t)}</span>' for t in triggers)

    coupang_html = ""
    if is_ko and grade in ("C", "D"):
        btns = "".join(
            f'<a class="aff-btn" href="{esc(url)}" target="_blank" rel="noopener noreferrer sponsored">{esc(label)} →</a>'
            for label, url in COUPANG_ITEMS
        )
        coupang_html = (
            '<div class="box">'
            '<h2 style="margin-top:0;font-size:1.05rem">3D 멀미 완화 추천 아이템</h2>'
            '<p style="margin:0 0 8px;color:#cbd5e1;font-size:.9rem">장시간 3D 게임 플레이 시 울렁거림이 심하다면 손목 지압 멀미밴드가 도움이 될 수 있습니다.</p>'
            f'<div class="aff-grid">{btns}</div>'
            '<p class="aff-note">※ 이 포스팅은 쿠팡 파트너스 활동의 일환으로, 이에 따른 일정액의 수수료를 제공받습니다.</p>'
            '</div>'
        )

    alt_html = ""
    if grade in ("C", "D") and safe_alts:
        cards = "".join(
            f'<a class="card" href="/{lang}/game/{esc(a.get("slug"))}/">'
            f'<img src="{esc(a.get("header_image"))}" alt="{esc(a.get("title_ko") if is_ko else a.get("title_en"))}" loading="lazy">'
            f'<div class="card-body"><div class="row"><div class="title">{esc(a.get("title_ko") if is_ko else a.get("title_en"))}</div>'
            f'<span class="badge gA">Grade A</span></div></div></a>'
            for a in safe_alts[:3]
        )
        alt_title = "멀미 걱정 없는 Grade A 대체 추천 게임" if is_ko else "Safer Grade A Alternatives (Zero 3D Rotation)"
        alt_html = f'<div class="box"><h2 style="margin-top:0;font-size:1.1rem">{alt_title}</h2><div class="grid">{cards}</div></div>'

    steam_url = f"https://store.steampowered.com/app/{g['appid']}/"
    disclaimer = (
        "※ 공개된 Steam 유저 리뷰와 시점 정보를 분석한 참고 지표이며 의학적 보장이 아닙니다."
        if is_ko else
        "Disclaimer: Reference indicator based on public Steam reviews and camera specs, not medical advice."
    )
    return f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(seo_title)}</title>
<meta name="description" content="{esc(summary)}">
<link rel="alternate" hreflang="en" href="{SITE_URL}/en/game/{esc(g.get('slug'))}/">
<link rel="alternate" hreflang="ko" href="{SITE_URL}/ko/game/{esc(g.get('slug'))}/">
<link rel="alternate" hreflang="x-default" href="{SITE_URL}/en/game/{esc(g.get('slug'))}/">
<style>{COMMON_CSS}</style>
</head>
<body>
<div class="wrap">
<header>
  <a class="logo" href="/{lang}/">← NoMotionGames</a>
  <a class="lang-btn" href="/{other}/game/{esc(g.get('slug'))}/">{'English' if is_ko else '한국어'}</a>
</header>
<div class="box">
  <img src="{esc(g.get('header_image'))}" alt="{esc(title)}" style="width:100%;border-radius:10px;margin-bottom:12px">
  <div class="row"><h1 style="margin:0;font-size:1.4rem">{esc(title)}</h1><span class="badge g{esc(grade)}">Grade {esc(grade)}</span></div>
  <p style="margin:12px 0">{esc(summary)}</p>
  <div class="tags" style="margin-bottom:12px">{trig_html}</div>
  <h2 style="font-size:1.05rem;margin:14px 0 6px">{'멀미 완화 세팅 팁' if is_ko else 'Comfort Settings Tips'}</h2>
  <p style="margin:0 0 12px;color:#cbd5e1">{esc(tips)}</p>
  <p style="font-size:.82rem;color:#94a3b8">{'분석 리뷰 표본' if is_ko else 'Review sample'}: {g.get('review_sample_count', 0)} ({'멀미 키워드 언급' if is_ko else 'motion keywords'}: {g.get('motion_hit_count', 0)}) · {esc(g.get('updated_at'))}</p>
  <a class="cta" href="{steam_url}" target="_blank" rel="noopener noreferrer">{'Steam 스토어 보기' if is_ko else 'View on Steam'}</a>
</div>
{coupang_html}
{alt_html}
<footer>{esc(disclaimer)}</footer>
</div></body></html>"""


def write_site(games: list[dict]) -> None:
    safe_alts = [g for g in games if g.get("safety_grade") == "A"]
    urls = [f"{SITE_URL}/en/", f"{SITE_URL}/ko/"]

    root_redirect = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NoMotionGames</title>
<script>const l=(navigator.language||"").toLowerCase();location.replace(l.startsWith("ko")?"/ko/":"/en/");</script>
<noscript><meta http-equiv="refresh" content="0;url=/en/"></noscript></head>
<body style="background:#0f172a;color:#fff;font-family:sans-serif;padding:24px"><a href="/en/" style="color:#38bdf8">English</a> | <a href="/ko/" style="color:#38bdf8">한국어</a></body></html>"""
    (DIST_DIR / "index.html").write_text(root_redirect, encoding="utf-8")

    for lang in ("en", "ko"):
        lang_dir = DIST_DIR / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        (lang_dir / "index.html").write_text(render_list_page(games, lang), encoding="utf-8")
        for g in games:
            gdir = lang_dir / "game" / to_str(g.get("slug"))
            gdir.mkdir(parents=True, exist_ok=True)
            (gdir / "index.html").write_text(render_detail_page(g, safe_alts, lang), encoding="utf-8")
            urls.append(f"{SITE_URL}/{lang}/game/{to_str(g.get('slug'))}/")

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sm = ['<?xml version="1.0" encoding="UTF-8"?>', '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for u in urls:
        sm.append(f"<url><loc>{esc(u)}</loc><lastmod>{today}</lastmod></url>")
    sm.append("</urlset>")
    (DIST_DIR / "sitemap.xml").write_text("\n".join(sm), encoding="utf-8")
    (DIST_DIR / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}/sitemap.xml\n", encoding="utf-8")


if __name__ == "__main__":
    all_games = build_data()
    write_site(all_games)
    print(f"[DONE] Built site for {len(all_games)} games.")
