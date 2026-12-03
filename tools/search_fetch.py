"""Search public archives and download candidates, with metadata and numbered contact sheets.

Reads fetch/search/<folder>.txt. Each line is one of:
  commons|<search words>|<max files>
  loc|<search words>|<max items>|<year from>|<year to>          (Library of Congress photos/prints)
  news|<search words>|<max pages>|<year from>|<year to>         (Chronicling America newspaper pages)
Keeps only public domain / CC0 / CC BY / CC BY-SA (Commons) or "no known restrictions" items (LOC).
Writes <folder>/S###_<slug>.jpg (<=2400 px), S###.json, index.tsv and contact_##.jpg sheets.
"""
import io, json, pathlib, re, sys, time, urllib.error, urllib.parse, urllib.request
from PIL import Image, ImageDraw, ImageFont

UA = "fable-transfer-fetch/1.0 (github.com/ashish91aggarwal-alt/fable-transfer)"
OK_LIC = re.compile(r"public domain|^pd|cc0|cc by(-sa)?( |$)|no known|no restrictions", re.I)


def get(url, tries=4):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and a < tries - 1 and "loc.gov" not in url:
                w = int(e.headers.get("Retry-After") or 0) or 15 * (a + 1); print("wait", w, url[:80]); time.sleep(w); continue
            raise
        except Exception as e:
            print("  retry", type(e).__name__, url[:70], flush=True)
            if a < tries - 1: time.sleep(10); continue
            raise


def jget(url):
    return json.loads(get(url))


def save_img(data, out, maxw=2400):
    im = Image.open(io.BytesIO(data)); im = im.convert("RGB")
    if max(im.size) > maxw:
        im.thumbnail((maxw, maxw), Image.LANCZOS)
    im.save(out, quality=90)
    return im.size


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]


def commons(q, n, dest, idx):
    p = {"action": "query", "format": "json", "generator": "search", "gsrsearch": f"{q} filetype:bitmap", "gsrnamespace": "6",
         "gsrlimit": str(min(50, n * 3)), "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata"}
    pages = sorted(jget("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(p)).get("query", {}).get("pages", {}).values(),
                   key=lambda x: x.get("index", 0))
    got = 0
    for pg in pages:
        if got >= n: break
        ii = (pg.get("imageinfo") or [None])[0]
        if not ii or min(ii["width"], ii["height"]) < 300: continue
        if ii.get("mime") not in ("image/jpeg", "image/png"): continue
        m = ii.get("extmetadata", {}); lic = (m.get("LicenseShortName") or {}).get("value", "")
        if not OK_LIC.search(lic): continue
        url = ii["url"]
        if ii["width"] > 1920:   # standard thumbnail step, served from cache
            fn = ii["url"].split("/")[-1]
            url = ii["url"].replace("/commons/", "/commons/thumb/") + f"/1920px-{fn}"
        print("  get", pg["title"][5:60], flush=True)
        try: data = get(url)
        except Exception as e: print("fail", pg["title"], e); continue
        k = len(idx) + 1; name = f"S{k:03d}_{slug(pg['title'][5:])}"
        try: size = save_img(data, dest / f"{name}.jpg")
        except Exception as e: print("bad image", e); continue
        clean = lambda v: re.sub(r"<[^>]+>", "", (m.get(v) or {}).get("value", ""))[:300]
        meta = {"id": f"S{k:03d}", "file": f"{name}.jpg", "source": "commons", "title": pg["title"], "page": ii.get("descriptionurl"),
                "license": lic, "artist": clean("Artist"), "date": clean("DateTimeOriginal"), "desc": clean("ImageDescription"),
                "credit": clean("Credit"), "query": q, "size": size}
        (dest / f"S{k:03d}.json").write_text(json.dumps(meta, indent=1)); idx.append(meta); got += 1; time.sleep(4)


def loc(q, n, y0, y1, dest, idx, kind):
    if kind == "news":
        base = "https://www.loc.gov/collections/chronicling-america/"
        params = {"q": q, "dates": f"{y0}/{y1}", "fo": "json", "c": str(n * 2), "at": "results"}
    else:
        base = "https://www.loc.gov/photos/"
        params = {"q": q, "dates": f"{y0}/{y1}", "fo": "json", "c": str(n * 3), "at": "results"}
    res = jget(base + "?" + urllib.parse.urlencode(params)).get("results", [])
    got = 0
    for r in res:
        if got >= n: break
        imgs = r.get("image_url") or []
        if not imgs: continue
        rights = " ".join(r.get("rights", []) if isinstance(r.get("rights"), list) else [str(r.get("rights", ""))])
        if kind != "news" and rights and not OK_LIC.search(rights) and "restrict" in rights.lower(): continue
        url = imgs[-1]
        if url.startswith("//"): url = "https:" + url
        url = re.sub(r"#.*$", "", url)
        if kind == "news":   # ask IIIF for a large page image
            url = re.sub(r"/full/[^/]+/0/default\.jpg", "/full/pct:50/0/default.jpg", url)
        try: data = get(url)
        except Exception as e: print("fail", url[:90], e); continue
        k = len(idx) + 1; name = f"S{k:03d}_{slug(r.get('title', 'loc'))}"
        try: size = save_img(data, dest / f"{name}.jpg", maxw=4000 if kind == "news" else 2400)
        except Exception as e: print("bad image", e); continue
        meta = {"id": f"S{k:03d}", "file": f"{name}.jpg", "source": "loc-" + kind, "title": r.get("title"), "page": r.get("url") or r.get("id"),
                "date": r.get("date"), "rights": rights[:300], "query": q, "size": size, "img": url}
        (dest / f"S{k:03d}.json").write_text(json.dumps(meta, indent=1)); idx.append(meta); got += 1; time.sleep(3)


def sheets(dest, idx):
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception: font = ImageFont.load_default()
    W, H, per = 360, 290, 30
    for s in range(0, len(idx), per):
        chunk = idx[s:s + per]; sheet = Image.new("RGB", (W * 6, H * 5), "white"); d = ImageDraw.Draw(sheet)
        for i, m in enumerate(chunk):
            im = Image.open(dest / m["file"]); im.thumbnail((W - 8, H - 34)); x, y = (i % 6) * W, (i // 6) * H
            sheet.paste(im, (x + 4, y + 4)); d.text((x + 6, y + H - 30), m["id"] + " " + (m.get("query") or "")[:20], fill="red", font=font)
        sheet.save(dest / f"contact_{s // per + 1:02d}.jpg", quality=80)


import subprocess


def push(msg):
    subprocess.run("git add -A && git commit -q -m \"%s\" && (git pull -q --rebase || true) && git push -q" % msg, shell=True)


for lst in sorted(pathlib.Path("fetch/search").glob("*.txt")):
    dest = pathlib.Path(lst.stem)
    if (dest / "index.tsv").exists() or lst.read_text().startswith("#skip"): continue
    dest.mkdir(exist_ok=True)
    done_f = dest / "done.txt"; done = set(done_f.read_text().splitlines()) if done_f.exists() else set()
    idx = [json.loads(p.read_text()) for p in sorted(dest.glob("S[0-9][0-9][0-9].json"))]
    lines = [l for l in lst.read_text().splitlines() if l.strip() and not l.startswith("#")]
    lines.sort(key=lambda l: l.split("|")[0] != "commons")      # Commons first; LOC last (strict rate limits)
    for line in lines:
        if line in done: continue
        parts = [p.strip() for p in line.split("|")]
        print("==", line, flush=True)
        t0 = time.time()
        try:
            if parts[0] == "commons": commons(parts[1], int(parts[2]), dest, idx)
            elif parts[0] in ("loc", "news"): loc(parts[1], int(parts[2]), parts[3], parts[4], dest, idx, parts[0])
        except Exception as e: print("query failed", line, e, flush=True)
        done.add(line); done_f.write_text("\n".join(sorted(done)))
        push("search: " + parts[1][:40])
        print("  took", int(time.time() - t0), "s; total", len(idx), flush=True)
    (dest / "index.tsv").write_text("\n".join(f"{m['id']}\t{m['source']}\t{m.get('title')}\t{m.get('license', m.get('rights', ''))}\t{m.get('date', '')}" for m in idx))
    sheets(dest, idx)
    push("search done: " + lst.stem)
    print("done", lst.stem, len(idx), flush=True)
