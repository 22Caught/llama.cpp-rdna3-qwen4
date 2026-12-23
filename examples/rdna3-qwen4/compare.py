#!/usr/bin/env python3
"""Compare Qwen4-35B-A3B servers (this branch, official llama.cpp, Avalon, Strata, ...) on speed and exact quoting.

Every server gets the same prompts over the OpenAI chat API, and all times are taken here, at the client, so the numbers
do not depend on how each engine counts. Run one server at a time:

    compare.py run --name this-branch --text mybook.txt           # server on port 8080
    compare.py run --name avalon      --text mybook.txt --url http://127.0.0.1:9000
    compare.py table                                              # side by side, as Markdown

--text takes your own documents (UTF-8, several allowed) and should be long enough for the largest depth: about 4 characters per token
in English, fewer in other scripts. The same files must be used for every server. Only the Python standard library is needed.
"""
import argparse, difflib, http.client, json, os, random, re, sys, time, unicodedata, urllib.error, urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("run", help="measure one running server")
r.add_argument("--name", required=True, help="label for the table")
r.add_argument("--url", default="http://127.0.0.1:8080")
r.add_argument("--model", default="qwen4-35b-a3b", help="model name to send; llama-server ignores it")
r.add_argument("--text", nargs="+", required=True, help="UTF-8 text files")
r.add_argument("--depths", default="1000,8000,32000,60000", help="prompt sizes in tokens (default %(default)s)")
r.add_argument("--reps", type=int, default=3, help="runs per depth, the median counts (default %(default)s)")
r.add_argument("--gen", type=int, default=256, help="tokens to write per run (default %(default)s)")
r.add_argument("--quotes", type=int, default=8, help="passages to quote per depth, 0 = skip (default %(default)s)")
r.add_argument("--note", default="", help="settings worth remembering: file, quant, cache type, draft tokens")
r.add_argument("--timeout", type=int, default=1800)
for p in (r, sub.add_parser("table", help="print the saved results side by side")):
    p.add_argument("--dir", default="qwen4-compare", help="folder for the results (default %(default)s)")
a = ap.parse_args()


class Stop(Exception):
    """the server cannot go on; what was measured until then is kept"""


def median(v):
    v = sorted(v); n = len(v)
    return None if not n else v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def chat(prompt, max_tokens):
    """one streamed request: text, seconds to the first token, seconds from first to last token, token counts"""
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out, usage, first, last, t0 = [], None, None, None, time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=a.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"): continue
                line = line[5:].strip()
                if line == "[DONE]": break
                ev = json.loads(line)
                if ev.get("error"): raise Stop(f"server error: {ev['error']}")
                usage = ev.get("usage") or usage
                for c in ev.get("choices") or []:
                    d = c.get("delta") or {}
                    s = (d.get("reasoning_content") or "") + (d.get("content") or "")
                    if s:
                        last = time.perf_counter()
                        if first is None: first = last
                        out.append(d.get("content") or "")
    except urllib.error.HTTPError as e:
        raise Stop(f"server refused the request ({e.code}): {e.read().decode('utf-8', 'replace')[:400]}")
    except (OSError, http.client.HTTPException) as e:
        raise Stop(f"no answer from {a.url}: {e}")
    if first is None:
        if max_tokens > 8: raise Stop("the server returned no text")
        first = last = time.perf_counter()  # only the token count was wanted
    if not usage: raise Stop("the server does not report token counts (stream_options.include_usage), so its speed cannot be measured fairly")
    return "".join(out), first - t0, last - first, usage["prompt_tokens"], usage["completion_tokens"]


def norm(s): return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def script(c):
    """rough script of a letter, from its Unicode name ("GREEK", "ARABIC", "CJK", ...)"""
    if not c.isalpha(): return None
    n = unicodedata.name(c, "").split(" ")[0]
    return n.split("-")[0] or None


def prompt_sizes(text, depths):
    """characters of the text that hold each number of tokens. Tokens per character differ a lot between scripts, and a text can change
    script on the way, so they are measured on pieces along the part that the largest depth can need"""
    ask = "Warm-up, answer OK.\n\n"
    base = chat(ask + "a", 4)[3] - 1        # the chat template and the question
    step = max(len(text[:max(depths) * 8]) // 40, 1000)
    at = [(0, 0.0)]                          # (characters, tokens) up to the end of each stretch
    while at[-1][0] < len(text) and at[-1][1] < max(depths):
        start = at[-1][0]
        end = min(start + step, len(text))
        piece = text[max((start + end) // 2 - 500, start):][:min(1000, end - start)]
        rate = max(chat(ask + piece, 4)[3] - base, 1) / len(piece)
        at.append((end, at[-1][1] + rate * (end - start)))
    sizes = {}
    for d in depths:
        for (c0, t0), (c1, t1) in zip(at, at[1:]):
            if t1 >= d:
                sizes[d] = int(c0 + (c1 - c0) * (d - t0) / (t1 - t0)); break
    return sizes, at[-1]


def pick_passages(text, n, rng):
    """n (start, opening, passage) triples: about 45 words, whose first 8 words occur once in the text"""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if len(words) < 120: return []
    got, tries = [], 0
    while len(got) < n and tries < n * 40:
        tries += 1
        i = rng.randrange(10, len(words) - 60)
        opening = text[words[i][0]:words[i + 7][1]]
        if norm(text).count(norm(opening)) == 1 and all(abs(i - j) > 60 for j, _, _ in got):
            got.append((i, opening, text[words[i][0]:words[i + 44][1]]))
    return got


def run():
    text = "\n\n".join(open(p, encoding="utf-8").read() for p in a.text)
    depths = sorted(int(x) for x in a.depths.split(","))
    if len(text) < 1000: sys.exit("--text is too short")
    sizes, (chars_seen, tok_seen) = prompt_sizes(text, depths)
    print(f"{a.name}: about {chars_seen / tok_seen:.2f} characters per token", flush=True)
    res = {"name": a.name, "note": a.note, "texts": [[os.path.basename(p), os.path.getsize(p)] for p in a.text], "gen": a.gen, "date": time.strftime("%Y-%m-%d %H:%M"), "speed": [], "quotes": []}
    stopped = None
    try:
        for d in depths:
            if d not in sizes:
                print(f"  {d} tokens: skipped, the text only holds about {int(tok_seen)}"); continue
            doc = text[:sizes[d]]
            pre, dec, n_p = [], [], 0
            for k in range(a.reps):
                # a different first line each time, so that no engine can answer from its prompt cache
                out, ttft, gen_s, n_p, n_c = chat(f"Run {k} {random.random()}\n\n{doc}\n\nWrite a detailed summary of the text above, in English.", a.gen)
                pre.append(n_p / ttft)
                if n_c >= 16 and gen_s > 0: dec.append((n_c - 1) / gen_s)
            row = {"depth": d, "prompt_tokens": n_p, "prefill": median(pre), "decode": median(dec), "prefill_all": pre, "decode_all": dec}
            res["speed"].append(row)
            print(f"  {n_p:>7} tokens: reading {row['prefill']:8.0f} tok/s   writing {row['decode'] or float('nan'):6.1f} tok/s", flush=True)
            if a.quotes:
                # the same passages for every server: the seed depends only on the depth
                rows, warned = [], False
                own = {script(c) for c in doc} | {"LATIN"}
                for _, opening, want in pick_passages(doc, a.quotes, random.Random(d)):
                    out, *_ = chat(f"{doc}\n\n---\nOne passage in the text above begins with these words:\n{opening}\n\nCopy the passage word for word from the text, "
                                   f"starting with those words and continuing for about {len(want.split()) + 5} words. Output only the copied text, with no comment and no quotation marks.", 400)
                    if not out.strip() and not warned:
                        warned = True
                        print("           note: no answer text, only thinking. Turn thinking off in this server, or its quotes count as failures")
                    got, w = norm(out), norm(want)
                    got = got[:len(w)]
                    rows.append({"exact": got == w, "similar": difflib.SequenceMatcher(None, got, w, autojunk=False).ratio(),
                                 "stray": sorted({str(script(c)) for c in out if script(c) and script(c) not in own}), "want": w, "got": norm(out)})
                if rows:
                    q = {"depth": d, "n": len(rows), "exact": sum(x["exact"] for x in rows), "similar": sum(x["similar"] for x in rows) / len(rows),
                         "stray": sum(bool(x["stray"]) for x in rows), "rows": rows}
                    res["quotes"].append(q)
                    print(f"           quoting: {q['exact']}/{q['n']} exact, {100 * q['similar']:.1f}% of characters, {q['stray']} with letters of another script", flush=True)
                else:
                    print("           quoting: skipped, no passage with a unique opening")
    except (Stop, KeyboardInterrupt) as e:
        stopped = str(e) or "interrupted"
        print(f"  stopped: {stopped}", file=sys.stderr)
    if not res["speed"]: sys.exit("nothing was measured, so nothing is saved")
    os.makedirs(a.dir, exist_ok=True)
    path = os.path.join(a.dir, re.sub(r"[^\w.-]+", "_", a.name) + ".json")
    with open(path, "w", encoding="utf-8") as f: json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"saved {path}")
    if stopped: sys.exit("The sizes finished before that are saved. If the context was too small, start the server with a larger one or use smaller --depths.")


def table():
    files = sorted(f for f in (os.listdir(a.dir) if os.path.isdir(a.dir) else []) if f.endswith(".json"))
    if not files: sys.exit(f"no results in {a.dir}; use 'run' first")
    rs = [json.load(open(os.path.join(a.dir, f), encoding="utf-8")) for f in files]
    if len({json.dumps([x["texts"], x["gen"]]) for x in rs}) > 1:
        print("Warning: these runs did not use the same text files or answer length, so they are not comparable.\n")
    depths = sorted({s["depth"] for x in rs for s in x["speed"]})
    def block(title, key, cell):
        rows = [(x["name"], [next((cell(s) for s in x[key] if s["depth"] == d), "-") for d in depths]) for x in rs]
        if all(c == "-" for _, cs in rows for c in cs): return
        print(f"**{title}**\n\n| Server | " + " | ".join(f"{d:,} tokens" for d in depths) + " |\n|---|" + "---:|" * len(depths))
        for n, cs in rows: print(f"| {n} | " + " | ".join(cs) + " |")
        print()
    block("Reading the prompt (tokens/s)", "speed", lambda s: f"{s['prefill']:,.0f}")
    block("Writing (tokens/s)", "speed", lambda s: f"{s['decode']:.1f}" if s["decode"] else "-")
    block("Exact quotes", "quotes", lambda q: f"{q['exact']}/{q['n']} ({100 * q['similar']:.1f}%)")
    block("Quotes with letters of another script", "quotes", lambda q: f"{q['stray']}/{q['n']}")
    for x in rs:
        if x["note"]: print(f"- {x['name']}: {x['note']}")


try:
    run() if a.cmd == "run" else table()
except Stop as e:
    sys.exit(str(e))
