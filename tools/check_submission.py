"""
tools/check_submission.py - check the repository (and optionally the ZIP) against the UCS532 rules.

  python tools/check_submission.py                       # the repository
  python tools/check_submission.py --zip ../UCS532_P23_1024170298_1024170296.zip

It checks what a script can check. Three items need a person: open the repo link in an incognito window,
run `bash run_all.sh` from a fresh clone on a second machine, and sign the declarations.
"""
import os, re, sys, json, glob, zipfile, argparse, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OK, BAD, TODO = "PASS", "FAIL", "TODO"
rows = []


def check(item, ok, detail="", todo=False):
    rows.append((OK if ok else (TODO if todo else BAD), item, detail))


def tracked_files():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return [f for f in out.split("\0") if f]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="the submission ZIP")
    ap.add_argument("--rolls", default="1024170298_1024170296")
    a = ap.parse_args()
    os.chdir(ROOT)

    # ---- README must have ------------------------------------------------------------------
    rd = open("README.md").read() if os.path.exists("README.md") else ""
    for sec, pat in [("problem", r"^## Problem"), ("dataset link + subset", r"^## Data"),
                     ("one command", r"bash run_all\.sh"), ("hardware + runtime", r"\*\*Hardware:\*\*"),
                     ("results table", r"\| Data \| Arm \| MOTA"), ("credits", r"^## Credits"),
                     ("AI declaration", r"^## AI declaration"), ("contribution statement", r"^## Contribution")]:
        check(f"README: {sec}", re.search(pat, rd, re.M) is not None)
    contrib = rd.split("## Contribution statement")[-1].split("##")[0]
    check("README: contribution statement filled in", "…" not in contrib, "replace the '…' with what each of you did",
          todo=True)
    PLACEHOLDER = "<GITHUB-" + "USER>"          # built in two parts so a search-and-replace cannot change it
    check("README: GitHub user filled in", PLACEHOLDER not in rd, "replace the placeholder in README and colab/", todo=True)
    check("requirements.txt", os.path.exists("requirements.txt"))
    check("run_all.sh", os.path.exists("run_all.sh"))

    # ---- seeds and logs ----------------------------------------------------------------
    log = "results/logs/pipeline.log"
    check("seed printed in the log", os.path.exists(log) and "SEED =" in open(log).read(), log)
    check("results/summary.json (from a full run)", os.path.exists("results/summary.json"),
          "run `bash run_all.sh` and commit results/")
    if os.path.exists("results/summary.json"):
        s = json.load(open("results/summary.json"))
        check("full run includes our clip", "own_clip" in s["slices"], "annotations missing in data_annotations/?",
              todo=True)
        check("full run used a GPU (cached detections)", "none" not in s["environment"].get("gpu", "none"),
              s["environment"].get("gpu"), todo=True)

    # ---- repo clean -------------------------------------------------------------------
    files = tracked_files()
    if files is None:
        check("git repository", False, "not a git checkout - run inside your clone")
    else:
        big = [f for f in files if os.path.exists(f) and os.path.getsize(f) > 50e6]
        banned = [f for f in files if re.search(r"\.(pt|pth|onnx|mp4|avi|mov|mkv)$|^data/|^data_smoke/|^results_smoke/|"
                                                  r"^annotate_kit/|\.jpg$", f)]
        check("no file above 100 MB (warn above 50 MB)", not big, ", ".join(big))
        check("no data, frames, videos or checkpoints committed", not banned, ", ".join(banned[:8]))
        check("results committed", any(f.startswith("results/") for f in files), "git add results")

    # ---- report ----------------------------------------------------------------------
    tex = "report/main.tex"
    if os.path.exists(tex):
        t = open(tex).read()
        for sec in ["Related Work", "Method", "Experiments", "Ablation", "Failure Analysis",
                    "Changes from the Proposal", "Limitations", "Contribution Statement", "AI Declaration"]:
            check(f"report section: {sec}", re.search(r"\\section\*?\{" + sec, t, re.I) is not None)
        check("report: no TODO left", "TODO" not in t, "search main.tex for TODO", todo=True)
        check("report: GitHub link", "github.com/" in t and PLACEHOLDER not in t, todo=True)
    pdf = "report/main.pdf"
    if os.path.exists(pdf):
        try:
            from pypdf import PdfReader
            n = len(PdfReader(pdf).pages)
            check("report PDF length", 4 <= n <= 8, f"{n} pages in total (4-6 + references)")
        except ImportError:
            pass

    # ---- slides ----------------------------------------------------------------------
    pp = sorted(glob.glob("slides/*.pptx"))
    if pp:
        from pptx import Presentation
        from pptx.util import Pt
        p = Presentation(pp[-1])
        check("PPTX: at most 10 slides", len(p.slides) <= 10, f"{len(p.slides)} slides")
        small = [(i + 1, r.font.size.pt) for i, sl in enumerate(p.slides) for sh in sl.shapes if sh.has_text_frame
                 for para in sh.text_frame.paragraphs for r in para.runs
                 if r.font.size is not None and r.font.size < Pt(24) and r.text.strip()]
        check("PPTX: text 24 pt or larger", not small, f"smaller text on slides {sorted(set(i for i, _ in small))}")
        if os.path.exists("results/summary.json"):
            nums = set(re.findall(r"\d+\.\d+", open("results/tables/numbers.tex").read())) \
                if os.path.exists("results/tables/numbers.tex") else set()
            shown = set(re.findall(r"\d+\.\d+", " ".join(sh.text_frame.text for sl in p.slides for sh in sl.shapes
                                                           if sh.has_text_frame)))
            stray = sorted(shown - nums)
            check("PPTX: every decimal number is one of the report's numbers", not stray, ", ".join(stray[:10]))

    # ---- ZIP -------------------------------------------------------------------------
    if a.zip:
        name = os.path.basename(a.zip)
        check("ZIP name", name == f"UCS532_P23_{a.rolls}.zip", name)
        try:
            z = zipfile.ZipFile(a.zip)
            bad = z.testzip()
            names = z.namelist()
            check("ZIP opens", bad is None, bad or "")
            for want in (".pdf", ".pptx", "results/"):
                check(f"ZIP contains {want}", any(want in n for n in names))
        except zipfile.BadZipFile as e:
            check("ZIP opens", False, str(e))

    for item in ("repo opens in an incognito window", "run_all.sh from a fresh clone on a second machine",
                 "declarations signed"):
        rows.append((TODO, item, "a person must do this"))
    w = max(len(r[1]) for r in rows)
    for st, item, det in rows:
        print(f"[{st:4}] {item:<{w}}  {det}")
    n_bad = sum(r[0] == BAD for r in rows)
    print(f"\n{n_bad} FAIL, {sum(r[0] == TODO for r in rows)} TODO, {sum(r[0] == OK for r in rows)} PASS")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
