#!/usr/bin/env bash
# Builds the one ZIP the LMS takes: report PDF + slides + results folder + the repository link.
#   bash tools/make_zip.sh https://github.com/<user>/UCS532_P23_WhereIdentityBreaks
set -euo pipefail
cd "$(dirname "$0")/.."
URL="${1:?give the public GitHub URL}"
NAME="UCS532_P23_1024170298_1024170296"
test -f report/main.pdf || (cd report && latexmk -pdf -interaction=nonstopmode main.tex >/dev/null)
test -f slides/UCS532_P23_slides.pptx || python slides/make_slides.py --repo "${URL#https://}"
rm -rf "/tmp/$NAME" && mkdir -p "/tmp/$NAME"
cp report/main.pdf "/tmp/$NAME/${NAME}_report.pdf"
cp slides/UCS532_P23_slides.pptx "/tmp/$NAME/${NAME}_slides.pptx"
cp -r results "/tmp/$NAME/results" && rm -rf "/tmp/$NAME/results/detections"   # cached boxes stay in the repo
printf "Public repository: %s\nReproduce: git clone %s && cd UCS532_P23_WhereIdentityBreaks && pip install -r requirements.txt && bash run_all.sh\n" "$URL" "$URL.git" > "/tmp/$NAME/GITHUB_LINK.txt"
(cd /tmp && rm -f "$NAME.zip" && zip -qr "$NAME.zip" "$NAME")
mv "/tmp/$NAME.zip" .
python tools/check_submission.py --zip "$NAME.zip" || true
echo "built $NAME.zip"
