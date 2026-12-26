#!/bin/bash
# Step E5: publish the code and the website on GitHub. Run it again after every later change.
# Usage: bash tools/publish.sh
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
ROOT="$PWD"
USER_NAME="raviraja1218"
REPO="$USER_NAME/certis"
REMOTE="https://github.com/$REPO.git"
PAGE="https://$USER_NAME.github.io/certis/"
COPY="$(dirname "$ROOT")/certis-public"
# Use the GitHub sign-in of gh only for these commands. No global setting is changed.
push() { git -c credential.helper= -c credential.helper='!gh auth git-credential' "$@"; }

ACCOUNT="$(gh api user --jq .login)" || { echo "STOP: sign in first with gh auth login"; exit 1; }
[ "$ACCOUNT" = "$USER_NAME" ] || { echo "STOP: signed in as $ACCOUNT, not as $USER_NAME"; exit 1; }

echo "== 1. Build and check the website"
(cd web/early && npm run build > /dev/null)
CHECK="$(python -m export.check_page)"
echo "$CHECK" | tail -1
case "$CHECK" in *"STEP E4 PASSED"*) ;; *) exit 1 ;; esac

echo "== 2. Make the public copy"
bash tools/make_public_copy.sh
EMAIL="$(git -C "$COPY" config user.email)"

echo
echo "This makes public:  https://github.com/$REPO  and  $PAGE"
read -r -p "Type publish to continue: " ANSWER
[ "$ANSWER" = "publish" ] || { echo "Nothing was published"; exit 1; }

echo "== 3. Code"
if gh repo view "$REPO" > /dev/null 2>&1; then
  OLD="$(push ls-remote "$REMOTE" refs/heads/main | cut -f1)"
  if [ -n "$OLD" ] && ! git -C "$COPY" merge-base --is-ancestor "$OLD" HEAD 2>/dev/null; then
    echo "STOP: $REPO already has other content on main. Nothing was changed."; exit 1
  fi
else
  gh repo create "$REPO" --public --homepage "$PAGE" \
    --description "Can a fast soft-tissue model notice when it may be wrong? Simulation study with an interactive 3D website."
fi
push -C "$COPY" push --quiet "$REMOTE" main --tags
echo "code pushed"

echo "== 4. Website"
SITE="$(mktemp -d)"
cp -R web/early/dist/. "$SITE"
touch "$SITE/.nojekyll"
git -C "$SITE" init --quiet --initial-branch=gh-pages
git -C "$SITE" add -A
git -C "$SITE" -c user.name="$USER_NAME" -c user.email="$EMAIL" commit --quiet -m "Website built from $(git -C "$COPY" rev-parse --short HEAD)"
push -C "$SITE" push --quiet --force "$REMOTE" gh-pages
rm -rf "$SITE"
if ! gh api "repos/$REPO/pages" > /dev/null 2>&1; then
  gh api --method POST "repos/$REPO/pages" -f "source[branch]=gh-pages" -f "source[path]=/" > /dev/null
fi
echo "website pushed"

echo "== 5. Wait until the new website is online"
SCRIPT="$(grep -o 'assets/index-[^"]*\.js' web/early/dist/index.html | head -1)"
for i in $(seq 1 60); do
  HTML="$(curl -fsS "$PAGE?t=$i" 2>/dev/null || true)"
  case "$HTML" in *"$SCRIPT"*) echo "ONLINE: $PAGE"; exit 0 ;; esac
  sleep 5
done
echo "PUSHED, BUT NOT ONLINE YET. Look again in 10 minutes: $PAGE"
