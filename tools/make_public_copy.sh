#!/bin/bash
# Step E5: make a copy of the repository for GitHub, in which the private commit email is replaced.
# The original repository is never changed. The same history always gives the same copy.
# Usage: bash tools/make_public_copy.sh
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
USER_NAME="raviraja1218"
COPY="$(dirname "$PWD")/certis-public"
PRIVATE="$(git log --all --format='%ae%n%ce' | sort -u | grep -v 'noreply' || true)"

[ -z "$(git status --porcelain)" ] || { echo "STOP: commit your changes first"; exit 1; }
ID="$(curl -fsS "https://api.github.com/users/$USER_NAME" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')"
export PUBLIC_EMAIL="$ID+$USER_NAME@users.noreply.github.com"

if [ -e "$COPY" ]; then
  [ -f "$COPY/.git/made-by-certis" ] || { echo "STOP: $COPY exists and was not made by this script"; exit 1; }
  rm -rf "$COPY"
fi
git clone --quiet --no-local --branch main . "$COPY"
touch "$COPY/.git/made-by-certis"
cd "$COPY"
git remote remove origin
FILTER_BRANCH_SQUELCH_WARNING=1 git filter-branch --tag-name-filter cat --env-filter '
  export GIT_AUTHOR_EMAIL="$PUBLIC_EMAIL" GIT_COMMITTER_EMAIL="$PUBLIC_EMAIL"' -- --all > /dev/null
# A tag can hold an email of its own, so every tag becomes a plain pointer to its commit.
for tag in $(git tag); do git tag -f "$tag" "$tag^{commit}" > /dev/null; done
git for-each-ref --format='%(refname)' refs/original refs/remotes | while read -r ref; do git update-ref -d "$ref"; done
git reflog expire --expire=now --all
git gc --quiet --prune=now
git config user.name "$USER_NAME"
git config user.email "$PUBLIC_EMAIL"

echo "account id       $ID"
echo "commits          $(git rev-list --all --count)"
echo "tags             $(git tag | tr '\n' ' ')"
echo "commit emails    $(git log --all --format='%ae%n%ce' | sort -u | tr '\n' ' ')"
echo "size             $(du -sh .git | cut -f1)"
echo "largest file     $(git ls-tree -r -l HEAD | sort -k4 -n | tail -1 | awk '{print $4/1e6 " MB " $5}')"
FOUND=0
for word in $PRIVATE; do
  files="$(git rev-list --all | xargs git grep -I -l -F -e "$word" | head -3 || true)"
  if [ -n "$files" ]; then FOUND=1; echo "PRIVATE EMAIL FOUND IN A FILE: $files"; fi
  count="$({ git log --all --format='%an %ae %cn %ce %B'; git for-each-ref --format='%(taggeremail) %(contents)'; } | grep -c -F -e "$word" || true)"
  if [ "$count" != 0 ]; then FOUND=1; echo "PRIVATE EMAIL FOUND IN THE HISTORY"; fi
done
echo "secrets          $(git grep -I -l -E 'ghp_[A-Za-z0-9]{20}|github_pat_|BEGIN (RSA |OPENSSH )?PRIVATE KEY|sk-[A-Za-z0-9]{20}' -- ':!tools/make_public_copy.sh' | wc -l | tr -d ' ') files"
echo "home folder path $(git grep -I -l '/Users/' -- ':!tools/make_public_copy.sh' | tr '\n' ' ')"
if [ "$(git rev-parse 'HEAD^{tree}')" != "$(git -C "$OLDPWD" rev-parse 'HEAD^{tree}')" ]; then FOUND=1; echo "FILES DIFFER FROM THE ORIGINAL"; fi
[ "$FOUND" = 0 ] && echo "PUBLIC COPY READY: $COPY" || { echo "PUBLIC COPY FAILED"; exit 1; }
