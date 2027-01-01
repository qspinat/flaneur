#!/bin/sh
# Publish the site: our copies of the panoramas that hold photos on Cloudflare (static files of a
# Worker, free up to 20,000 files; `npx wrangler@4.177.0 login` once), the rest, built to read them
# there, on GitHub Pages (1 GB at most), as a single commit on the gh-pages branch replacing the
# last one. A copy that is not there, or no longer, is read where Panoramax has it (main3d.ts).
#   ALL_ON_GITHUB=1 scripts/deploy.sh    all of it on GitHub Pages
#   PAGES_REMOTE=<address> …             the pages to another repository (to try: a local bare one, by
#                                        its file:// address; the copies go to Cloudflare all the same)
set -eu
cd "$(dirname "$0")/.."
remote=${PAGES_REMOTE:-$(git remote get-url origin)}
commit=$(git log -1 --format=%h)
worker=flaneur-panoramas
panoramas=https://$worker.qspinat.workers.dev/
[ -z "${ALL_ON_GITHUB:-}" ] || panoramas=

# all that is published comes from this build, whatever is written in the data meanwhile
VITE_PANORAMAS=$panoramas npm run -s build
if [ -n "$panoramas" ]; then
  rm -rf dist-panoramas
  mkdir dist-panoramas
  mv dist/data/panoramas dist-panoramas/
  # a day: a picture hardly ever changes under its name
  printf '/*\n  Access-Control-Allow-Origin: *\n  Cache-Control: public, max-age=86400\n' > dist-panoramas/_headers
  WRANGLER_SEND_METRICS=false npx --yes wrangler@4.177.0 deploy --name "$worker" --assets dist-panoramas --compatibility-date 2026-12-01
fi

touch dist/.nojekyll # served as is, no Jekyll
cd dist
rm -rf .git
git init -q -b gh-pages
git fetch -q --depth 1 --filter=blob:none "$remote" gh-pages 2>/dev/null || true # its list of files: those it has are not sent again
git add -A
git -c user.name="Quentin Spinat" -c user.email=qs-dev@tuta.com commit -q -m "Site $commit"
git push -q -f --no-thin "$remote" gh-pages # (thin: it would fetch the old versions to send less)
rm -rf .git
echo "publié : $commit → gh-pages"
