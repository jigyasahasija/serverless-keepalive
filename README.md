# CS7641-Group-23

CS 7641 (Fall 2026) project: learning keep-alive policies for serverless functions.

Site: https://github.gatech.edu/pages/hgujarathi3/CS7641-Group-23/

## Updating the site

The site source is in `homepage/`. GitHub Pages builds from the `gh-pages` branch, which holds a copy of that folder as its root.

After committing a change under `homepage/` on `main`, run this from the repo:

    ./publish.sh

It pushes `main`, then pushes `homepage/` to `gh-pages`. The page updates about a minute later.

Pushing to `main` alone does not update the site. The Actions workflow in `.github/workflows/publish-site.yml` does the same `gh-pages` push, but jobs for this repo sit in the queue on GT GitHub without a runner, so it is set to manual start only.
