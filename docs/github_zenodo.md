# Publishing on GitHub and archiving on Zenodo

## 1. Create the GitHub repository

1. On GitHub, create a new **public** repository, for example `TT-CCV`. Do not add a README, licence or `.gitignore`; they are already here.
2. Upload the *contents* of this folder (not the zip file), either with the web page ("uploading an existing file": drag all files and folders) or with git:

```bash
cd TT-CCV
git init
git add .
git commit -m "TT-CCV 1.0.0"
git branch -M main
git remote add origin https://github.com/rijvan123/TT-CCV.git
git push -u origin main
```

3. Check that the "tests" workflow under the **Actions** tab passes.

## 2. Connect the repository to Zenodo

1. Sign in at <https://zenodo.org> with your GitHub account.
2. Open the GitHub page of your Zenodo account settings (<https://zenodo.org/account/settings/github/>). Click **Sync now**, then switch the `TT-CCV` repository **On**.

## 3. Make a release (this creates the DOI)

1. On GitHub: **Releases** → **Draft a new release**. Use tag `v1.0.0` and title `TT-CCV 1.0.0`, then **Publish release**.
2. Zenodo archives the release within a few minutes and assigns two DOIs. Both appear on the Zenodo record page:
   - the **version DOI** identifies exactly this release;
   - the **concept DOI** always resolves to the latest version.
   Use the version DOI in the paper if it must point to the exact code that was used.
3. Zenodo takes the title, authors, affiliations, licence and keywords from `.zenodo.json`. Check them on the record page and edit there if needed.

## 4. After the DOI exists

- Add the DOI and the release date to `CITATION.cff` (`doi`, `date-released`); the repository address is already there.
- Optionally add the Zenodo DOI badge to the top of `README.md`. Zenodo shows the Markdown for it on the record page.
- Fill in the Code availability statement of the manuscript with the repository address and the DOI.
- A later change needs a new release (for example `v1.0.1`). Zenodo then creates a new version DOI under the same concept DOI.
