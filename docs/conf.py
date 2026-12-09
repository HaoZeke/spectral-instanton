"""Sphinx configuration for the spectral-instanton Org manual."""

project = "spectral-instanton"
author = "Rohit Goswami"
copyright = "2026-present, Rohit Goswami"

extensions = [
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_sitemap",
]

source_suffix = {".rst": "restructuredtext"}
master_doc = "index"

copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

html_theme = "shibuya"
html_static_path = ["_static"]
html_extra_path = ["robots.txt", "llms.txt"]
html_show_sourcelink = False
sitemap_url_scheme = "{link}"

html_theme_options = {
    "accent_color": "indigo",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "github_url": "https://github.com/lode-org/spectral-instanton",
    "nav_links": [
        {"title": "Install", "url": "install"},
        {"title": "Quickstart", "url": "quickstart"},
        {"title": "Config", "url": "config"},
        {"title": "Method", "url": "method"},
        {"title": "Goswami", "url": "goswami"},
        {"title": "GPRidge ABI", "url": "gpridge-abi"},
    ],
}

html_context = {
    "source_type": "github",
    "source_user": "lode-org",
    "source_repo": "spectral-instanton",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
}


def _edit_org_source(app, pagename, templatename, context, doctree):
    docs_path = context.get("source_docs_path", "/docs/orgmode/")
    if not docs_path.endswith("/"):
        docs_path += "/"
    user = context.get("source_user", "lode-org")
    repo = context.get("source_repo", "spectral-instanton")
    branch = context.get("source_version", "main")
    context["edit_source_url"] = (
        f"https://github.com/{user}/{repo}/blob/{branch}{docs_path}{pagename}.org"
    )
    context["page_source_suffix"] = ".org"


def setup(app):
    app.connect("html-page-context", _edit_org_source)
