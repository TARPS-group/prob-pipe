# Sphinx configuration of the documentation site.
#
# Build the site from the repository root with:
#
#     uv run sphinx-build -W --keep-going -E docs docs/_build/html
#
# The commands are listed in AGENTS.md, and the check in contributing/checks.md.

project = 'ProbPipe'
author = 'ProbPipe Development Team'
copyright = 'ProbPipe Development Team'  # noqa: A001  # Sphinx reads this name

exclude_patterns = [
    '_build',  # the build output
    'design/README.md',  # shown through design/index.md, which includes it
    'developer-guide/README.md',  # shown through developer-guide/index.md
    'developer-guide/testing/README.md',  # shown through developer-guide/testing/index.md
]

extensions = [
    'myst_parser',  # Markdown pages
    'sphinx_proof',  # numbered boxes, such as definitions, remarks, and examples
]
myst_enable_extensions = [
    'dollarmath',  # $...$ and $$...$$ for mathematics
    'amsmath',  # amsmath environments, such as align, without $$
    'colon_fence',  # ::: fences, for directives that hold Markdown
]

# Sphinx numbers each displayed equation that has a label, and each amsmath
# environment, such as align, whose name has no star. {eq} refers to a labeled
# equation by its number, written in parentheses, such as (1).
math_eqref_format = '({number})'

# The boxes of sphinx-proof on a page share the counter of the definitions,
# so the numbers run in order down the page: Definition 1, Example 2,
# Proposition 3. With a counter for each kind, a reader looking for
# Proposition 3 could not tell where it is from its number.
prf_realtyp_to_countertyp = {
    'proposition': 'definition',
    'example': 'definition',
}

html_theme = 'furo'
html_title = 'ProbPipe'
html_static_path = ['_static']
html_css_files = ['proof-boxes.css']
